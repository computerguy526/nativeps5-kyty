#include "graphics/host_gpu/renderer/cache/streamCopyAudit.h"

#include "kernel/memory.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <vector>

// KYTY_STREAM_COPY_AUDIT (streamCopyAudit.h): the pending entries, the counters and the lines.
namespace Libs::Graphics::StreamCopyAudit {

namespace {

struct Entry {
	uint64_t             vaddr        = 0;
	uint64_t             size         = 0;
	uint64_t             flip         = 0;
	uint64_t             ns           = 0;
	uint64_t             unmap_serial = 0;
	uint64_t             program      = 0;
	uint32_t             stage        = 0;
	uint32_t             slot         = 0;
	bool                 cp_unreadable = false;
	std::vector<uint8_t> bytes;
};

struct Binding {
	uint64_t program = 0;
	uint32_t stage   = 0;
	uint32_t slot    = UINT32_MAX;
};

thread_local Binding t_binding;

std::mutex                              g_mutex; // g_entries, g_ring
std::unordered_map<uintptr_t, Entry>    g_entries;
UnmapRing                               g_ring;
std::atomic<uint64_t>                   g_flip {0};

enum Counter : uint32_t {
	Deferred,
	DeferredBytes,
	Checked,
	Unmatched,
	Lost,
	KindSame,
	KindZero,
	KindRemapped,
	KindWritten,
	KindUnknown,
	KindCpUnreadable,
	Unmaps,
	UnmapsSkipped,
	UnmapsSkippedPending,
	UnmapsPending,
	CounterCount
};
std::atomic<uint64_t> g_counts[CounterCount] {};
std::atomic<uint64_t> g_lag_max_ns {0};
std::atomic<uint64_t> g_lag_max_flips {0};
std::atomic<uint32_t> g_change_lines {0};
std::atomic<uint32_t> g_flip_lines {0}; // change lines since the last flip
std::atomic<uint32_t> g_unmap_lines {0};

void Add(Counter c, uint64_t n = 1) {
	g_counts[c].fetch_add(n, std::memory_order_relaxed);
}

void Max(std::atomic<uint64_t>& m, uint64_t v) {
	uint64_t cur = m.load(std::memory_order_relaxed);
	while (v > cur && !m.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {
	}
}

uint64_t NowNs() {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                 std::chrono::steady_clock::now().time_since_epoch())
	                                 .count());
}

const char* StageName(uint32_t stage) {
	// graphics/shader/shader.h ShaderType order.
	static constexpr const char* names[] = {"?", "vs", "ps", "fetch", "cs", "mesh", "ls", "hs", "ds"};
	return stage < sizeof(names) / sizeof(names[0]) ? names[stage] : "?";
}

Counter KindCounter(Kind kind) {
	switch (kind) {
		case Kind::Same: return KindSame;
		case Kind::Zero: return KindZero;
		case Kind::Remapped: return KindRemapped;
		case Kind::Written: return KindWritten;
		case Kind::Unknown: return KindUnknown;
		case Kind::CpUnreadable: return KindCpUnreadable;
	}
	return KindUnknown;
}

// Up to 4 dwords from `off` (rounded down to a dword) of `bytes`, as hex.
void Words(char* out, size_t out_size, const uint8_t* bytes, uint64_t size, uint64_t off) {
	off &= ~uint64_t {3};
	size_t used = 0;
	out[0]      = '\0';
	for (uint64_t i = 0; i < 4 && off + i * 4 + 4 <= size && used + 10 < out_size; i++) {
		uint32_t w = 0;
		std::memcpy(&w, bytes + off + i * 4, 4);
		used += static_cast<size_t>(
		    std::snprintf(out + used, out_size - used, i == 0 ? "%08x" : " %08x", w));
	}
}

// Snapshot of the counters at the last per-flip line.
uint64_t g_last_line[CounterCount] {};

} // namespace

bool Enabled() {
	static const bool enabled = [] {
		const bool on = ParseEnabled(std::getenv("KYTY_STREAM_COPY_AUDIT"));
		if (on) {
			std::fprintf(stderr, "[scaudit] KYTY_STREAM_COPY_AUDIT=1: deferred stream copies are "
			                     "checked against the command processor's bytes\n");
		}
		return on;
	}();
	return enabled;
}

void SetBinding(uint64_t program_hash, uint32_t stage, uint32_t slot) noexcept {
	t_binding = {program_hash, stage, slot};
}

void ClearBinding() noexcept {
	t_binding = {};
}

void NoteDeferred(const void* destination, uint64_t vaddr, uint64_t size) {
	Entry e;
	e.vaddr   = vaddr;
	e.size    = size;
	e.flip    = g_flip.load(std::memory_order_relaxed);
	e.ns      = NowNs();
	e.program = t_binding.program;
	e.stage   = t_binding.stage;
	e.slot    = t_binding.slot;
	e.bytes.resize(static_cast<size_t>(size));
	if (!LibKernel::Memory::TryReadBackingDirect(vaddr, e.bytes.data(), size)) {
		e.cp_unreadable = true;
	}
	Add(Deferred);
	Add(DeferredBytes, size);
	std::scoped_lock lock(g_mutex);
	e.unmap_serial = g_ring.Last();
	auto [it, inserted] = g_entries.try_emplace(reinterpret_cast<uintptr_t>(destination));
	if (!inserted) {
		Add(Lost); // never checked: the recorder did not make that copy
	}
	it->second = std::move(e);
	if (g_entries.size() > (1u << 20)) {
		Add(Lost, g_entries.size());
		g_entries.clear();
	}
}

void Forget(const void* destination) {
	std::scoped_lock lock(g_mutex);
	g_entries.erase(reinterpret_cast<uintptr_t>(destination));
}

void Check(const void* destination, uint64_t source, uint64_t size, bool unreadable) {
	Entry              e;
	UnmapRing::Overlap overlap = UnmapRing::Overlap::No;
	{
		std::scoped_lock lock(g_mutex);
		auto             it = g_entries.find(reinterpret_cast<uintptr_t>(destination));
		if (it == g_entries.end() || it->second.vaddr != source || it->second.size != size) {
			Add(Unmatched);
			return;
		}
		e = std::move(it->second);
		g_entries.erase(it);
		overlap = g_ring.OverlapSince(e.unmap_serial, e.vaddr, e.size);
	}
	Add(Checked);
	const auto* copied = static_cast<const uint8_t*>(destination);
	const Diff  diff   = e.cp_unreadable ? Diff {} : Compare(e.bytes.data(), copied, size);
	const Kind  kind   = Classify(e.cp_unreadable, diff.Same(), unreadable, overlap);
	Add(KindCounter(kind));
	const uint64_t now_flip  = g_flip.load(std::memory_order_relaxed);
	const uint64_t lag_ns    = NowNs() - e.ns;
	const uint64_t lag_flips = now_flip - e.flip;
	Max(g_lag_max_ns, lag_ns);
	Max(g_lag_max_flips, lag_flips);
	if (kind == Kind::Same || kind == Kind::CpUnreadable) {
		return;
	}
	// At most 8 lines per flip (so every part of a run is covered), 30,000 in all.
	if (g_flip_lines.fetch_add(1, std::memory_order_relaxed) >= 8) {
		return;
	}
	const auto line = g_change_lines.fetch_add(1, std::memory_order_relaxed);
	if (line >= 30000) {
		return;
	}
	char cp_words[64];
	char rec_words[64];
	Words(cp_words, sizeof(cp_words), e.bytes.data(), size, diff.first);
	Words(rec_words, sizeof(rec_words), copied, size, diff.first);
	std::fprintf(stderr,
	             "[scaudit] changed #%u %s 0x%016" PRIx64 "+0x%" PRIx64 " prog 0x%016" PRIx64
	             " %s slot %d flip %" PRIu64 "->%" PRIu64 " lag %.2f ms, %" PRIu64
	             " words differ [+0x%" PRIx64 "..+0x%" PRIx64 "] cp %s | copied %s\n",
	             line + 1, KindName(kind), e.vaddr, e.size, e.program, StageName(e.stage),
	             e.slot == UINT32_MAX ? -1 : static_cast<int>(e.slot), e.flip, now_flip,
	             static_cast<double>(lag_ns) / 1.0e6, diff.words, diff.first, diff.last, cp_words,
	             rec_words);
	std::fflush(stderr);
}

void NoteUnmap(uint64_t vaddr, uint64_t size, bool drain_skipped, bool pending_copy) {
	{
		std::scoped_lock lock(g_mutex);
		(void)g_ring.Note(vaddr, size);
	}
	Add(Unmaps);
	if (drain_skipped) {
		Add(UnmapsSkipped);
	}
	if (pending_copy) {
		Add(drain_skipped ? UnmapsSkippedPending : UnmapsPending);
		const auto line = g_unmap_lines.fetch_add(1, std::memory_order_relaxed);
		if (line < 200 || (line % 100) == 0) {
			std::fprintf(stderr,
			             "[scaudit] unmap #%u 0x%016" PRIx64 "+0x%" PRIx64
			             " with a deferred stream copy pending, drain %s, flip %" PRIu64 "\n",
			             line + 1, vaddr, size, drain_skipped ? "SKIPPED" : "kept",
			             g_flip.load(std::memory_order_relaxed));
			std::fflush(stderr);
		}
	}
}

void NoteFlip() {
	const uint64_t flip = g_flip.fetch_add(1, std::memory_order_relaxed) + 1;
	g_flip_lines.store(0, std::memory_order_relaxed);
	uint64_t       now[CounterCount];
	for (uint32_t i = 0; i < CounterCount; i++) {
		now[i] = g_counts[i].load(std::memory_order_relaxed);
	}
	const auto delta = [&](Counter c) { return now[c] - g_last_line[c]; };
	const uint64_t changed = delta(KindZero) + delta(KindRemapped) + delta(KindWritten) +
	                         delta(KindUnknown);
	const uint64_t pending = delta(UnmapsSkippedPending) + delta(UnmapsPending);
	if (changed == 0 && pending == 0 && (flip % 300) != 0) {
		return;
	}
	std::fprintf(stderr,
	             "[scaudit] flip %" PRIu64 ": deferred %" PRIu64 " (%.1f KB) checked %" PRIu64
	             " changed %" PRIu64 " (zero %" PRIu64 " remapped %" PRIu64 " written %" PRIu64
	             " unknown %" PRIu64 ") cp-unreadable %" PRIu64 " unmatched %" PRIu64
	             " | unmaps %" PRIu64 " skipped %" PRIu64 " skipped-with-pending %" PRIu64
	             " kept-with-pending %" PRIu64 " | lag max %.2f ms %" PRIu64 " flips | totals: changed %" PRIu64
	             " of %" PRIu64 "\n",
	             flip, delta(Deferred), static_cast<double>(delta(DeferredBytes)) / 1024.0,
	             delta(Checked), changed, delta(KindZero), delta(KindRemapped), delta(KindWritten),
	             delta(KindUnknown), delta(KindCpUnreadable), delta(Unmatched), delta(Unmaps),
	             delta(UnmapsSkipped), delta(UnmapsSkippedPending), delta(UnmapsPending),
	             static_cast<double>(g_lag_max_ns.exchange(0, std::memory_order_relaxed)) / 1.0e6,
	             g_lag_max_flips.exchange(0, std::memory_order_relaxed),
	             now[KindZero] + now[KindRemapped] + now[KindWritten] + now[KindUnknown],
	             now[Checked]);
	std::fflush(stderr);
	std::copy(std::begin(now), std::end(now), std::begin(g_last_line));
}

} // namespace Libs::Graphics::StreamCopyAudit
