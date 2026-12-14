// SPDX-License-Identifier: GPL-2.0-only
#include "keel/cap/capRecorder.h"

#include "keel/cap/capHook.h"

#include <os/log.h>
#include <os/signpost.h>
#include <pthread.h>

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace Keel::Cap {

namespace {
bool ParseU64(const char* s, uint64_t* out) {
	if (s == nullptr || *s == 0) {
		return false;
	}
	char*    end = nullptr;
	const auto v = std::strtoull(s, &end, 10);
	if (*end != 0 || end == s) {
		return false;
	}
	*out = v;
	return true;
}
} // namespace

bool ParseSpec(const char* spec, Options* out) {
	if (spec == nullptr || *spec == 0) {
		return false;
	}
	std::string s(spec);
	std::vector<std::string> parts;
	size_t start = 0;
	for (;;) {
		const size_t c = s.find(',', start);
		parts.push_back(s.substr(start, c == std::string::npos ? c : c - start));
		if (c == std::string::npos) {
			break;
		}
		start = c + 1;
	}
	if (parts.size() > 3 || parts[0].empty()) {
		return false;
	}
	Options o = *out;
	o.path    = parts[0];
	uint64_t v = 0;
	if (parts.size() > 1) {
		if (!ParseU64(parts[1].c_str(), &v) || v > 0xffffffffu) {
			return false;
		}
		o.frames = static_cast<uint32_t>(v);
	}
	if (parts.size() > 2) {
		if (!ParseU64(parts[2].c_str(), &v) || v > 0xffffffffu) {
			return false;
		}
		o.skip = static_cast<uint32_t>(v);
	}
	*out = o;
	return true;
}

bool OptionsFromEnv(Options* out) {
	Options o;
	if (!ParseSpec(std::getenv("KEEL_CAP"), &o)) {
		return false;
	}
	uint64_t v = 0;
	if (ParseU64(std::getenv("KEEL_CAP_DUMP_MIB"), &v)) {
		o.dump_budget = v << 20;
	}
	if (ParseU64(std::getenv("KEEL_CAP_READ_CAP_KIB"), &v)) {
		o.read_cap = static_cast<uint32_t>(v << 10);
	}
	if (ParseU64(std::getenv("KEEL_CAP_READ_MIB"), &v)) {
		o.read_budget = v << 20;
	}
	if (const char* a = std::getenv("KEEL_CAP_ASYNC"); a != nullptr && std::strcmp(a, "0") == 0) {
		o.async_io = false;
	}
	if (const char* fn = std::getenv("KEEL_CAP_FRAME_FN"); fn != nullptr && *fn != 0) {
		o.frame_fn = fn;
	}
	*out = o;
	return true;
}

namespace {
os_log_t SignpostLog() {
	static os_log_t log = os_log_create("org.nativeps5.keel", "cap");
	return log;
}
} // namespace

void Recorder::SignpostBegin(bool window) {
	bool& open = window ? sp_window_open_ : sp_frame_open_;
	if (open) {
		return;
	}
	open = true;
	sp_begun_.fetch_add(1);
	const os_signpost_id_t id = os_signpost_id_make_with_pointer(SignpostLog(), window ? static_cast<void*>(this) : static_cast<void*>(&sp_frame_open_));
	if (window) {
		os_signpost_interval_begin(SignpostLog(), id, "CaptureWindow", "frames=%u skip=%u", opt_.frames, opt_.skip);
	} else {
		os_signpost_interval_begin(SignpostLog(), id, "CaptureFrame", "n=%u", frames_seen_.load());
	}
}

void Recorder::SignpostEnd(bool window) {
	bool& open = window ? sp_window_open_ : sp_frame_open_;
	if (!open) {
		return;
	}
	open = false;
	sp_ended_.fetch_add(1);
	const os_signpost_id_t id = os_signpost_id_make_with_pointer(SignpostLog(), window ? static_cast<void*>(this) : static_cast<void*>(&sp_frame_open_));
	if (window) {
		os_signpost_interval_end(SignpostLog(), id, "CaptureWindow", "frames=%u", frames_seen_.load());
	} else {
		os_signpost_interval_end(SignpostLog(), id, "CaptureFrame", "n=%u", frames_seen_.load());
	}
}

Recorder::Recorder(const Options& o) : opt_(o) {}
Recorder::~Recorder() {
	Finish();
}

bool Recorder::Begin() {
	Header h;
	h.abi          = KYTY_GPU_ABI_VERSION;
	h.created_unix = opt_.created_unix;
	h.frames       = opt_.frames;
	h.skip         = opt_.skip;
	writer_.SetChunkTarget(opt_.chunk_target);
	writer_.SetAsync(opt_.async_io && !opt_.path.empty());
	writer_.SetMaxInflight(opt_.max_inflight);
	return writer_.Open(opt_.path.empty() ? nullptr : opt_.path.c_str(), h);
}

uint16_t Recorder::ThreadIndexLocked() {
	uint64_t tid = 0;
	pthread_threadid_np(nullptr, &tid);
	auto it = threads_.find(tid);
	if (it != threads_.end()) {
		return it->second;
	}
	const auto idx = static_cast<uint16_t>(threads_.size());
	threads_.emplace(tid, idx);
	return idx;
}

void Recorder::EmitLocked(Kind kind, const Buf& payload, uint16_t thread) {
	if (!writer_.Append(kind, thread, payload.Data())) {
		dropped_.fetch_add(1, std::memory_order_relaxed);
	}
}

void Recorder::DrainSignalsLocked() {
	const uint64_t head = sig_head_.load(std::memory_order_acquire);
	while (sig_tail_ < head) {
		Sig& s = sig_[sig_tail_ % kSig];
		if (s.state.load(std::memory_order_acquire) != 2) {
			break;
		}
		Buf b;
		const auto k = static_cast<Kind>(s.kind);
		if (k == Kind::Fault) {
			b.U64(s.a);
			b.U32(static_cast<uint32_t>(s.b));
			b.I32(s.result);
		} else {
			b.U64(s.a);
			b.U64(s.b);
			b.U32(static_cast<uint32_t>(s.c));
			b.I32(s.result);
		}
		EmitLocked(k, b, 0xfffe);
		s.state.store(0, std::memory_order_release);
		++sig_tail_;
	}
}

void Recorder::EmitSignalSafe(Kind kind, uint64_t a, uint64_t b, uint64_t c, uint64_t d,
                              int32_t result) {
	if (!window_.load(std::memory_order_acquire)) {
		return;
	}
	uint64_t h = sig_head_.load(std::memory_order_acquire);
	Sig*     sp;
	for (;;) {
		sp = &sig_[h % kSig];
		if (sp->state.load(std::memory_order_acquire) != 0) {
			const uint64_t now = sig_head_.load(std::memory_order_acquire);
			if (now != h) { // another producer took this slot meanwhile: try the next one
				h = now;
				continue;
			}
			dropped_.fetch_add(1, std::memory_order_relaxed); // the ring is full
			return;
		}
		if (sig_head_.compare_exchange_weak(h, h + 1, std::memory_order_acq_rel)) {
			break; // h was reloaded by a failed exchange: try the next slot
		}
	}
	Sig& s = *sp;
	s.state.store(1, std::memory_order_relaxed);
	s.kind   = static_cast<uint16_t>(kind);
	s.a      = a;
	s.b      = b;
	s.c      = c;
	s.d      = d;
	s.result = result;
	s.state.store(2, std::memory_order_release);
}

void Recorder::Emit(Kind kind, const Buf& payload, bool gated) {
	if (gated && !window_.load(std::memory_order_acquire)) {
		return;
	}
	std::lock_guard lock(mu_);
	if (finished_.load(std::memory_order_relaxed)) {
		return;
	}
	if (window_.load(std::memory_order_relaxed)) {
		DrainSignalsLocked();
	}
	EmitLocked(kind, payload, ThreadIndexLocked());
}

void Recorder::NoteMapEvent(Kind kind, uint64_t base, uint64_t size, uint32_t flags,
                            const void* alias) {
	std::lock_guard lock(mu_);
	if (kind == Kind::Register) {
		ranges_.Register(base, size, flags, alias);
	} else if (kind == Kind::Unregister) {
		ranges_.Cut(base, size);
	} else if (kind == Kind::Protect) {
		ranges_.SetFlags(base, size, flags);
	}
}

bool Recorder::ReadViaAlias(uint64_t guest, void* dst, uint64_t size) const {
	std::lock_guard lock(mu_);
	uint64_t base = 0;
	const RangeTable::R* r = nullptr;
	if (!ranges_.Find(guest, &base, &r)) {
		return false;
	}
	const uint64_t off = guest - base;
	if (r->alias == nullptr || size > r->size - off) {
		return false;
	}
	std::memcpy(dst, r->alias + off, size);
	return true;
}

void Recorder::EmitRaw(Kind kind, const uint8_t* p, size_t n) {
	Buf b;
	b.Data().assign(p, p + n);
	Emit(kind, b, true);
}

void Recorder::EmitMem(uint64_t addr, const void* p, uint64_t size) {
	if (!window_.load(std::memory_order_acquire) || size == 0 || size > kMaxRecord - 64) {
		return;
	}
	Buf b;
	b.U64(addr);
	b.Bytes(p, static_cast<uint32_t>(size));
	std::lock_guard lock(mu_);
	if (!finished_.load()) {
		EmitLocked(Kind::Mem, b, ThreadIndexLocked());
	}
}

void Recorder::NoteGuestRead(uint64_t addr, const void* p, uint64_t size) {
	if (!window_.load(std::memory_order_acquire) || size == 0 || size > opt_.read_cap ||
	    p == nullptr) {
		return;
	}
	const uint64_t key  = addr * 0x9e3779b97f4a7c15ull ^ size;
	const uint64_t hash = Hash64(p, size);
	Buf            b;
	{
		std::lock_guard lock(mu_);
		if (finished_.load() || read_spent_ + size > opt_.read_budget) {
			return;
		}
		auto it = read_seen_.find(key);
		if (it != read_seen_.end() && it->second == hash) {
			return;
		}
		if (read_seen_.size() > (1u << 20)) {
			read_seen_.clear();
		}
		read_seen_[key] = hash;
		read_spent_ += size;
		b.U64(addr);
		b.Bytes(p, static_cast<uint32_t>(size));
		DrainSignalsLocked();
		EmitLocked(Kind::Mem, b, ThreadIndexLocked());
	}
}

void Recorder::DumpLocked() {
	if (opt_.dump_budget == 0) {
		return;
	}
	constexpr uint64_t kBlock = 16384;
	std::vector<std::pair<uint64_t, const RangeTable::R*>> order;
	for (auto& [base, r] : ranges_.All()) {
		if (r.alias != nullptr) {
			order.push_back({base, &r});
		}
	}
	std::sort(order.begin(), order.end(),
	          [](auto& x, auto& y) { return x.second->size < y.second->size; });
	uint64_t kept = 0, scanned = 0, skipped_ranges = 0, taken = 0;
	const uint64_t scan_limit = opt_.dump_budget * 8;
	for (auto& [base, r] : order) {
		if (scanned + r->size > scan_limit || kept >= opt_.dump_budget) {
			++skipped_ranges;
			continue;
		}
		++taken;
		scanned += r->size;
		uint64_t run_start = ~0ull;
		auto flush = [&](uint64_t end_off) {
			if (run_start == ~0ull) {
				return;
			}
			for (uint64_t o = run_start; o < end_off;) {
				const uint64_t n = std::min<uint64_t>(end_off - o, 1u << 20);
				Buf b;
				b.U64(base + o);
				b.Bytes(r->alias + o, static_cast<uint32_t>(n));
				EmitLocked(Kind::Mem, b, 0);
				o += n;
			}
			run_start = ~0ull;
		};
		for (uint64_t off = 0; off < r->size; off += kBlock) {
			const uint64_t n = std::min(kBlock, r->size - off);
			bool zero = true;
			for (uint64_t i = 0; i < n && zero; i += 8) {
				uint64_t w;
				std::memcpy(&w, r->alias + off + i, std::min<uint64_t>(8, n - i));
				zero = (n - i >= 8 ? w == 0 : (w & ((1ull << ((n - i) * 8)) - 1)) == 0);
			}
			if (zero || kept + n > opt_.dump_budget) {
				flush(off);
			} else {
				if (run_start == ~0ull) {
					run_start = off;
				}
				kept += n;
			}
		}
		flush(r->size);
	}
	if (taken + skipped_ranges == 0) {
		return;
	}
	char text[160];
	std::snprintf(text, sizeof(text),
	              "dump: %" PRIu64 " ranges scanned (%" PRIu64 " skipped), %" PRIu64
	              " bytes kept of budget %" PRIu64,
	              taken, skipped_ranges, kept, opt_.dump_budget);
	Buf b;
	b.Str(text);
	EmitLocked(Kind::Note, b, 0);
}

void Recorder::OpenWindow() {
	std::lock_guard lock(mu_);
	if (window_.load() || finished_.load()) {
		return;
	}
	DumpLocked();
	window_.store(true, std::memory_order_release);
	SignpostBegin(true);
	SignpostBegin(false);
}

void Recorder::FrameMarker() {
	const uint32_t n = frames_seen_.fetch_add(1) + 1;
	if (window_.load(std::memory_order_acquire)) {
		std::lock_guard lock(mu_);
		SignpostEnd(false); // the frame that just ended; the next one starts now
		if (!finished_.load()) {
			SignpostBegin(false);
		}
	}
	if (window_.load(std::memory_order_acquire)) {
		Buf b;
		b.U32(n);
		Emit(Kind::Frame, b, true);
	}
	if (!window_.load() && opt_.skip != 0 && n == opt_.skip) {
		OpenWindow();
	}
	if (window_.load() && opt_.frames != 0 && n >= opt_.skip + opt_.frames) {
		Finish();
	}
}

void Recorder::Finish() {
	std::lock_guard lock(mu_);
	if (finished_.load() || !writer_.IsOpen()) {
		return;
	}
	if (window_.load()) {
		DrainSignalsLocked();
	}
	Buf b;
	b.U64(writer_.Records());
	b.U32(frames_seen_.load());
	b.U64(dropped_.load());
	EmitLocked(Kind::End, b, 0);
	SignpostEnd(false);
	SignpostEnd(true);
	window_.store(false, std::memory_order_release);
	finished_.store(true, std::memory_order_release);
	writer_.Close();
}

} // namespace Keel::Cap
