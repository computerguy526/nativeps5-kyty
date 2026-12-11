// psm: NPS5_PSM_COUNT_LOG (psm_counts.h).

#include "graphics/psm/psm_counts.h"

#include "graphics/psm/psm.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_sync.h"

#include <array>
#include <atomic>

namespace Libs::Graphics::Psm::Counts {

namespace {

struct Watched {
	Kernel                             kernel;
	std::vector<Tally>                 tallies;
	std::vector<std::atomic<uint64_t>> late; // the completion side's
	uint64_t                           dispatches = 0, frame = 0;
	bool                               shown = false;
};

struct Setup {
	std::vector<Watched> kernels; // never changes its size
	uint32_t             limit = DefaultLimit, clamp = 0;
};

Setup& TheSetup() {
	static Setup setup = [] {
		Setup    s;
		uint32_t rejected = 0;
		const char* id = std::getenv("NPS5_TITLE_ID");
		id             = id != nullptr && *id != 0 ? id : std::getenv("ASTROHYBRID_CACHE_TITLE_ID");
		for (auto& kernel: Parse(WordOf(std::getenv("NPS5_PSM_COUNT_LOG"), id), rejected)) {
			auto& w   = s.kernels.emplace_back();
			w.tallies = std::vector<Tally>(kernel.counts.size());
			w.late    = std::vector<std::atomic<uint64_t>>(kernel.counts.size());
			w.kernel  = std::move(kernel);
		}
		s.limit = static_cast<uint32_t>(std::clamp<int64_t>(EnvInt("NPS5_PSM_COUNT_LIMIT", DefaultLimit), 1, UINT32_MAX - 1));
		s.clamp = static_cast<uint32_t>(std::clamp<int64_t>(EnvInt("NPS5_PSM_COUNT_CLAMP", 0), 0, UINT32_MAX - 1));
		if (!s.kernels.empty() || rejected != 0) {
			PSM_LOG("counts: %zu kernels watched, %u not understood, limit %u, clamp %u", s.kernels.size(), rejected, s.limit, s.clamp);
		}
		return s;
	}();
	return setup;
}

// The words around what is over the limit.
void Show(const Count& count, const Found& found, std::span<const uint32_t> table) {
	std::array<uint32_t, 16> words {};
	if (found.address == 0) {
		const uint32_t first = std::min<uint32_t>(count.word & ~7u, static_cast<uint32_t>(table.size()));
		std::copy_n(table.begin() + first, std::min<size_t>(words.size(), table.size() - first), words.begin());
		PSM_LOG("counts:   the table from word %u:", first);
	} else {
		const uint64_t from = (found.address & ~uint64_t {15}) - 16;
		(void)Memory::Read(from, words.data(), sizeof(words)); // (what is not the game's reads 0)
		PSM_LOG("counts:   memory from 0x%" PRIx64 " (the numbers start at 0x%" PRIx64 "):", from, found.begin);
	}
	for (size_t i = 0; i < words.size(); i += 4) {
		PSM_LOG("counts:   %08x %08x %08x %08x", words[i], words[i + 1], words[i + 2], words[i + 3]);
	}
}

void Report(Watched& w) {
	std::string text;
	for (size_t i = 0; i < w.kernel.counts.size(); i++) {
		w.tallies[i].late = w.late[i].exchange(0, std::memory_order_relaxed);
		text += Line(w.kernel.counts[i], w.tallies[i]);
		w.tallies[i] = {};
	}
	PSM_LOG("counts: cs %016" PRIx64 " %" PRIu64 " dispatches%s", w.kernel.hash, w.dispatches, text.c_str());
	w.dispatches = 0;
}

} // namespace

bool Active() noexcept {
	static const bool active = !TheSetup().kernels.empty();
	return active;
}

uint32_t BeforeDispatch(uint64_t hash, std::span<const uint32_t> table, const uint32_t groups[3]) {
	auto& setup = TheSetup();
	for (auto& w: setup.kernels) {
		if (w.kernel.hash != hash) {
			continue;
		}
		const uint64_t frame = GetCounters().presents.load(std::memory_order_relaxed);
		if (w.frame == 0) {
			w.frame = frame + 1;
		}
		w.dispatches++;
		bool any = false;
		for (size_t i = 0; i < w.kernel.counts.size(); i++) {
			const auto& count   = w.kernel.counts[i];
			const auto  found   = Look(count, table, [](uint64_t at, void* out, uint64_t bytes) { return Memory::Read(at, out, bytes); });
			const bool  pending = found.bytes != 0 && Sync::GpuWritePending(found.begin, found.bytes);
			const bool  over    = w.tallies[i].Note(found, setup.limit, pending);
			any |= over;
			static uint32_t lines = 0;
			if (over && lines++ < 16) {
				PSM_LOG("counts: OVER THE LIMIT: cs %016" PRIx64 " %s: number %u of %u is %u (%08x) at 0x%" PRIx64
				        ", groups %ux%ux%u, frame %" PRIu64 "%s",
				        hash, count.Name().c_str(), found.which, found.looked, found.largest, found.largest, found.address, groups[0],
				        groups[1], groups[2], frame, pending ? ", GPU work before it still writes there" : "");
			}
			if (over && !w.shown) {
				w.shown = true;
				Show(count, found, table);
			}
			// The same numbers once the GPU is done with them.
			if (count.memory && found.read && !over && found.looked != 0) {
				auto again   = count;
				again.word   = 0;
				again.offset = 0;
				again.most   = found.looked;
				again.said   = Count::None;
				Sync::DeferOperation([again, begin = found.begin, limit = setup.limit, late = &w.late[i]] {
					const uint32_t at[2] = {static_cast<uint32_t>(begin), static_cast<uint32_t>(begin >> 32u)};
					const auto     then  = Look(again, at, [](uint64_t a, void* out, uint64_t bytes) { return Memory::Read(a, out, bytes); });
					if (then.read && then.largest > limit) {
						late->fetch_add(1, std::memory_order_relaxed);
					}
				});
			}
		}
		if (frame + 1 >= w.frame + 300) {
			w.frame = frame + 1;
			Report(w);
		}
		return Iterations(any, setup.clamp);
	}
	return UINT32_MAX;
}

} // namespace Libs::Graphics::Psm::Counts
