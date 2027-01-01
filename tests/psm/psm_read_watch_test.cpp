// psm_read_watch: was a CPU read of the command processor ahead of the GPU? Synthetic memory and ticks.
#include "graphics/psm/psm_read_watch.h"
#include "psm_test.h"

#include <map>

using namespace Libs::Graphics::Psm;

namespace {

// Guest memory as 32-bit words, and a GPU that runs recorded kernels when their tick completes.
struct World {
	std::map<uint64_t, uint32_t> memory;
	struct Store {
		uint64_t tick, address;
		uint32_t value;
	};
	std::vector<Store> recorded; // kernels: stores through guest pointers (nobody notes their range)
	uint64_t           open = 1, done = 0;
	ReadWatch          watch;

	void Kernel(uint64_t address, uint32_t value) { recorded.push_back({open, address, value}); }
	void Commit() { open++; }
	void Complete() { // the oldest committed tick runs
		if (done + 1 >= open) {
			return;
		}
		done++;
		for (const auto& s: recorded) {
			if (s.tick == done) {
				memory[s.address] = s.value;
			}
		}
	}
	// The command processor's CPU read of a 16-byte record (4 words).
	std::array<uint32_t, 4> CpRead(uint64_t address, uint64_t frame = 0) {
		std::array<uint32_t, 4> record {};
		for (uint32_t i = 0; i < 4; i++) {
			record[i] = memory[address + 4u * i];
		}
		watch.Note(address, record.data(), 16, open, frame);
		return record;
	}
	std::vector<ReadWatch::Early> Check() {
		std::vector<ReadWatch::Early> early;
		watch.Check(done, [&](uint64_t address, uint8_t* out, uint32_t size) {
			for (uint32_t i = 0; i + 4u <= size; i += 4u) {
				const uint32_t word = memory[address + i];
				std::memcpy(out + i, &word, 4);
			}
			return true;
		}, &early);
		return early;
	}
};

constexpr uint64_t Args = 0x1193ad3900; // synthetic

} // namespace

// The race, deterministically. Each frame a kernel writes the record of an indirect draw (vertices, instances,
// first vertex, first instance) and the stream draws with it. The command processor does not wait for the kernel
// (labels do not block it): it reads the record of the frame before.
PSM_TEST(a_read_ahead_of_its_kernel_is_seen) {
	World w;
	// Frame 1: the kernel, then the read, in the same tick; the GPU has not run it.
	for (uint32_t i = 0; i < 4; i++) {
		w.Kernel(Args + 4u * i, 100 + i);
	}
	const auto stale = w.CpRead(Args, 1);
	PSM_EQ(stale[3], 0u); // what was there before: not this frame's first instance
	w.Commit();
	PSM_CHECK(!w.watch.Due(w.done)); // nothing to say before the GPU caught up
	PSM_CHECK(w.Check().empty());
	w.Complete();
	PSM_CHECK(w.watch.Due(w.done));
	const auto early = w.Check();
	PSM_EQ(early.size(), size_t {1});
	PSM_EQ(early[0].read.address, Args);
	PSM_EQ(early[0].read.tick, uint64_t {1});
	PSM_EQ(early[0].read.frame, uint64_t {1});
	uint32_t now = 0;
	std::memcpy(&now, early[0].now.data() + 12, 4);
	PSM_EQ(now, 103u);
	PSM_EQ(w.watch.GetStats().early, uint64_t {1});
	PSM_EQ(w.watch.Pending(), size_t {0});
}

// With labels that block the command processor the GPU has run the kernel before the read: nothing is reported.
// The same when nothing writes the record.
PSM_TEST(a_read_behind_the_gpu_is_not) {
	World w;
	for (uint32_t frame = 1; frame <= 20; frame++) {
		w.Kernel(Args, frame);
		w.Commit();
		w.Complete(); // the wait of the stream: the GPU catches up
		PSM_EQ(w.CpRead(Args, frame)[0], frame);
		(void)w.CpRead(0x2000, frame); // memory nobody writes
		w.Commit();
		w.Complete();
		PSM_CHECK(w.Check().empty());
	}
	PSM_EQ(w.watch.GetStats().reads, uint64_t {40});
	PSM_EQ(w.watch.GetStats().checked, uint64_t {40});
	PSM_EQ(w.watch.GetStats().early, uint64_t {0});
}

// A GPU two frames behind: every read is early, the sites are counted per address, most often first.
PSM_TEST(sites_are_counted) {
	World w;
	for (uint32_t frame = 1; frame <= 6; frame++) {
		w.Kernel(Args, frame);
		(void)w.CpRead(Args, frame);
		if (frame % 2 == 0) {
			w.Kernel(Args + 0x500000, frame);
			(void)w.CpRead(Args + 0x500000, frame);
		}
		w.Commit();
		if (frame > 2) {
			w.Complete();
			(void)w.Check();
		}
	}
	while (w.done + 1 < w.open) {
		w.Complete();
	}
	(void)w.Check();
	const auto sites = w.watch.Sites(8);
	PSM_EQ(sites.size(), size_t {2});
	PSM_EQ(sites[0].first, Args);
	PSM_EQ(sites[0].second.count, uint64_t {6});
	PSM_EQ(sites[1].second.count, uint64_t {3});
	PSM_EQ(w.watch.Sites(1).size(), size_t {1});
}

// Bounds: large reads are not watched, and no more than MaxPending are kept.
PSM_TEST(bounds) {
	ReadWatch watch;
	uint8_t   bytes[64] {};
	watch.Note(0x1000, bytes, 64, 1, 0);
	watch.Note(0x1000, bytes, 0, 1, 0);
	watch.Note(0x1000, nullptr, 4, 1, 0);
	PSM_EQ(watch.Pending(), size_t {0});
	for (size_t i = 0; i < ReadWatch::MaxPending + 10; i++) {
		watch.Note(0x1000 + i * 4, bytes, 4, 1, 0);
	}
	PSM_EQ(watch.Pending(), ReadWatch::MaxPending);
	PSM_EQ(watch.GetStats().unwatched, uint64_t {10});
	// Unreadable memory is not compared.
	watch.Check(1, [](uint64_t, uint8_t*, uint32_t) { return false; });
	PSM_EQ(watch.GetStats().checked, uint64_t {0});
	PSM_EQ(watch.Pending(), size_t {0});
}

PSM_TEST_MAIN()
