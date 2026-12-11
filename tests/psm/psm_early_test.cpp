// Whether memory was written over before the GPU has read it (psm_early.h), CPU only.

#include "graphics/psm/psm_early.h"
#include "psm_test.h"

#include <map>
#include <vector>

using namespace Libs::Graphics::Psm::Early;

namespace {

struct Memory {
	std::map<uint64_t, uint8_t> at; // the byte that fills what starts there
	uint64_t                    done = 0;
	Watch                       watch;

	void Add(uint64_t address, uint64_t tick, uint64_t frame, uint32_t size = 64) {
		Read r;
		r.address = address, r.tick = tick, r.frame = frame, r.size = size;
		std::memset(r.bytes, at[address], size);
		watch.Add(r);
	}
	void Look(uint64_t frame) {
		watch.Look(frame, [this](uint64_t tick) { return tick <= done; },
		           [this](uint64_t address, void* out, uint64_t size) {
			           const auto it = at.find(address);
			           if (it == at.end()) return false;
			           std::memset(out, it->second, size);
			           return true;
		           });
	}
};

} // namespace

PSM_TEST(memory_that_stays_is_not_early) {
	Memory m;
	m.at = {{0x1000, 1}, {0x2000, 2}};
	m.Add(0x1000, 5, 10);
	m.Add(0x2000, 6, 10, 16);
	m.Look(10), m.Look(10);
	PSM_EQ(m.watch.Get().seen, uint64_t {0});
	m.done = 5;
	m.Look(11);
	m.at[0x1000] = 9; // the GPU is done with it
	m.Look(11);
	m.done       = 6;
	m.at[0x2000] = 9; // and with this one
	m.Look(11);
	PSM_EQ(m.watch.Get().seen, uint64_t {2});
	PSM_EQ(m.watch.Get().early, uint64_t {0});
}

PSM_TEST(memory_written_over_is_early) {
	Memory m;
	for (uint64_t k = 0; k < 4; k++) m.at[0x1000 * (k + 1)] = 7, m.Add(0x1000 * (k + 1), 5, 10);
	m.at[0x1000] = 8;
	m.Look(10);
	PSM_EQ(m.watch.Get().early, uint64_t {0}); // (seen twice: it counts)
	m.Look(10);
	PSM_EQ(m.watch.Get().early, uint64_t {1});
	m.at[0x2000] = 0x11;
	m.Look(11), m.Look(11);
	PSM_EQ(m.watch.Get().address, uint64_t {0x2000});
	PSM_EQ(m.watch.Get().was, 0x07070707u);
	PSM_EQ(m.watch.Get().is, 0x11111111u);
	m.at.erase(0x3000); // not there any more
	m.Look(13), m.Look(13);
	m.done = 5;
	m.Look(13);
	const auto& c = m.watch.Get();
	PSM_CHECK(c.seen == 4 && c.early == 3 && c.age[0] == 1 && c.age[1] == 1 && c.age[2] == 1);
}

PSM_TEST(what_the_gpu_writes_is_not_watched) {
	Memory m;
	for (uint64_t k = 0; k < 3; k++) m.at[0x1000 * (k + 1)] = 7, m.Add(0x1000 * (k + 1), 5, 10);
	m.at[0x1000] = 8;
	m.Look(10);
	m.watch.GpuWrites({0x103c, 4}); // its last four bytes
	m.watch.GpuWrites({0x1ff0, 16});
	m.Look(10);
	PSM_EQ(m.watch.Get().early, uint64_t {0});
	PSM_EQ(m.watch.Get().gpu, uint64_t {1});
	m.watch.GpuWritesAnywhere();
	PSM_EQ(m.watch.Get().gpu, uint64_t {3});
	for (size_t i = 0; i < Most + 5; i++) m.Add(0x2000, 7, 11);
	PSM_EQ(m.watch.Get().dropped, uint64_t {5});
}

PSM_TEST_MAIN()
