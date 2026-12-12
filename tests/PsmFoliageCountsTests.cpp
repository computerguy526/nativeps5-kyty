// psm foliage lever counters (graphics/psm/psm_foliage_counts.h): what the "[psm] foliage:" line reports. CPU only.
#include "graphics/psm/psm_foliage_counts.h"

#include <cstdio>
#include <thread>
#include <vector>

static int g_failed = 0;
#define CHECK(cond)                                                       \
	do {                                                                  \
		if (!(cond)) {                                                    \
			std::printf("FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
			g_failed++;                                                   \
		}                                                                 \
	} while (0)

namespace C = Libs::Graphics::Psm::FoliageCounts;

int main() {
	C::Counters c;
	// negative controls: draws without an effect count as looked at only
	for (int i = 0; i < 10; i++) c.Note(0, 0);
	auto s = c.Take();
	CHECK(s.looked == 10 && s.effect == 0 && s.nostore == 0 && s.pinned == 0 && s.alias == 0);
	// fast 1 (feedback store left out), still (pins), fast 2 (store + alias)
	c.Note(C::kOpNoStore, 0);
	c.Note(C::kOpNoStore, 0);
	c.Note(0, 2);
	c.Note(C::kOpNoStore | C::kOpAlias, 2);
	c.Note(0, 0);
	s = c.Take();
	CHECK(s.looked == 5);
	CHECK(s.effect == 4);
	CHECK(s.nostore == 3);
	CHECK(s.pinned == 2);
	CHECK(s.alias == 1);
	// Take zeroes
	s = c.Take();
	CHECK(s.looked == 0 && s.effect == 0 && s.nostore == 0);
	// an unknown op bit is an effect but neither nostore nor alias
	c.Note(4u, 0);
	s = c.Take();
	CHECK(s.effect == 1 && s.nostore == 0 && s.alias == 0);
	// many threads (the draw stage and the command thread)
	std::vector<std::thread> th;
	for (int t = 0; t < 4; t++)
		th.emplace_back([&c] {
			for (int i = 0; i < 10000; i++) c.Note(i % 2 ? C::kOpNoStore : 0u, 0);
		});
	for (auto& x: th) x.join();
	s = c.Take();
	CHECK(s.looked == 40000 && s.effect == 20000 && s.nostore == 20000);
	// other stages: counted apart, never as lever draws
	c.NoteOtherStage(C::kOpNoStore);
	c.NoteOtherStage(0);
	s = c.Take();
	CHECK(s.other_stage == 2 && s.other_nostore == 1 && s.effect == 0 && s.looked == 0);
	// the shared instance
	C::The().Note(C::kOpNoStore, 0);
	CHECK(C::The().Take().nostore == 1);
	std::printf(g_failed ? "PSM FOLIAGE COUNTS: %d FAILED\n" : "PSM FOLIAGE COUNTS OK\n", g_failed);
	return g_failed != 0;
}
