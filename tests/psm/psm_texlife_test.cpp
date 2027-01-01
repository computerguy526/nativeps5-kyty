// psm_texlife: the ring of destroyed texture objects and which of them a faulting tick could have read. Synthetic ticks.
#include "graphics/psm/psm_texlife.h"
#include "psm_test.h"

using namespace Libs::Graphics::Psm::TexLife;

static Gone G(uint64_t id, uint64_t made, uint64_t open, uint64_t done) {
	Gone g;
	g.resource_id = id;
	g.made        = made;
	g.open        = open;
	g.done        = done;
	return g;
}

PSM_TEST(in_flight) {
	PSM_CHECK(!InFlight(G(1, 1, 10, 9))); // every committed tick was complete
	PSM_CHECK(InFlight(G(1, 1, 10, 8)));
	PSM_CHECK(!InFlight(G(1, 1, 1, 0)));
}

PSM_TEST(suspect) {
	// Tick 50 faults. Destroyed while 50 was not complete, made before or in it: a suspect.
	PSM_CHECK(Suspect(G(1, 40, 52, 49), 50));
	PSM_CHECK(Suspect(G(1, 50, 50, 47), 50)); // made and destroyed while 50 was recorded
	PSM_CHECK(!Suspect(G(1, 40, 53, 50), 50)); // 50 was complete when it went
	PSM_CHECK(!Suspect(G(1, 51, 52, 49), 50)); // made after 50 was recorded
}

PSM_TEST(ring) {
	Ring ring;
	PSM_CHECK(ring.Count() == 0 && ring.Suspects(5, 8).empty());
	for (uint64_t i = 1; i <= 10; i++) ring.Push(G(i, i, i + 2, i)); // each destroyed with one tick in flight
	PSM_CHECK(ring.Count() == 10 && ring.InFlightCount() == 10);
	const auto s = ring.Suspects(5, 8); // made <= 5 and done < 5: ids 1..4, newest first
	PSM_CHECK(s.size() == 4 && s[0].resource_id == 4 && s[3].resource_id == 1);
	PSM_CHECK(ring.Suspects(5, 2).size() == 2);
	// The ring keeps the newest Size records.
	for (uint64_t i = 0; i < Ring::Size; i++) ring.Push(G(1000 + i, 100, 200, 199));
	PSM_CHECK(ring.Count() == Ring::Size + 10 && ring.Suspects(5, 8).empty());
	PSM_CHECK(ring.InFlightCount() == 10);
}

PSM_TEST(immortal_bits) {
	PSM_CHECK(!ImmortalViews(0) && !ImmortalTextures(0));
	PSM_CHECK(ImmortalViews(1) && !ImmortalTextures(1));
	PSM_CHECK(!ImmortalViews(2) && ImmortalTextures(2));
	PSM_CHECK(ImmortalViews(3) && ImmortalTextures(3));
}

PSM_TEST_MAIN()
