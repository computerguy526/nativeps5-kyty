// psm_bindless_keep: when a bindless key keeps its word in a new tick without a lookup (NPS5_PSM_BINDLESS_KEEP), with
// BIND_PLAN's rule: generations, touch, generations again. Synthetic world.
#include "graphics/psm/psm_bindless_keep.h"
#include "psm_test.h"

#include <string>

using namespace Libs::Graphics::Psm::BindlessKeep;

namespace {
struct World {
	uint64_t    global = 3, gen = 5, serial = 9;
	uint64_t    gen_after_touch = 0; // != 0: the touch moves the generation (an upload replaced the texture)
	int         touches = 0;
	std::string order;
	uint64_t    Global() { order += 'g'; return global; }
	uint64_t    SurfaceGen(const void*) { order += 's'; return gen; }
	uint64_t    Touch(void*) {
		order += 't';
		touches++;
		if (gen_after_touch != 0) gen = gen_after_touch;
		return serial;
	}
};
int   g_surface;
Entry Kept() { return {.surface = &g_surface, .global = 3, .gen = 5, .serial = 9}; }
} // namespace

PSM_TEST(parse) {
	PSM_CHECK(ParseMode(nullptr) == 0);
	PSM_CHECK(ParseMode("0") == 0);
	PSM_CHECK(ParseMode("1") == 1);
	PSM_CHECK(ParseMode("2") == 2);
	PSM_CHECK(ParseMode("3") == 0);
}

PSM_TEST(holds) {
	World w;
	PSM_CHECK(Holds(Kept(), w));
	PSM_CHECK(w.touches == 1 && w.order == "gstgs"); // BindPlan::Holds's order
}

PSM_TEST(never_kept) {
	World w;
	auto  e = Kept();
	e.global = 0; // recorded while no plan could be used, or a target / null / not plannable texture
	PSM_CHECK(!Holds(e, w));
	e = Kept();
	e.surface = nullptr;
	PSM_CHECK(!Holds(e, w));
	e = Kept();
	e.serial = 0;
	PSM_CHECK(!Holds(e, w));
	PSM_CHECK(w.touches == 0); // nothing touched for these
}

PSM_TEST(moved) {
	{
		World w;
		w.global = 4; // the guest map changed or a surface was dropped
		PSM_CHECK(!Holds(Kept(), w) && w.touches == 0);
	}
	{
		World w;
		w.gen = 6; // the surface's generation moved
		PSM_CHECK(!Holds(Kept(), w) && w.touches == 0);
	}
	{
		World w;
		w.serial = 10; // the touch replaced the texture object
		PSM_CHECK(!Holds(Kept(), w) && w.touches == 1);
	}
	{
		World w;
		w.serial = 0; // the surface became a target / mirror / has meta
		PSM_CHECK(!Holds(Kept(), w));
	}
	{
		World w;
		w.gen_after_touch = 7; // the touch moved the generation
		PSM_CHECK(!Holds(Kept(), w) && w.touches == 1);
	}
}

PSM_TEST_MAIN()
