// The draws a player or a test switched off (psm_draw_skip.h), CPU only, with a made-up table.

#include "graphics/psm/psm_draw_skip.h"
#include "psm_test.h"

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;

namespace {

constexpr uint64_t Vertex = 0x1111, Pixel = 0x2222, Other = 0x3333;
ProgramList        g_none;

bool Off(uint64_t vertex, uint64_t pixel, uint32_t count, bool has_pixel = true) {
	return DrawSwitchedOff(g_none, g_none, vertex, pixel, has_pixel, count);
}
void Publish(const char* scene, const SceneSkip::Mask& mask) {
	static const auto table = SceneSkip::ParseTable("skip\tmeadow\tflowers\t1111\t2222\tn=600\n"
	                                                "skip\tmeadow\tgrass\t3333\t-\n");
	SceneSkip::g_active.Publish(SceneSkip::SelectActive(table, scene, mask));
}

} // namespace

PSM_TEST(nothing_is_left_out_by_default) {
	SceneSkip::g_active.Publish({});
	PSM_CHECK(!Off(Vertex, Pixel, 600) && !Off(Other, 0, 3, false));
	Publish("meadow", SceneSkip::kAllOn);
	PSM_CHECK(!Off(Vertex, Pixel, 600));
}

PSM_TEST(flowers_off) {
	Publish("meadow", {0, 100, 100, 100});
	PSM_CHECK(Off(Vertex, Pixel, 600));
	PSM_CHECK(!Off(Vertex, Pixel, 601) && !Off(Vertex, Pixel, 0)); // another mesh, an indirect draw
	PSM_CHECK(!Off(Vertex, Other, 600) && !Off(Vertex, Pixel, 600, false)); // another pixel program, none
	PSM_CHECK(!Off(Other, 0, 3, false));                                    // grass stays
	Publish("cave", {0, 100, 100, 100});
	PSM_CHECK(!Off(Vertex, Pixel, 600)); // another scene
	Publish("meadow", {50, 0, 100, 100});
	PSM_CHECK(!Off(Vertex, Pixel, 600)); // thinned is not off
	PSM_CHECK(Off(Other, 0, 3, false) && Off(Other, Pixel, 0)); // any pixel program, any count
	SceneSkip::g_active.Publish({});
}

PSM_TEST(program_lists) {
	ProgramList vertices, pixels;
	PSM_EQ(vertices.Parse("1111,abc"), int64_t {2});
	PSM_EQ(pixels.Parse(nullptr), int64_t {0});
	PSM_CHECK(DrawSwitchedOff(vertices, pixels, Vertex, Pixel, true, 3));
	PSM_CHECK(DrawSwitchedOff(vertices, pixels, 0xabc, 0, false, 0));
	PSM_CHECK(!DrawSwitchedOff(vertices, pixels, Other, Vertex, true, 3));
	PSM_EQ(vertices.Parse(""), int64_t {0});
	PSM_EQ(pixels.Parse("2222"), int64_t {1});
	PSM_CHECK(DrawSwitchedOff(vertices, pixels, Vertex, Pixel, true, 3));
	PSM_CHECK(!DrawSwitchedOff(vertices, pixels, Vertex, Pixel, false, 3));
	PSM_EQ(pixels.Parse("zz"), int64_t {0});
}

PSM_TEST_MAIN()
