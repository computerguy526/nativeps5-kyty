// KYTY_ALPHA_VIEW_READS_RED (psm_alpha_view.h): which views read red instead of the missing alpha. Port of the Kyty fork's
// 405fd020b (Crispy81). No GPU.
#include "graphics/psm/psm_alpha_view.h"
#include "psm_test.h"

namespace AV = Libs::Graphics::Psm::AlphaView;

PSM_TEST(word) {
	PSM_CHECK(AV::ParseOn("1") && !AV::ParseOn("0") && !AV::ParseOn(nullptr) && !AV::ParseOn(""));
}

PSM_TEST(r8_alpha_only_view_reads_red) {
	PSM_CHECK(AV::DstSel(AV::AllAlpha, AV::MetalR8Unorm, false, true) == AV::AllRed);
}

PSM_TEST(everything_else_is_left_alone) {
	PSM_CHECK(AV::DstSel(AV::AllAlpha, AV::MetalR8Unorm, false, false) == AV::AllAlpha); // word off
	PSM_CHECK(AV::DstSel(AV::AllAlpha, AV::MetalR8Unorm, true, true) == AV::AllAlpha);   // storage
	PSM_CHECK(AV::DstSel(AV::AllAlpha, 70u, false, true) == AV::AllAlpha);               // RGBA8Unorm
	PSM_CHECK(AV::DstSel(AV::AllAlpha, 30u, false, true) == AV::AllAlpha);               // RG8Unorm
	const uint32_t identity = 4u | 5u << 3u | 6u << 6u | 7u << 9u;
	PSM_CHECK(AV::DstSel(identity, AV::MetalR8Unorm, false, true) == identity);
	const uint32_t red_one = 4u | 4u << 3u | 4u << 6u | 1u << 9u; // X,X,X,1
	PSM_CHECK(AV::DstSel(red_one, AV::MetalR8Unorm, false, true) == red_one);
}

PSM_TEST_MAIN()
