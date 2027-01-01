// psm-src: src/graphics/psm/psm_segptr.cpp
// psm-src: src/graphics/psm/psm_spirv.cpp
// psm-flags: -I/opt/homebrew/opt/spirv-cross/include -DXXH_INLINE_ALL
// psm-flags: /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-msl.a /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-glsl.a /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-core.a
// NPS5_PSM_FEEDBACK_EARLY (psm_feedback_early.h, ShaderFlagFeedbackEarly): which pixel modules get [[early_fragment_tests]] (only those
// whose sole memory writes are the bindless feedback, without discard / depth or mask export), and that the converter's text
// carries it with the flag and not without. Synthetic shaders (psm_feedback_early_spv.inc); no GPU.
#include "graphics/psm/psm_feedback_early.h"
#include "graphics/psm/psm_spirv.h"
#include "psm_test.h"

#include <cstdint>
#include <vector>

using namespace Libs::Graphics::Psm;
using Libs::Graphics::ShaderType;
namespace FE = Libs::Graphics::Psm::FeedbackEarly;

namespace {
#include "psm_feedback_early_spv.inc"
#include "psm_feedback_early_kill_spv.inc"

template <size_t N>
FE::Verdict V(const uint32_t (&w)[N]) {
	return FE::Check(std::span<const uint32_t>(w, N)).verdict;
}
template <size_t N>
std::string Msl(const uint32_t (&w)[N], uint32_t flags) {
	const auto r = SpirvToMsl(std::span<const uint32_t>(w, N), ShaderType::Pixel, flags);
	return r.error.empty() ? r.msl : "ERROR " + r.error;
}
bool HasEarly(const std::string& msl) {
	return msl.find("early_fragment_tests") != std::string::npos;
}
} // namespace

PSM_TEST(word) {
	PSM_CHECK(FE::ParseOn("1") && !FE::ParseOn("0") && !FE::ParseOn(nullptr) && !FE::ParseOn(""));
	PSM_CHECK(FE::Mode("1") == 1 && FE::Mode("2") == 2 && FE::Mode("0") == 0 && FE::Mode(nullptr) == 0 && FE::Mode("x") == 0);
	PSM_CHECK(FE::ParseOn("2")); // =2 includes =1's form
}

// NPS5_PSM_FEEDBACK_EARLY=2 (KillEarlyOk, ShaderFlagKillEarly): only a discard + feedback program with no other write / export.
template <size_t N>
bool KillOk(const uint32_t (&w)[N]) {
	return FE::KillEarlyOk(FE::Check(std::span<const uint32_t>(w, N)));
}

PSM_TEST(kill_form_verdicts) {
	PSM_CHECK(KillOk(Spv_fb_discard));
	PSM_CHECK(!KillOk(Spv_fb_discard_guest)); // a guest write: the discard must decide it, late
	PSM_CHECK(!KillOk(Spv_fb_discard_depth)); // depth export
	PSM_CHECK(!KillOk(Spv_fb_discard_mask));  // sample-mask export
	PSM_CHECK(!KillOk(Spv_discard_only));     // no store of ours: Metal tests early already
	PSM_CHECK(!KillOk(Spv_fb_only));          // no discard: =1's form, not this one
	PSM_CHECK(!KillOk(Spv_fb_early));
	PSM_CHECK(!KillOk(Spv_fb_guest));
	PSM_CHECK(FE::Check(std::span<const uint32_t>(Spv_fb_discard_guest, std::size(Spv_fb_discard_guest))).other_writes);
	PSM_CHECK(FE::Check(std::span<const uint32_t>(Spv_fb_discard_depth, std::size(Spv_fb_discard_depth))).depth_export);
}

PSM_TEST(kill_form_converter_text) {
	// Negative control: the plain text of a discard program has no early tests, with or without =1's flag.
	PSM_CHECK(!HasEarly(Msl(Spv_fb_discard, ShaderFlagNone)));
	PSM_CHECK(!HasEarly(Msl(Spv_fb_discard, ShaderFlagFeedbackEarly)));
	const auto before = KillEarlyCount(true);
	const auto on     = Msl(Spv_fb_discard, ShaderFlagKillEarly);
	PSM_CHECK(on.rfind("ERROR", 0) != 0);
	PSM_CHECK(HasEarly(on) && on.find("discard_fragment") != std::string::npos);
	PSM_CHECK(KillEarlyCount(true) == before + 1);
	// With both flags (=2 asks for both on such a draw) the same.
	PSM_CHECK(Msl(Spv_fb_discard, ShaderFlagKillEarly | ShaderFlagFeedbackEarly) == on);
	// Left as they are: the variant's text is the plain one.
	const auto kept = KillEarlyCount(false);
	PSM_CHECK(Msl(Spv_fb_discard_guest, ShaderFlagKillEarly) == Msl(Spv_fb_discard_guest, ShaderFlagNone));
	PSM_CHECK(Msl(Spv_fb_discard_depth, ShaderFlagKillEarly) == Msl(Spv_fb_discard_depth, ShaderFlagNone));
	PSM_CHECK(Msl(Spv_discard_only, ShaderFlagKillEarly) == Msl(Spv_discard_only, ShaderFlagNone));
	PSM_CHECK(Msl(Spv_fb_only, ShaderFlagKillEarly) == Msl(Spv_fb_only, ShaderFlagNone));
	PSM_CHECK(KillEarlyCount(false) == kept + 4);
	// The bit is merged groups' for compute: a pixel module with it is not refused as "merged groups".
	PSM_CHECK(Msl(Spv_fb_only, ShaderFlagKillEarly).rfind("ERROR", 0) != 0);
}

PSM_TEST(verdicts) {
	PSM_CHECK(V(Spv_fb_only) == FE::Verdict::Early);   // feedback + Function-array writes + colour output
	PSM_CHECK(V(Spv_fb_atomic) == FE::Verdict::Early); // an atomic on the feedback is still only the feedback
	PSM_CHECK(V(Spv_fb_discard) == FE::Verdict::Discard);
	PSM_CHECK(V(Spv_fb_guest) == FE::Verdict::OtherWrites);
	PSM_CHECK(V(Spv_fb_atomic_guest) == FE::Verdict::OtherWrites);
	PSM_CHECK(V(Spv_fb_image) == FE::Verdict::OtherWrites);
	PSM_CHECK(V(Spv_fb_depth) == FE::Verdict::DepthExport);
	PSM_CHECK(V(Spv_fb_mask) == FE::Verdict::MaskExport);
	PSM_CHECK(V(Spv_fb_early) == FE::Verdict::AlreadyEarly);
	PSM_CHECK(V(Spv_no_writes) == FE::Verdict::NoFeedback); // nothing of ours to undo: left alone
	PSM_CHECK(FE::Check(std::span<const uint32_t>()).verdict == FE::Verdict::Malformed);
	const uint32_t junk[] = {0x07230203u, 0x00010000u, 0, 8, 0, 0x00000000u};
	PSM_CHECK(FE::Check(junk).verdict == FE::Verdict::Malformed); // zero word count
}

PSM_TEST(add_early_tests_words) {
	std::vector<uint32_t> w(std::begin(Spv_fb_only), std::end(Spv_fb_only));
	const auto            r = FE::Check(w);
	PSM_CHECK(r.verdict == FE::Verdict::Early && r.entry != 0 && r.feedback_writes >= 2);
	PSM_CHECK(FE::AddEarlyTests(w, r.entry));
	PSM_CHECK(w.size() == std::size(Spv_fb_only) + 3);
	PSM_CHECK(FE::Check(w).verdict == FE::Verdict::AlreadyEarly); // the mode is where a reader finds it
}

PSM_TEST(converter_text) {
	// Negative control: without the flag no module gets early tests it did not ask for.
	PSM_CHECK(!HasEarly(Msl(Spv_fb_only, ShaderFlagNone)));
	PSM_CHECK(HasEarly(Msl(Spv_fb_early, ShaderFlagNone)));
	const auto before = FeedbackEarlyCount(FE::Verdict::Early);
	const auto on     = Msl(Spv_fb_only, ShaderFlagFeedbackEarly);
	PSM_CHECK(on.rfind("ERROR", 0) != 0);
	PSM_CHECK(HasEarly(on));
	PSM_CHECK(on.find("o [[color(0)]]") != std::string::npos || on.find("[[color(0)]]") != std::string::npos);
	PSM_CHECK(FeedbackEarlyCount(FE::Verdict::Early) == before + 1);
	PSM_CHECK(!HasEarly(Msl(Spv_fb_discard, ShaderFlagFeedbackEarly)));
	PSM_CHECK(!HasEarly(Msl(Spv_fb_guest, ShaderFlagFeedbackEarly)));
	PSM_CHECK(!HasEarly(Msl(Spv_fb_depth, ShaderFlagFeedbackEarly)));
	PSM_CHECK(!HasEarly(Msl(Spv_no_writes, ShaderFlagFeedbackEarly)));
	PSM_CHECK(FeedbackEarlyCount(FE::Verdict::Discard) >= 1 && FeedbackEarlyCount(FE::Verdict::OtherWrites) >= 1);
}

// NPS5_PSM_FEEDBACK_DROP (DropFeedback, ShaderFlagFeedbackDrop): the feedback stores go, nothing else does.
template <size_t N>
FE::Drop DropOf(const uint32_t (&w)[N], std::vector<uint32_t>& out) {
	out.assign(std::begin(w), std::end(w));
	return FE::DropFeedback(out);
}

PSM_TEST(drop_words) {
	std::vector<uint32_t> w;
	// Only feedback writes (a plain store + the chunk-summary store behind a branch): both go, the module has no writes left.
	auto d = DropOf(Spv_fb_only, w);
	PSM_CHECK(d.dropped && d.removed == 2 && d.verdict == FE::Verdict::Early);
	PSM_CHECK(w.size() == std::size(Spv_fb_only) - 6); // two OpStore of 3 words
	auto after = FE::Check(w);
	PSM_CHECK(after.verdict == FE::Verdict::NoFeedback && after.feedback_writes == 0);
	// Discard / depth export: the store goes, the rest of the verdict stays.
	d = DropOf(Spv_fb_discard, w);
	PSM_CHECK(d.dropped && d.removed == 1);
	after = FE::Check(w);
	PSM_CHECK(after.verdict == FE::Verdict::Discard && after.feedback_writes == 0);
	d = DropOf(Spv_fb_depth, w);
	PSM_CHECK(d.dropped && FE::Check(w).feedback_writes == 0 && FE::Check(w).verdict == FE::Verdict::DepthExport);
	d = DropOf(Spv_fb_early, w);
	PSM_CHECK(d.dropped && FE::Check(w).verdict == FE::Verdict::AlreadyEarly);
	// Untouched: other writes (guest buffer, image, a guest atomic), an atomic with a result on the feedback, no feedback.
	d = DropOf(Spv_fb_guest, w);
	PSM_CHECK(!d.dropped && d.verdict == FE::Verdict::OtherWrites && w.size() == std::size(Spv_fb_guest));
	d = DropOf(Spv_fb_image, w);
	PSM_CHECK(!d.dropped && w.size() == std::size(Spv_fb_image));
	d = DropOf(Spv_fb_atomic_guest, w);
	PSM_CHECK(!d.dropped && w.size() == std::size(Spv_fb_atomic_guest));
	d = DropOf(Spv_fb_atomic, w);
	PSM_CHECK(!d.dropped && d.verdict == FE::Verdict::Early && w.size() == std::size(Spv_fb_atomic));
	d = DropOf(Spv_no_writes, w);
	PSM_CHECK(!d.dropped && d.verdict == FE::Verdict::NoFeedback && w.size() == std::size(Spv_no_writes));
	std::vector<uint32_t> junk = {0x07230203u, 0x00010000u, 0, 8, 0, 0x00000000u};
	PSM_CHECK(!FE::DropFeedback(junk).dropped && junk.size() == 6);
}

PSM_TEST(drop_converter_text) {
	// Negative control: without the flag the feedback store is in the text.
	const auto off = Msl(Spv_fb_discard, ShaderFlagNone);
	PSM_CHECK(off.rfind("ERROR", 0) != 0);
	const auto before = FeedbackDropCount(true);
	const auto on     = Msl(Spv_fb_discard, ShaderFlagFeedbackDrop);
	PSM_CHECK(on.rfind("ERROR", 0) != 0);
	PSM_CHECK(on != off);
	PSM_CHECK(on.find("discard_fragment") != std::string::npos);
	PSM_CHECK(FeedbackDropCount(true) == before + 1);
	// Without any write left Metal needs no early_fragment_tests: the text does not ask for them either.
	const auto only = Msl(Spv_fb_only, ShaderFlagFeedbackDrop);
	PSM_CHECK(only.rfind("ERROR", 0) != 0 && !HasEarly(only));
	const auto kept = FeedbackDropCount(false);
	PSM_CHECK(Msl(Spv_fb_guest, ShaderFlagFeedbackDrop) == Msl(Spv_fb_guest, ShaderFlagNone));
	PSM_CHECK(FeedbackDropCount(false) == kept + 1);
	// Not a pixel stage: the flag changes nothing.
	const auto vs_on = SpirvToMsl(std::span<const uint32_t>(Spv_fb_only, std::size(Spv_fb_only)), ShaderType::Vertex, ShaderFlagFeedbackDrop);
	const auto vs_off = SpirvToMsl(std::span<const uint32_t>(Spv_fb_only, std::size(Spv_fb_only)), ShaderType::Vertex, ShaderFlagNone);
	PSM_CHECK(vs_on.msl == vs_off.msl && vs_on.error == vs_off.error);
}

PSM_TEST_MAIN()
