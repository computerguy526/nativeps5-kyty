// SPDX-License-Identifier: GPL-2.0-only
// keel/front_eop.h: the twelve WriteAtEndOfPipe* variants as data. Differential: the action sequence derived from the plan
// against the sequence each variant's own function produced before the plan existed (psm_seam_sync.mm, transcribed below). No GPU.
#include "keel/front_eop.h"
#include "psm_test.h"

#include <string>
#include <vector>

using namespace Keel::Front;

namespace {
// What the plan makes happen, in order (the executor RunEop in psm_seam_sync.mm, restated over strings).
std::vector<std::string> FromPlan(EopVariant v) {
	const auto p = EopPlanFor(v);
	std::vector<std::string> out;
	if (p.log == EopLog::Eop) out.push_back("log eop " + std::to_string(p.log_bytes));
	if (p.log == EopLog::EopInt) out.push_back("log eop-int " + std::to_string(p.log_bytes));
	if (p.barrier) out.push_back("barrier gfx-eop");
	if (p.flip && p.interrupt) out.push_back("defer generic: flip, then interrupt ctx 0");
	else if (p.flip) out.push_back("defer generic: flip");
	else if (p.interrupt) out.push_back("defer eop-interrupt: interrupt ctx");
	return out;
}

// The old functions, one per variant, as they were written.
std::vector<std::string> Old(EopVariant v) {
	switch (v) {
		case EopVariant::Write32:
		case EopVariant::WriteBack32: return {"log eop 4", "barrier gfx-eop"};
		case EopVariant::Write64:
		case EopVariant::WriteBack64: return {"log eop 8", "barrier gfx-eop"};
		case EopVariant::WriteGds32: return {"barrier gfx-eop"};
		case EopVariant::Interrupt32:
		case EopVariant::InterruptWriteBack32: return {"log eop-int 4", "barrier gfx-eop", "defer eop-interrupt: interrupt ctx"};
		case EopVariant::Interrupt64:
		case EopVariant::InterruptWriteBack64: return {"log eop-int 8", "barrier gfx-eop", "defer eop-interrupt: interrupt ctx"};
		case EopVariant::OnlyFlip:
		case EopVariant::Flip32: return {"defer generic: flip"};
		case EopVariant::InterruptWriteBackFlip32: return {"defer generic: flip, then interrupt ctx 0"};
		case EopVariant::Count: break;
	}
	return {};
}
} // namespace

PSM_TEST(every_variant_matches_its_old_function) {
	for (int i = 0; i < static_cast<int>(EopVariant::Count); i++) {
		const auto v = static_cast<EopVariant>(i);
		PSM_CHECK(FromPlan(v) == Old(v));
		PSM_CHECK(!Old(v).empty());
	}
}

PSM_TEST(only_the_interrupt_only_variants_use_the_eop_interrupt_kind) {
	for (int i = 0; i < static_cast<int>(EopVariant::Count); i++) {
		const auto p = EopPlanFor(static_cast<EopVariant>(i));
		PSM_CHECK(p.eop_kind == (p.interrupt && !p.flip));
	}
}

PSM_TEST(flip_variants_have_no_barrier_and_label_variants_always_have_one) {
	for (int i = 0; i < static_cast<int>(EopVariant::Count); i++) {
		const auto p = EopPlanFor(static_cast<EopVariant>(i));
		if (p.flip) PSM_CHECK(!p.barrier);
		if (p.log != EopLog::None) PSM_CHECK(p.barrier && (p.log_bytes == 4 || p.log_bytes == 8));
	}
}

PSM_TEST(unknown_variant_does_nothing) {
	const auto p = EopPlanFor(EopVariant::Count);
	PSM_CHECK(!p.barrier && !p.interrupt && !p.flip && p.log == EopLog::None);
}

PSM_TEST_MAIN()
