#ifndef KYTY_GRAPHICS_PSM_FE2VERIFY_H_
#define KYTY_GRAPHICS_PSM_FE2VERIFY_H_

// NPS5_PSM_FEEDBACK_EARLY_VERIFY=<lo>-<hi>[,<lo>-<hi>...] (diagnosis, default off; with NPS5_PSM_FEEDBACK_EARLY=2): in the listed
// frames (presents, inclusive) the first NPS5_PSM_FEEDBACK_EARLY_VERIFY_MAX (48) draws that take the kill-form variant
// (psm_early_census.h TakesKillEarly) are drawn twice on the game's own inputs, and their colour targets compared word for word:
//   1. a pass of its own with the draw's targets and nothing drawn (pending clears / fills land), then every colour target is
//      copied aside ("before");
//   2. the draw with the early-tests variant, in a pass of its own; the targets are copied aside ("early") and "before" is
//      copied back;
//   3. the draw with the plain program, in a pass of its own (the frame goes on from this one: what the game sees is unchanged);
//   4. a kernel counts the 32-bit words where the targets differ from "early".
// The perf line says how many draws / targets were compared and how many words differed (expected: 0). Multisampled, 3D and
// layered targets are not compared. Only for the encoding thread. Diagnosis only: extra passes and copies in those frames.

#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace Libs::Graphics::Psm {
struct PassInfo;
}

namespace Libs::Graphics::Psm::Fe2Verify {

// The frame list (pure; tests).
struct Frames {
	std::vector<std::pair<uint64_t, uint64_t>> ranges;
	[[nodiscard]] bool Has(uint64_t frame) const {
		for (const auto& [lo, hi]: ranges) {
			if (frame >= lo && frame <= hi) return true;
		}
		return false;
	}
	[[nodiscard]] static Frames Parse(const char* list) {
		Frames f;
		for (const char* p = list; p != nullptr && *p != '\0';) {
			char*                    end = nullptr;
			const unsigned long long lo  = std::strtoull(p, &end, 10);
			if (end == p) break;
			unsigned long long hi = lo;
			p                     = end;
			if (*p == '-') {
				hi = std::strtoull(p + 1, &end, 10);
				if (end == p + 1) break;
				p = end;
			}
			if (hi >= lo) f.ranges.emplace_back(lo, hi);
			if (*p != ',') break;
			p++;
		}
		return f;
	}
};

// A verify frame with draws left to compare.
[[nodiscard]] bool Wanted(uint64_t frame);
// Step 1. False: nothing of the draw can be compared (no colour target, or none of a kind that can be copied); nothing was done
// then except ending the open pass.
[[nodiscard]] bool Begin(const PassInfo& pass);
// Step 2's copies (after the early draw was encoded).
void Middle();
// Steps 3-4 (after the plain draw was encoded). Not both drawn: counted as skipped, nothing compared.
void End(bool early_drawn, bool plain_drawn, uint64_t ps_hash);
// "draws n, targets n, differing targets n (words n), skipped n" since the last call ("" when nothing was asked).
[[nodiscard]] std::string TakeReport();

} // namespace Libs::Graphics::Psm::Fe2Verify

#endif // KYTY_GRAPHICS_PSM_FE2VERIFY_H_
