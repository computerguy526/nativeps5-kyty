#pragma once
// NPS5_PSM_MSL_DUMP files carry a first line naming the guest program, so a dispatch of the GPU_TS report (its guest
// hash) finds its text: grep -l "guest program <hash>" <dir>/cs_*.metal. Only the dumped copy has it (the text that is
// compiled is untouched).
#include <cstdint>
#include <cstdio>
#include <string>

namespace Libs::Graphics::Psm::DumpHeader {

[[nodiscard]] inline std::string Line(uint64_t program, uint64_t guest) {
	char text[96];
	std::snprintf(text, sizeof(text), "// guest program %016llx guest %016llx\n", static_cast<unsigned long long>(program),
	              static_cast<unsigned long long>(guest));
	return text;
}

// The text to write: with the header when the guest program is known (guest 0: unknown, left as it is).
[[nodiscard]] inline std::string Dump(const std::string& msl, uint64_t program, uint64_t guest) {
	return guest == 0 ? msl : Line(program, guest) + msl;
}

} // namespace Libs::Graphics::Psm::DumpHeader
