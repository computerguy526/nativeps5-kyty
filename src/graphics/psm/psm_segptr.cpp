// SPDX-License-Identifier: GPL-2.0-only
#include "graphics/psm/psm_segptr.h"

#include <string>
#include <vector>

namespace Libs::Graphics::Psm {

namespace {

bool WordChar(char c) {
	return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

// The last identifier of a parameter declaration ("device T& t" -> "t").
std::string ParamName(const std::string& p) {
	size_t end = p.size();
	while (end > 0 && p[end - 1] == ' ') end--;
	size_t begin = end;
	while (begin > 0 && WordChar(p[begin - 1])) begin--;
	return p.substr(begin, end - begin);
}

} // namespace

bool MslSegmentPointers(std::string& msl, uint32_t segments) {
	if (segments == 0 || segments > SegmentMax) return false;
	const std::string key = "ulong get_bda_pointer(";
	const size_t      at  = msl.find(key);
	if (msl.find("psm_ptr_table(") != std::string::npos) return false; // already done
	if (at == std::string::npos || msl.find(key, at + 1) != std::string::npos) return false; // one definition
	const size_t open  = at + key.size();
	const size_t close = msl.find(')', open);
	if (close == std::string::npos) return false;
	const std::string params = msl.substr(open, close - open);
	std::vector<std::string> p;
	for (size_t pos = 0; pos <= params.size();) {
		size_t e = params.find(',', pos);
		if (e == std::string::npos) e = params.size();
		p.push_back(params.substr(pos, e - pos));
		pos = e + 1;
	}
	if (p.size() != 3) return false;
	const std::string addr = ParamName(p[0]), table = ParamName(p[1]);
	if (addr.empty() || table.empty() || p[0].find("ulong") == std::string::npos) return false;
	// A definition (a body follows), not a call: "{" after the parameter list. And the body reads the table as <t>._m0[..].
	const size_t brace = msl.find_first_not_of(" \n\r\t", close + 1);
	if (brace == std::string::npos || msl[brace] != '{') return false;
	if (msl.find(table + "._m0[", brace) == std::string::npos) return false;
	// The table version must test the 40-bit range itself (the segment block sits at index 2^26, where an address past 2^40
	// would otherwise read it): its text names the page count.
	const size_t body_end = msl.find("\n}", brace);
	if (body_end == std::string::npos || msl.find("67108864", brace) > body_end) return false;
	std::string wrapper;
	const std::string sb = std::to_string(SegmentBlockIndex) + "ul";
	wrapper += "static inline __attribute__((always_inline)) ulong get_bda_pointer(" + params + ")\n{\n";
	for (uint32_t k = 0; k < segments; k++) {
		const std::string b = sb + " + " + std::to_string(k * SegmentWords) + "ul";
		wrapper += "    {\n        const ulong psm_d" + std::to_string(k) + " = " + addr + " - " + table + "._m0[" + b + "];\n";
		wrapper += "        if (psm_d" + std::to_string(k) + " < " + table + "._m0[" + b + " + 1ul]) return " + table + "._m0[" + b + " + 2ul] + psm_d" +
		           std::to_string(k) + ";\n    }\n";
	}
	wrapper += "    return psm_ptr_table(" + addr + ", " + ParamName(p[1]) + ", " + ParamName(p[2]) + ");\n}\n";

	std::string out = msl.substr(0, at) + "ulong psm_ptr_table(" + msl.substr(open, close - open);
	// copy the rest of the table version up to the end of its body (matching braces), then the wrapper
	size_t depth = 0, i = brace;
	for (; i < msl.size(); i++) {
		if (msl[i] == '{') depth++;
		if (msl[i] == '}' && --depth == 0) {
			i++;
			break;
		}
	}
	if (depth != 0) return false;
	out += msl.substr(close, i - close) + "\n" + wrapper + msl.substr(i);
	msl = std::move(out);
	return true;
}

} // namespace Libs::Graphics::Psm
