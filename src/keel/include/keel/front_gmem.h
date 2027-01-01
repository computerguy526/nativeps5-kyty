// SPDX-License-Identifier: GPL-2.0-only
#ifndef KEEL_FRONT_GMEM_H_
#define KEEL_FRONT_GMEM_H_

// KEEL_GMEM=0|1|2 (hybrid/kytyGpuBridge.cpp): 0 off (default), 1 the gmem range table is fed with every registration but nothing reads
// it, 2 shadow (compared with the host's table and Kyty's reads). Anything else is 0. Pure.

namespace Keel::Front {

[[nodiscard]] constexpr int GmemMode(const char* text) noexcept {
	return text != nullptr && (text[0] == '1' || text[0] == '2') && text[1] == 0 ? text[0] - '0' : 0;
}

} // namespace Keel::Front

#endif // KEEL_FRONT_GMEM_H_
