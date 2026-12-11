// SPDX-License-Identifier: GPL-2.0-only
// Keel::PsmRegsHash over the real register-file classes (graphics/guest_gpu/hardwareContext.h), synthetic values. No GPU.
// psm-src: src/graphics/psm/psm_keel_regs.mm
#include "graphics/guest_gpu/hardwareContext.h"
#include "keel/render.h"
#include "psm_test.h"

#include <new>

using namespace Libs::Graphics;

namespace {
uint64_t Hash(const Keel::Regs& r, uint64_t* n = nullptr) {
	uint64_t h = 0, count = 0;
	Keel::PsmRegsHash(r, &h, &count);
	if (n != nullptr) *n = count;
	return h;
}
// Objects placed in zeroed storage so that padding is the same in every instance.
template <class T> T* Make(void* storage) {
	std::memset(storage, 0, sizeof(T));
	return new (storage) T();
}
} // namespace

PSM_TEST(same_state_same_digest_and_a_change_moves_it) {
	alignas(16) static uint8_t sa[sizeof(HW::Context)], sb[sizeof(HW::Context)];
	alignas(16) static uint8_t ua[sizeof(HW::UserConfig)], ub[sizeof(HW::UserConfig)];
	alignas(16) static uint8_t ha[sizeof(HW::Shader)], hb[sizeof(HW::Shader)];
	auto *ca = Make<HW::Context>(sa), *cb = Make<HW::Context>(sb);
	auto *ia = Make<HW::UserConfig>(ua), *ib = Make<HW::UserConfig>(ub);
	auto *sa_ = Make<HW::Shader>(ha), *sb_ = Make<HW::Shader>(hb);
	const Keel::Regs a {ca, ia, sa_}, b {cb, ib, sb_};
	uint64_t n = 0;
	const auto base = Hash(a, &n);
	PSM_CHECK(base == Hash(b));
	PSM_EQ(n, sizeof(HW::Context) + sizeof(HW::UserConfig) + sizeof(HW::Shader));
	ca->SetDepthCountControl(0x1234);
	PSM_CHECK(Hash(a) != base);
	cb->SetDepthCountControl(0x1234);
	PSM_CHECK(Hash(a) == Hash(b));
}

PSM_TEST(missing_parts_are_skipped_and_counted) {
	const Keel::Regs none;
	uint64_t n = 99;
	const auto h = Hash(none, &n);
	PSM_EQ(n, 0u);
	PSM_CHECK(h == 0xcbf29ce484222325ull); // the FNV offset: nothing hashed
}

PSM_TEST_MAIN()
