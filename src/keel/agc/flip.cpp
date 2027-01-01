// SPDX-License-Identifier: GPL-2.0-only
// Keel AGC (workstream D): a port of the matching functions of src/libs/agc.cpp (Kyty). The
// bytes they write must stay equal to Kyty's; tests/keel/KeelAgcDiffTests.cpp checks that.
#include "keel/agc/internal.h"

namespace Keel::Agc {

uint32_t* AgcDcbSetFlip(CommandBuffer* buf, uint32_t video_out_handle,
                                      int32_t display_buffer_index, uint32_t flip_mode,
                                      int64_t flip_arg) {
	Env::Get().note_flip_packet();


	KEEL_AGC_NOT_IMPL(buf == nullptr);

	auto* cmd = buf->AllocateDW(6);

	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	cmd[0] = KEEL_PM4(6, Pm4::IT_NOP, Pm4::R_FLIP);
	cmd[1] = video_out_handle;
	cmd[2] = display_buffer_index;
	cmd[3] = flip_mode;
	cmd[4] = static_cast<uint32_t>(static_cast<uint64_t>(flip_arg) & 0xffffffffu);
	cmd[5] = static_cast<uint32_t>((static_cast<uint64_t>(flip_arg) >> 32u) & 0xffffffffu);

	return cmd;
}

} // namespace Keel::Agc
