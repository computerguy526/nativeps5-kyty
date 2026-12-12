// SPDX-License-Identifier: GPL-2.0-only
#ifndef KEEL_CP_PORTS_H_
#define KEEL_CP_PORTS_H_

// keel/cp_ports.h (design 2.2): what the command processor needs besides keel/render.h. Function pointers; ports_kyty.cpp fills
// them from Kyty's VideoOut / EventQueue / Memory until keel_vout / keel_gmem land. A fake fills them in tests.
// Plain C++: no Kyty header.

#include <cstdint>

namespace Keel::Cp {

struct Ports {
	uint32_t abi  = 1;
	uint32_t size = 0; // set by the filler to sizeof(Ports)
	// events to the game
	void (*interrupt)(int event_id, uint32_t context_id) = nullptr;   // EOP interrupt -> the game's event queue
	void (*wake_address)(uint64_t guest_addr)            = nullptr;   // a label the game may sleep on was written
	// flips (VideoOut owns buffers and the flip queue)
	int  (*flip_submit)(int handle, int index, int mode, int64_t arg, uint64_t* request_id) = nullptr; // <0: SCE error
	void (*flip_wait_slot)(int handle)                   = nullptr;
	void (*flip_complete)(uint64_t request_id)           = nullptr;
	bool (*flip_done)(int handle, int index)             = nullptr;
	void (*flip_prepare)(uint64_t request_id)            = nullptr; // CPU flips: FlipQueue::Prepare at the op (the present is recorded there)
	bool (*flip_pending)(int handle, int index, uint64_t before) = nullptr; // KYTY_FLIP_WATERMARK: before = UINT64_MAX for "all"
	uint64_t (*flip_next_request_id)()                   = nullptr; // read at Submit time to take the watermark
	// guest memory (keel/gmem.h names; KEEL_GMEM=0: Kyty's tracker behind the same calls)
	const uint8_t* (*read_ptr)(uint64_t addr, uint64_t size)       = nullptr; // NULL: not mapped whole
	bool (*copy_out)(uint64_t addr, void* dst, uint64_t size)      = nullptr; // never faults
	bool (*write)(uint64_t addr, const void* src, uint64_t size)   = nullptr; // through the alias; tells the renderer
	// time
	uint64_t (*reference_clock)() = nullptr; // the guest GPU clock (label data_sel = clock)
	uint64_t (*now_ns)()          = nullptr;
	// optional: the host's frame-boundary hooks after each guest flip (Kyty CpFlipHooks: live switches, scene poll with the foliage
	// lever's scene, page manager). Null = none. Not part of Complete().
	void (*after_flip)() = nullptr;

	[[nodiscard]] bool Complete() const noexcept {
		return interrupt && wake_address && flip_submit && flip_wait_slot && flip_complete && flip_done && flip_prepare && flip_pending && flip_next_request_id && read_ptr && copy_out &&
		       write && reference_clock && now_ns;
	}
};

} // namespace Keel::Cp

#endif // KEEL_CP_PORTS_H_
