// SPDX-License-Identifier: GPL-2.0-only
#ifndef KEEL_RENDER_H_
#define KEEL_RENDER_H_

// keel/render.h (design 2.3): the table the GPU front end (command processor, AGC, VideoOut) calls to reach a renderer.
// psm implements it (graphics/psm/psm_keel.mm). Plain C++: no Objective-C, no Kyty and no psm header, so a fake renderer
// (tests/keel) can stand in. Behaviour reference for every field: the Vulkan-class seam in psm_seam*.mm that this replaces.
//
// Milestone 1 of workstream seam routes the groups whose front-end code is a pure marshalling step: draws and dispatches,
// GPU-timeline memory operations, guest memory notifications, present. The groups that are still tied to Kyty's scheduler
// state (tick and pass mirrors, labels, flush policy, end-of-pipe) stay in psm_seam_sync.mm; their fields are declared here as
// the target shape and stay null until moved (Renderer::Has() says which are set).

#include <cstddef>
#include <cstdint>

#include "keel/regs.h"

namespace Keel {

inline constexpr uint32_t kRenderAbi = 1;

struct DrawAuto {
	uint32_t vertex_count = 0, instance_count = 0, first_vertex = 0, first_instance = 0;
	bool     offsets_from_args = false; // the offsets come from an indirect record read on the CPU
	uint32_t rt_slice_offset   = 0;
	uint64_t gpu_instance_address = 0;  // nonzero: the instance count is this guest dword
};
struct DrawIndex {
	uint32_t index_count = 0;
	uint64_t index_addr  = 0; // guest address
	uint32_t instance_count = 0;
	uint32_t index_type  = 0; // 0 = 16 bit, 1 = 32 bit, 2 = 8 bit (already masked)
	int32_t  base_vertex = 0;
	uint32_t first_instance = 0;
	bool     offsets_from_args = false;
	uint32_t rt_slice_offset   = 0;
	uint64_t gpu_instance_address = 0;
};
struct DrawIndirect {
	uint64_t args_addr = 0;
	uint32_t stride = 0, max_count = 1;
	uint64_t count_addr = 0; // nonzero: min(*count_addr, max_count) records
	bool     indexed = false;
	uint64_t index_base_addr = 0;
	uint32_t index_buffer_size = 0; // elements
	uint32_t index_type = 0;
};
struct Dispatch {
	uint32_t groups[3] = {1, 1, 1};
	uint32_t mode      = 0; // COMPUTE_DISPATCH_INITIATOR
	uint64_t indirect_addr = 0; // guest address of {x, y, z}; 0: direct
	bool     async     = false; // an async compute queue
};
struct EopAction { // target shape of the twelve WriteAtEndOfPipe* variants (not routed yet)
	uint64_t dst = 0, value = 0;
	uint8_t  value_bytes = 0; // 0: no write; 4 or 8
	bool     gds = false, write_back = false;
	uint32_t gds_dw_offset = 0;
	int      interrupt_id = -1;
	uint32_t interrupt_arg = 0;
	bool     flip = false;
	int      vo_handle = 0, vo_buffer = 0, vo_mode = 0;
	int64_t  flip_arg = 0;
	uint64_t flip_request = 0;
};
enum class WaitReason : uint8_t { CpuRead, Label, Flip, Unmap, Idle, Shutdown };

struct PresentInfo {
	uint64_t address = 0;
	uint32_t width = 0, height = 0, pitch = 0, format = 0;
	bool     swap_rb = false, hdr = false;
};

struct Renderer {
	uint32_t abi  = kRenderAbi;
	uint32_t size = sizeof(Renderer);

	// lifecycle
	void (*shutdown)() = nullptr;
	// draws and dispatches (recording thread, packet order)
	void (*draw_auto)(uint64_t submit_id, const Regs&, const DrawAuto&)    = nullptr;
	void (*draw_index)(uint64_t submit_id, const Regs&, const DrawIndex&)  = nullptr;
	bool (*draw_indirect)(uint64_t submit_id, const Regs&, const DrawIndirect&) = nullptr; // false: not encoded
	void (*dispatch)(uint64_t submit_id, const Regs&, const Dispatch&)     = nullptr;
	// GPU-timeline memory operations
	void (*fill)(uint64_t dst, uint64_t bytes, uint32_t value, bool dst_gds)                          = nullptr;
	void (*copy)(uint64_t dst, uint64_t src, uint64_t bytes, bool dst_gds, bool src_gds)             = nullptr;
	bool (*write_data)(uint64_t dst, const void* data, uint64_t bytes)                                = nullptr; // false: the CP writes it on the CPU
	void (*read_gds)(uint32_t* dst, uint32_t dw_offset, uint32_t dw_count)                            = nullptr; // waits
	// guest memory (any thread; handle_fault in signal-handler context)
	void (*on_map)(uint64_t addr, uint64_t size)                  = nullptr;
	void (*on_unmap)(uint64_t addr, uint64_t size)                = nullptr; // also drops the textures over the range
	bool (*handle_fault)(uint64_t addr, bool is_write)            = nullptr;
	bool (*note_cpu_write)(uint64_t addr, uint64_t size)          = nullptr;
	bool (*is_mapped)(uint64_t addr, uint64_t size)               = nullptr;
	bool (*on_cpu_read)(uint64_t addr, uint64_t size)             = nullptr; // settle what the GPU owes there
	bool (*gpu_write_pending)(uint64_t addr, uint64_t size)       = nullptr;
	// stream control
	void (*wait_idle)(WaitReason)                                 = nullptr;
	// present (recording thread, at the flip packet)
	void (*present)(const PresentInfo&)                           = nullptr;
	// target shape, not routed yet (null)
	void (*end_of_pipe)(uint64_t submit_id, const EopAction&)     = nullptr;

	[[nodiscard]] bool HasCore() const noexcept {
		return draw_auto && draw_index && draw_indirect && dispatch && fill && copy && write_data && read_gds && on_map &&
		       on_unmap && handle_fault && note_cpu_write && is_mapped && on_cpu_read && gpu_write_pending && wait_idle &&
		       present && shutdown;
	}
};

// The renderer the front end calls. psm_keel.mm installs psm's at load; a test installs a fake. Never null once a
// renderer is installed; calls before that are a programming error (Current() returns null).
void            SetRenderer(const Renderer* renderer) noexcept;
const Renderer* Current() noexcept;

} // namespace Keel

#endif // KEEL_RENDER_H_
