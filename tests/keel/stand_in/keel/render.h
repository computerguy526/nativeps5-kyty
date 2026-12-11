// Test stand-in: the declarations of design section 2.3 (work/research/kytyless-design-2026-12-11.md),
// verbatim, until the integrator's real src/keel/include/keel/render.h is merged. The trace adapter
// (src/keel/trace/traceRenderer.cpp) must compile against both.
#pragma once
#include <cstdint>
namespace Keel {
struct Regs {
	uint32_t words[8];
};
struct HostWindow {};
struct DrawAuto   { uint32_t vertex_count, instance_count, first_vertex, first_instance; uint8_t offset_source;
                    uint32_t rt_slice_offset; uint64_t gpu_instance_address; };
struct DrawIndex  { uint32_t index_count; uint64_t index_addr; uint32_t instance_count, index_type_and_size;
                    int32_t base_vertex; uint32_t first_instance; uint8_t offset_source; uint32_t rt_slice_offset;
                    uint64_t gpu_instance_address; };
struct DrawIndirect { uint64_t args_addr; uint32_t stride, max_count; uint64_t count_addr; bool indexed;
                      uint64_t index_base_addr; uint32_t index_buffer_size, index_type_and_size; };
struct Dispatch   { uint64_t indirect_addr; uint32_t x, y, z, initiator; bool ordered; };
struct EopAction  {
    uint64_t dst;  uint64_t value;  uint8_t value_bytes;
    bool gds, write_back;  uint32_t gds_dw_offset;
    int  interrupt_id;  uint32_t interrupt_arg;
    bool flip;  int vo_handle, vo_buffer, vo_mode;  int64_t flip_arg;  uint64_t flip_clock; };
enum class WaitReason : uint8_t { CpuRead, Label, Flip, Unmap, Idle, Shutdown };
struct Renderer {
    bool (*start)(const struct HostWindow*);   void (*shutdown)();   void (*guest_ready)();
    void (*draw_auto)(uint64_t submit_id, const Regs&, const DrawAuto&);
    void (*draw_index)(uint64_t submit_id, const Regs&, const DrawIndex&);
    void (*draw_indirect)(uint64_t submit_id, const Regs&, const DrawIndirect&);
    void (*dispatch)(uint64_t submit_id, Regs&, const Dispatch&);
    void (*fill)(uint64_t dst, uint64_t bytes, uint32_t value, bool dst_gds);
    void (*copy)(uint64_t dst, uint64_t src, uint64_t bytes, bool dst_gds, bool src_gds);
    bool (*write_data)(uint64_t dst, const void* data, uint64_t bytes);
    void (*read_gds)(uint32_t* dst, uint32_t dw_offset, uint32_t dw_count);
    void (*end_of_pipe)(uint64_t submit_id, const EopAction&);
    void (*begin_stream)(const Regs&);   void (*end_stream)();
    uint64_t (*flush)(uint8_t cause, bool force);   void (*wait)(uint64_t tick, WaitReason);   void (*wait_idle)(WaitReason);
    uint64_t (*backlog)();   void (*hold_flush)(bool);
    void (*defer)(void (*fn)(void*), void* arg, uint8_t kind);
    void (*on_map)(uint64_t addr, uint64_t size);    void (*on_unmap)(uint64_t addr, uint64_t size);
    bool (*handle_fault)(uint64_t addr, bool is_write);
    bool (*note_cpu_write)(uint64_t addr, uint64_t size);
    void (*note_protection)(uint64_t addr, uint64_t size, bool read, bool write);
    bool (*on_cpu_read)(uint64_t addr, uint64_t size);
    bool (*gpu_write_pending)(uint64_t addr, uint64_t size);
    void (*flip)(int vo_handle, uint64_t buffer_addr, uint32_t width, uint32_t height, uint32_t pitch, uint32_t format, int64_t flip_arg);
    void (*present_last)();   bool (*hdr_supported)();
    void (*frame_end)();   void (*collect)();   int (*format_stats)(char* out, int size);
};
}
