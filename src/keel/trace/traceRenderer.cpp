// SPDX-License-Identifier: GPL-2.0-only
#include "keel/trace/traceRenderer.h"

#if __has_include("keel/render.h")

namespace Keel::Trace {

namespace {
const Keel::Renderer* g_in = nullptr;
Digest*               g_d  = nullptr;
TraceOptions          g_opt;
Keel::Renderer        g_out;

enum Tag : uint32_t {
	kDrawAuto = 1, kDrawIndex, kDrawIndirect, kDispatch, kFill, kCopy, kWriteData, kReadGds,
	kEop, kBeginStream, kEndStream, kFlush, kWait, kWaitIdle, kFlip, kPresentLast, kOnMap, kOnUnmap,
	kNoteCpuWrite, kNoteProtection, kOnCpuRead, kDefer, kStart,
};

uint64_t U(bool b) {
	return b ? 1 : 0;
}

void Regs(const Keel::Regs& r, uint64_t* h, uint64_t* n) {
	*h = 0;
	*n = 0;
	if (g_opt.regs && g_opt.regs_hash != nullptr) {
		g_opt.regs_hash(r, h, n);
	}
}

void DrawAutoF(uint64_t id, const Keel::Regs& r, const Keel::DrawAuto& d) {
	uint64_t h, n;
	Regs(r, &h, &n);
	g_d->Ordered(kDrawAuto, {d.vertex_count, d.instance_count, d.first_vertex, d.first_instance,
	                         d.offset_source, d.rt_slice_offset, d.gpu_instance_address, h, n});
	g_in->draw_auto(id, r, d);
}
void DrawIndexF(uint64_t id, const Keel::Regs& r, const Keel::DrawIndex& d) {
	uint64_t h, n;
	Regs(r, &h, &n);
	g_d->Ordered(kDrawIndex,
	             {d.index_count, d.index_addr, d.instance_count, d.index_type_and_size,
	              static_cast<uint64_t>(static_cast<int64_t>(d.base_vertex)), d.first_instance,
	              d.offset_source, d.rt_slice_offset, d.gpu_instance_address, h, n});
	g_in->draw_index(id, r, d);
}
void DrawIndirectF(uint64_t id, const Keel::Regs& r, const Keel::DrawIndirect& d) {
	uint64_t h, n;
	Regs(r, &h, &n);
	g_d->Ordered(kDrawIndirect, {d.args_addr, d.stride, d.max_count, d.count_addr, U(d.indexed),
	                             d.index_base_addr, d.index_buffer_size, d.index_type_and_size, h, n});
	g_in->draw_indirect(id, r, d);
}
void DispatchF(uint64_t id, Keel::Regs& r, const Keel::Dispatch& d) {
	uint64_t h, n;
	Regs(r, &h, &n);
	g_d->Ordered(kDispatch, {d.indirect_addr, d.x, d.y, d.z, d.initiator, U(d.ordered), h, n});
	g_in->dispatch(id, r, d);
}
void FillF(uint64_t dst, uint64_t bytes, uint32_t v, bool gds) {
	g_d->Ordered(kFill, {dst, bytes, v, U(gds)});
	g_in->fill(dst, bytes, v, gds);
}
void CopyF(uint64_t dst, uint64_t src, uint64_t bytes, bool dg, bool sg) {
	g_d->Ordered(kCopy, {dst, src, bytes, U(dg), U(sg)});
	g_in->copy(dst, src, bytes, dg, sg);
}
bool WriteDataF(uint64_t dst, const void* data, uint64_t bytes) {
	g_d->OrderedBytes(kWriteData, data, static_cast<size_t>(bytes));
	g_d->Ordered(kWriteData, {dst});
	return g_in->write_data(dst, data, bytes);
}
void ReadGdsF(uint32_t* dst, uint32_t off, uint32_t n) {
	g_d->Ordered(kReadGds, {off, n});
	g_in->read_gds(dst, off, n);
}
void EopF(uint64_t id, const Keel::EopAction& e) {
	g_d->Ordered(kEop, {e.dst, e.value, e.value_bytes, U(e.gds), U(e.write_back), e.gds_dw_offset,
	                    static_cast<uint64_t>(static_cast<int64_t>(e.interrupt_id)), e.interrupt_arg,
	                    U(e.flip), static_cast<uint64_t>(static_cast<int64_t>(e.vo_handle)),
	                    static_cast<uint64_t>(static_cast<int64_t>(e.vo_buffer)),
	                    static_cast<uint64_t>(static_cast<int64_t>(e.vo_mode)),
	                    static_cast<uint64_t>(e.flip_arg), e.flip_clock});
	g_in->end_of_pipe(id, e);
}
void BeginStreamF(const Keel::Regs& r) {
	if (g_opt.stream_control) {
		g_d->Ordered(kBeginStream, {});
	}
	g_in->begin_stream(r);
}
void EndStreamF() {
	if (g_opt.stream_control) {
		g_d->Ordered(kEndStream, {});
	}
	g_in->end_stream();
}
uint64_t FlushF(uint8_t cause, bool force) {
	if (g_opt.stream_control) {
		g_d->Ordered(kFlush, {cause, U(force)});
	}
	return g_in->flush(cause, force);
}
void WaitF(uint64_t tick, Keel::WaitReason w) {
	if (g_opt.stream_control) {
		g_d->Ordered(kWait, {static_cast<uint64_t>(w)});
	}
	g_in->wait(tick, w);
}
void WaitIdleF(Keel::WaitReason w) {
	if (g_opt.stream_control) {
		g_d->Ordered(kWaitIdle, {static_cast<uint64_t>(w)});
	}
	g_in->wait_idle(w);
}
void DeferF(void (*fn)(void*), void* arg, uint8_t kind) {
	g_d->Ordered(kDefer, {kind}); // the callable's address is not stable between runs
	g_in->defer(fn, arg, kind);
}
void OnMapF(uint64_t a, uint64_t n) {
	g_d->Unordered(kOnMap, {a, n});
	g_in->on_map(a, n);
}
void OnUnmapF(uint64_t a, uint64_t n) {
	g_d->Unordered(kOnUnmap, {a, n});
	g_in->on_unmap(a, n);
}
bool NoteCpuWriteF(uint64_t a, uint64_t n) {
	g_d->Unordered(kNoteCpuWrite, {a, n});
	return g_in->note_cpu_write(a, n);
}
void NoteProtectionF(uint64_t a, uint64_t n, bool r, bool w) {
	g_d->Unordered(kNoteProtection, {a, n, U(r), U(w)});
	g_in->note_protection(a, n, r, w);
}
bool OnCpuReadF(uint64_t a, uint64_t n) {
	g_d->Unordered(kOnCpuRead, {a, n});
	return g_in->on_cpu_read(a, n);
}
void FlipF(int h, uint64_t addr, uint32_t w, uint32_t ht, uint32_t pitch, uint32_t fmt, int64_t arg) {
	g_d->Ordered(kFlip, {static_cast<uint64_t>(static_cast<int64_t>(h)), addr, w, ht, pitch, fmt,
	                     static_cast<uint64_t>(arg)});
	g_in->flip(h, addr, w, ht, pitch, fmt, arg);
}
void PresentLastF() {
	g_d->Ordered(kPresentLast, {});
	g_in->present_last();
}
void FrameEndF() {
	g_in->frame_end();
	g_d->EndFrame();
}
} // namespace

const Keel::Renderer* WrapRenderer(const Keel::Renderer* inner, Digest* d, const TraceOptions& opt) {
	g_in  = inner;
	g_d   = d;
	g_opt = opt;
	g_out = *inner; // everything not listed (start, shutdown, handle_fault, backlog, ...) passes
	auto wrap = [](auto* field, auto fn) {
		if (*field != nullptr) {
			*field = fn;
		}
	};
	wrap(&g_out.draw_auto, DrawAutoF);
	wrap(&g_out.draw_index, DrawIndexF);
	wrap(&g_out.draw_indirect, DrawIndirectF);
	wrap(&g_out.dispatch, DispatchF);
	wrap(&g_out.fill, FillF);
	wrap(&g_out.copy, CopyF);
	wrap(&g_out.write_data, WriteDataF);
	wrap(&g_out.read_gds, ReadGdsF);
	wrap(&g_out.end_of_pipe, EopF);
	wrap(&g_out.begin_stream, BeginStreamF);
	wrap(&g_out.end_stream, EndStreamF);
	wrap(&g_out.flush, FlushF);
	wrap(&g_out.wait, WaitF);
	wrap(&g_out.wait_idle, WaitIdleF);
	wrap(&g_out.defer, DeferF);
	wrap(&g_out.on_map, OnMapF);
	wrap(&g_out.on_unmap, OnUnmapF);
	wrap(&g_out.note_cpu_write, NoteCpuWriteF);
	wrap(&g_out.note_protection, NoteProtectionF);
	wrap(&g_out.on_cpu_read, OnCpuReadF);
	wrap(&g_out.flip, FlipF);
	wrap(&g_out.present_last, PresentLastF);
	wrap(&g_out.frame_end, FrameEndF);
	return &g_out;
}

void UnwrapRenderer() {
	g_in = nullptr;
	g_d  = nullptr;
}

} // namespace Keel::Trace
#endif
