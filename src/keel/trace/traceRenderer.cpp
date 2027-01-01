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
	kEop, kWaitIdle, kPresent, kOnMap, kOnUnmap, kNoteCpuWrite, kOnCpuRead, kBarrier, kLabelFill, kQueryClear, kFlush, kEndRendering,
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
	                         U(d.offsets_from_args), d.rt_slice_offset, d.gpu_instance_address, h, n});
	g_in->draw_auto(id, r, d);
}
void DrawIndexF(uint64_t id, const Keel::Regs& r, const Keel::DrawIndex& d) {
	uint64_t h, n;
	Regs(r, &h, &n);
	g_d->Ordered(kDrawIndex,
	             {d.index_count, d.index_addr, d.instance_count, d.index_type,
	              static_cast<uint64_t>(static_cast<int64_t>(d.base_vertex)), d.first_instance,
	              U(d.offsets_from_args), d.rt_slice_offset, d.gpu_instance_address, h, n});
	g_in->draw_index(id, r, d);
}
bool DrawIndirectF(uint64_t id, const Keel::Regs& r, const Keel::DrawIndirect& d) {
	uint64_t h, n;
	Regs(r, &h, &n);
	g_d->Ordered(kDrawIndirect, {d.args_addr, d.stride, d.max_count, d.count_addr, U(d.indexed),
	                             d.index_base_addr, d.index_buffer_size, d.index_type, h, n});
	return g_in->draw_indirect(id, r, d);
}
void DispatchF(uint64_t id, const Keel::Regs& r, const Keel::Dispatch& d) {
	uint64_t h, n;
	Regs(r, &h, &n);
	g_d->Ordered(kDispatch, {d.indirect_addr, d.groups[0], d.groups[1], d.groups[2], d.mode, U(d.async), h, n});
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
	                    static_cast<uint64_t>(e.flip_arg), e.flip_request});
	g_in->end_of_pipe(id, e);
}
void WaitIdleF(Keel::WaitReason w) {
	if (g_opt.stream_control) {
		g_d->Ordered(kWaitIdle, {static_cast<uint64_t>(w)});
	}
	g_in->wait_idle(w);
}
void BarrierF(Keel::BarrierKind k) {
	g_d->Ordered(kBarrier, {static_cast<uint64_t>(k)});
	g_in->barrier(k);
}
bool LabelFillF(uint64_t dst, uint64_t bytes, uint32_t value) {
	const bool r = g_in->label_fill(dst, bytes, value);
	g_d->Ordered(kLabelFill, {dst, bytes, value, U(r)});
	return r;
}
bool TakeQueryClearF(uint64_t dst, uint64_t bytes) {
	const bool r = g_in->take_query_clear(dst, bytes);
	g_d->Ordered(kQueryClear, {dst, bytes, U(r)});
	return r;
}
// Timing dependent in practice: only with stream_control.
uint64_t FlushF(Keel::FlushCause c, bool force) {
	if (g_opt.stream_control) {
		g_d->Ordered(kFlush, {static_cast<uint64_t>(c), U(force)});
	}
	return g_in->flush(c, force);
}
void EndRenderingF() {
	if (g_opt.stream_control) {
		g_d->Ordered(kEndRendering, {});
	}
	g_in->end_rendering();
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
bool OnCpuReadF(uint64_t a, uint64_t n) {
	g_d->Unordered(kOnCpuRead, {a, n});
	return g_in->on_cpu_read(a, n);
}
// The present at the flip packet closes the frame: the hash covers everything since the last one.
void PresentF(const Keel::PresentInfo& p) {
	g_d->Ordered(kPresent, {p.address, p.width, p.height, p.pitch, p.format, U(p.swap_rb), U(p.hdr)});
	g_in->present(p);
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
	wrap(&g_out.wait_idle, WaitIdleF);
	wrap(&g_out.on_map, OnMapF);
	wrap(&g_out.on_unmap, OnUnmapF);
	wrap(&g_out.note_cpu_write, NoteCpuWriteF);
	wrap(&g_out.on_cpu_read, OnCpuReadF);
	wrap(&g_out.present, PresentF);
	wrap(&g_out.barrier, BarrierF);
	wrap(&g_out.label_fill, LabelFillF);
	wrap(&g_out.take_query_clear, TakeQueryClearF);
	wrap(&g_out.flush, FlushF);
	wrap(&g_out.end_rendering, EndRenderingF);
	return &g_out;
}

void UnwrapRenderer() {
	g_in = nullptr;
	g_d  = nullptr;
}

} // namespace Keel::Trace
#endif
