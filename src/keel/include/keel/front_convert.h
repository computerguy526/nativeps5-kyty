// SPDX-License-Identifier: GPL-2.0-only
#ifndef KEEL_FRONT_CONVERT_H_
#define KEEL_FRONT_CONVERT_H_

// Front-end argument marshalling for keel/render.h, written against any args type with the same field names (the front end's
// DrawIndexArgs / DrawAutoArgs / DrawIndirectSource), so tests drive it with plain structs. Behaviour reference:
// RenderExecutor::DrawIndex/DrawAuto/DrawIndirectNative/Dispatch* in psm_seam.mm (the code these replace).

#include <cstdint>

#include "keel/render.h"

namespace Keel::Front {

// `IndirectArgsTag` is the value of the front end's DrawOffsetSource::IndirectArgs.
template <class Args, class SourceEnum>
[[nodiscard]] Keel::DrawIndex MakeDrawIndex(const Args& a, SourceEnum indirect_args_tag) {
	Keel::DrawIndex d;
	d.index_count          = a.index_count;
	d.index_addr           = reinterpret_cast<uint64_t>(a.index_addr);
	d.instance_count       = a.instance_count;
	d.index_type           = a.index_type_and_size & 3u;
	d.base_vertex          = a.base_vertex;
	d.first_instance       = a.first_instance;
	d.offsets_from_args    = a.offset_source == indirect_args_tag;
	d.rt_slice_offset      = a.render_target_slice_offset;
	d.gpu_instance_address = a.gpu_instance_address;
	return d;
}

template <class Args, class SourceEnum>
[[nodiscard]] Keel::DrawAuto MakeDrawAuto(const Args& a, SourceEnum indirect_args_tag) {
	Keel::DrawAuto d;
	d.vertex_count         = a.vertex_count;
	d.instance_count       = a.instance_count;
	d.first_vertex         = a.first_vertex;
	d.first_instance       = a.first_instance;
	d.offsets_from_args    = a.offset_source == indirect_args_tag;
	d.rt_slice_offset      = a.render_target_slice_offset;
	d.gpu_instance_address = a.gpu_instance_address;
	return d;
}

template <class Source>
[[nodiscard]] Keel::DrawIndirect MakeDrawIndirect(const Source& s) {
	Keel::DrawIndirect d;
	d.args_addr         = s.args_addr;
	d.stride            = s.stride;
	d.max_count         = s.max_count;
	d.count_addr        = s.count_addr;
	d.indexed           = s.indexed;
	d.index_base_addr   = s.index_base_addr;
	d.index_buffer_size = s.index_buffer_size;
	d.index_type        = s.index_type_and_size & 3u;
	return d;
}

[[nodiscard]] inline Keel::Dispatch MakeDispatchDirect(uint32_t x, uint32_t y, uint32_t z, uint32_t mode, bool async) {
	Keel::Dispatch d;
	d.groups[0] = x;
	d.groups[1] = y;
	d.groups[2] = z;
	d.mode      = mode;
	d.async     = async;
	return d;
}
[[nodiscard]] inline Keel::Dispatch MakeDispatchIndirect(uint64_t args_addr, uint32_t mode, bool async) {
	Keel::Dispatch d;
	d.mode          = mode;
	d.indirect_addr = args_addr;
	d.async         = async;
	return d;
}

} // namespace Keel::Front

#endif // KEEL_FRONT_CONVERT_H_
