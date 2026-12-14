// SPDX-License-Identifier: GPL-2.0-only
#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_KEEL_CONVERT_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_KEEL_CONVERT_H_

// keel/render.h value types -> psm's argument structs. Plain C++ (no Objective-C, no Kyty): psm_keel.mm uses it, and
// tests/psm/keel/keel_convert_test.cpp checks it field by field against the inline marshalling the front end did before the
// table existed (psm_seam.mm, KEEL_GPU undefined).

#include "graphics/psm/psm_compute.h"
#include "graphics/psm/psm_draw.h"
#include "keel/render.h"

namespace Keel::Convert {

namespace P = Libs::Graphics::Psm;

[[nodiscard]] inline P::DrawArgs ToPsm(const Keel::DrawAuto& a) {
	P::DrawArgs d {};
	d.kind                       = P::DrawArgs::Kind::Auto;
	d.index_count                = a.vertex_count;
	d.instance_count             = a.instance_count;
	d.first_vertex               = a.first_vertex;
	d.first_instance             = a.first_instance;
	d.offsets_from_args          = a.offsets_from_args;
	d.render_target_slice_offset = a.rt_slice_offset;
	d.gpu_instance_address       = a.gpu_instance_address;
	return d;
}
[[nodiscard]] inline P::DrawArgs ToPsm(const Keel::DrawIndex& a) {
	P::DrawArgs d {};
	d.kind                       = P::DrawArgs::Kind::Indexed;
	d.index_count                = a.index_count;
	d.instance_count             = a.instance_count;
	d.index_addr                 = a.index_addr;
	d.base_vertex                = a.base_vertex;
	d.first_instance             = a.first_instance;
	d.offsets_from_args          = a.offsets_from_args;
	d.render_target_slice_offset = a.rt_slice_offset;
	d.gpu_instance_address       = a.gpu_instance_address;
	d.index_type                 = a.index_type;
	return d;
}
[[nodiscard]] inline P::DrawArgs ToPsm(const Keel::DrawIndirect& a) {
	P::DrawArgs d {};
	d.kind              = a.indexed ? P::DrawArgs::Kind::IndexedIndirect : P::DrawArgs::Kind::AutoIndirect;
	d.args_addr         = a.args_addr;
	d.stride            = a.stride;
	d.max_count         = a.max_count;
	d.count_addr        = a.count_addr;
	d.index_base_addr   = a.index_base_addr;
	d.index_buffer_size = a.index_buffer_size;
	d.index_type        = a.index_type;
	return d;
}
[[nodiscard]] inline P::Compute::DispatchArgs ToPsm(const Keel::Dispatch& a, uint64_t submit_id) {
	P::Compute::DispatchArgs d {};
	d.groups[0] = a.groups[0];
	d.groups[1] = a.groups[1];
	d.groups[2] = a.groups[2];
	d.mode      = a.mode;
	d.indirect  = a.indirect_addr;
	d.async     = a.async;
	d.submit_id = submit_id;
	return d;
}

} // namespace Keel::Convert

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_KEEL_CONVERT_H_
