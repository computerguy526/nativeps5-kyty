// SPDX-License-Identifier: GPL-2.0-only
// keel/render.h marshalling, no GPU. Differential: the new path (front args -> Keel::* -> psm args) against the inline marshalling
// that psm_seam.mm did before the table existed (reproduced below as Reference*). 20000 random cases per kind, seed printed.
#include "graphics/psm/psm_keel_convert.h"
#include "keel/front_convert.h"
#include "psm_test.h"

#include <cstdio>
#include <cstdlib>
#include <random>

namespace {
namespace P = Libs::Graphics::Psm;

// Synthetic stand-ins with the field names and types of the front end's structs (host_gpu/renderer/render.h).
enum class DrawOffsetSource : uint8_t { DrawState, IndirectArgs };
struct DrawIndexArgs {
	uint32_t         index_count = 0;
	const void*      index_addr  = nullptr;
	uint32_t         instance_count = 0, index_type_and_size = 0;
	int32_t          base_vertex = 0;
	uint32_t         first_instance = 0;
	DrawOffsetSource offset_source = DrawOffsetSource::DrawState;
	uint32_t         render_target_slice_offset = 0;
	uint64_t         gpu_instance_address = 0;
};
struct DrawAutoArgs {
	uint32_t         vertex_count = 0, instance_count = 0, first_vertex = 0, first_instance = 0;
	DrawOffsetSource offset_source = DrawOffsetSource::DrawState;
	uint32_t         render_target_slice_offset = 0;
	uint64_t         gpu_instance_address = 0;
};
struct DrawIndirectSource {
	bool     indexed = false;
	uint64_t args_addr = 0;
	uint32_t stride = 0, max_count = 0;
	uint64_t count_addr = 0, index_base_addr = 0;
	uint32_t index_buffer_size = 0, index_type_and_size = 0;
};

// ---- the code that was in psm_seam.mm (behaviour reference) ----
P::DrawArgs ReferenceIndex(const DrawIndexArgs& args) {
	P::DrawArgs draw {};
	draw.kind              = P::DrawArgs::Kind::Indexed;
	draw.index_count       = args.index_count;
	draw.instance_count    = args.instance_count;
	draw.index_addr        = reinterpret_cast<uint64_t>(args.index_addr);
	draw.base_vertex       = args.base_vertex;
	draw.first_instance    = args.first_instance;
	draw.offsets_from_args = args.offset_source == DrawOffsetSource::IndirectArgs;
	draw.render_target_slice_offset = args.render_target_slice_offset;
	draw.gpu_instance_address       = args.gpu_instance_address;
	draw.index_type                 = args.index_type_and_size & 3u;
	return draw;
}
P::DrawArgs ReferenceAuto(const DrawAutoArgs& args) {
	P::DrawArgs draw {};
	draw.kind              = P::DrawArgs::Kind::Auto;
	draw.index_count       = args.vertex_count;
	draw.instance_count    = args.instance_count;
	draw.first_vertex      = args.first_vertex;
	draw.first_instance    = args.first_instance;
	draw.offsets_from_args = args.offset_source == DrawOffsetSource::IndirectArgs;
	draw.render_target_slice_offset = args.render_target_slice_offset;
	draw.gpu_instance_address       = args.gpu_instance_address;
	return draw;
}
P::DrawArgs ReferenceIndirect(const DrawIndirectSource& source) {
	P::DrawArgs draw {};
	draw.kind = source.indexed ? P::DrawArgs::Kind::IndexedIndirect : P::DrawArgs::Kind::AutoIndirect;
	draw.args_addr         = source.args_addr;
	draw.stride            = source.stride;
	draw.max_count         = source.max_count;
	draw.count_addr        = source.count_addr;
	draw.index_base_addr   = source.index_base_addr;
	draw.index_buffer_size = source.index_buffer_size;
	draw.index_type        = source.index_type_and_size & 3u;
	return draw;
}
P::Compute::DispatchArgs ReferenceDispatch(uint64_t submit_id, uint32_t x, uint32_t y, uint32_t z, uint32_t mode, bool async,
                                           uint64_t indirect, bool is_indirect) {
	P::Compute::DispatchArgs args {};
	if (!is_indirect) {
		args.groups[0] = x;
		args.groups[1] = y;
		args.groups[2] = z;
	}
	args.mode      = mode;
	args.indirect  = is_indirect ? indirect : 0;
	args.async     = async;
	args.submit_id = submit_id;
	return args;
}

bool Same(const P::DrawArgs& a, const P::DrawArgs& b) {
	return a.kind == b.kind && a.index_count == b.index_count && a.instance_count == b.instance_count &&
	       a.index_addr == b.index_addr && a.base_vertex == b.base_vertex && a.first_vertex == b.first_vertex &&
	       a.first_instance == b.first_instance && a.offsets_from_args == b.offsets_from_args &&
	       a.render_target_slice_offset == b.render_target_slice_offset &&
	       a.gpu_instance_address == b.gpu_instance_address && a.index_type == b.index_type && a.args_addr == b.args_addr &&
	       a.stride == b.stride && a.max_count == b.max_count && a.count_addr == b.count_addr &&
	       a.index_base_addr == b.index_base_addr && a.index_buffer_size == b.index_buffer_size;
}
bool Same(const P::Compute::DispatchArgs& a, const P::Compute::DispatchArgs& b) {
	return a.groups[0] == b.groups[0] && a.groups[1] == b.groups[1] && a.groups[2] == b.groups[2] && a.mode == b.mode &&
	       a.indirect == b.indirect && a.async == b.async && a.submit_id == b.submit_id;
}

constexpr int kCases = 20000;
uint64_t Seed() {
	const char* env = std::getenv("KEEL_TEST_SEED");
	const uint64_t seed = env != nullptr ? std::strtoull(env, nullptr, 0) : 0x4b45454cull;
	static bool printed = false;
	if (!printed) {
		std::printf("seed 0x%llx (KEEL_TEST_SEED overrides)\n", static_cast<unsigned long long>(seed));
		printed = true;
	}
	return seed;
}

} // namespace

PSM_TEST(draw_index_differential) {
	std::mt19937_64 rng(Seed());
	for (int i = 0; i < kCases; i++) {
		DrawIndexArgs a;
		a.index_count = static_cast<uint32_t>(rng());
		a.index_addr  = reinterpret_cast<const void*>(rng());
		a.instance_count = static_cast<uint32_t>(rng());
		a.index_type_and_size = static_cast<uint32_t>(rng());
		a.base_vertex = static_cast<int32_t>(rng());
		a.first_instance = static_cast<uint32_t>(rng());
		a.offset_source = (rng() & 1) ? DrawOffsetSource::IndirectArgs : DrawOffsetSource::DrawState;
		a.render_target_slice_offset = static_cast<uint32_t>(rng());
		a.gpu_instance_address = rng();
		const auto now = Keel::Convert::ToPsm(Keel::Front::MakeDrawIndex(a, DrawOffsetSource::IndirectArgs));
		PSM_CHECK(Same(now, ReferenceIndex(a)));
	}
}

PSM_TEST(draw_auto_differential) {
	std::mt19937_64 rng(Seed() + 1);
	for (int i = 0; i < kCases; i++) {
		DrawAutoArgs a;
		a.vertex_count = static_cast<uint32_t>(rng());
		a.instance_count = static_cast<uint32_t>(rng());
		a.first_vertex = static_cast<uint32_t>(rng());
		a.first_instance = static_cast<uint32_t>(rng());
		a.offset_source = (rng() & 1) ? DrawOffsetSource::IndirectArgs : DrawOffsetSource::DrawState;
		a.render_target_slice_offset = static_cast<uint32_t>(rng());
		a.gpu_instance_address = rng();
		const auto now = Keel::Convert::ToPsm(Keel::Front::MakeDrawAuto(a, DrawOffsetSource::IndirectArgs));
		PSM_CHECK(Same(now, ReferenceAuto(a)));
	}
}

PSM_TEST(draw_indirect_differential) {
	std::mt19937_64 rng(Seed() + 2);
	for (int i = 0; i < kCases; i++) {
		DrawIndirectSource s;
		s.indexed = (rng() & 1) != 0;
		s.args_addr = rng();
		s.stride = static_cast<uint32_t>(rng());
		s.max_count = static_cast<uint32_t>(rng());
		s.count_addr = rng();
		s.index_base_addr = rng();
		s.index_buffer_size = static_cast<uint32_t>(rng());
		s.index_type_and_size = static_cast<uint32_t>(rng());
		const auto now = Keel::Convert::ToPsm(Keel::Front::MakeDrawIndirect(s));
		PSM_CHECK(Same(now, ReferenceIndirect(s)));
	}
}

PSM_TEST(dispatch_differential) {
	std::mt19937_64 rng(Seed() + 3);
	for (int i = 0; i < kCases; i++) {
		const uint64_t id = rng();
		const auto x = static_cast<uint32_t>(rng()), y = static_cast<uint32_t>(rng()), z = static_cast<uint32_t>(rng());
		const auto mode = static_cast<uint32_t>(rng());
		const bool async = (rng() & 1) != 0;
		const uint64_t addr = rng();
		PSM_CHECK(Same(Keel::Convert::ToPsm(Keel::Front::MakeDispatchDirect(x, y, z, mode, async), id),
		               ReferenceDispatch(id, x, y, z, mode, async, 0, false)));
		PSM_CHECK(Same(Keel::Convert::ToPsm(Keel::Front::MakeDispatchIndirect(addr, mode, async), id),
		               ReferenceDispatch(id, 0, 0, 0, mode, async, addr, true)));
	}
}

PSM_TEST(index_type_is_masked_to_two_bits) {
	DrawIndexArgs a;
	a.index_type_and_size = 0xfffffffeu; // type 2 (8 bit), size bits above
	PSM_CHECK(Keel::Front::MakeDrawIndex(a, DrawOffsetSource::IndirectArgs).index_type == 2u);
	DrawIndirectSource s;
	s.index_type_and_size = 0x105u;
	PSM_CHECK(Keel::Front::MakeDrawIndirect(s).index_type == 1u);
}

PSM_TEST(offset_source_only_indirect_args_sets_the_flag) {
	DrawAutoArgs a;
	a.offset_source = DrawOffsetSource::DrawState;
	PSM_CHECK(!Keel::Front::MakeDrawAuto(a, DrawOffsetSource::IndirectArgs).offsets_from_args);
	a.offset_source = DrawOffsetSource::IndirectArgs;
	PSM_CHECK(Keel::Front::MakeDrawAuto(a, DrawOffsetSource::IndirectArgs).offsets_from_args);
}

PSM_TEST(defaults_of_the_value_types) {
	const Keel::Dispatch d;
	PSM_CHECK(d.groups[0] == 1 && d.groups[1] == 1 && d.groups[2] == 1 && d.indirect_addr == 0 && !d.async);
	const Keel::DrawIndirect i;
	PSM_CHECK(i.max_count == 1 && !i.indexed);
	const Keel::EopAction e;
	PSM_CHECK(e.interrupt_id < 0 && e.value_bytes == 0 && !e.flip);
}

PSM_TEST_MAIN()
