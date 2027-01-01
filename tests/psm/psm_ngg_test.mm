// psm-src: src/graphics/psm/psm_ngg.mm
// psm-flags: -DXXH_INLINE_ALL -Wno-invalid-offsetof
// Indirect mesh draws: the record conversion kernel against its CPU twin, and the twin against the
// CPU-read path (MeshGroups / MeshPush).

#include <array>
#include "graphics/psm/psm.h"
#include "graphics/psm/psm_compute.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_ngg.h"
#include "graphics/psm/psm_sync.h"
#include "psm_test.h"

#import <Metal/Metal.h>

#include <algorithm>
#include <string>
#include <vector>

namespace Libs::Graphics::Psm {
void Unsupported(const char*) {}
static id<MTLComputeCommandEncoder> g_encoder;
id<MTLComputeCommandEncoder>        ComputeEncoder() {
	return g_encoder;
}
namespace Sync {
void BeforeDispatch(id<MTLComputeCommandEncoder>, bool) {}
} // namespace Sync
namespace Compute {
static std::vector<std::string> g_expected, g_built;
void ExpectBuiltin(const char* key) {
	g_expected.emplace_back(key);
}
id<MTLComputePipelineState> BuiltinPipeline(const char* key, NSString* source, NSString* function) {
	g_built.emplace_back(key);
	id<MTLDevice>  device  = PsmTest::Device();
	NSError*       error   = nil;
	id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
	return [device newComputePipelineStateWithFunction:[library newFunctionWithName:function]
	                                             error:&error];
}
} // namespace Compute
} // namespace Libs::Graphics::Psm

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;

static const uint32_t kRecords[][5] = {
    {6, 1, 0, 0, 0},          {300, 4, 12, 7, 3},      {2, 1, 0, 0, 0},   {0, 1, 0, 0, 0},
    {97, 0, 0, 0, 0},         {1000, 2, 5, 0, 9},      {3, 65535, 0, 0, 0}, {3, 65536, 0, 0, 0},
    {0xffffffffu, 1, 0, 0, 0}, {9000, 60000, 0, 0, 0},
};

static MeshIndirectInputs Inputs(bool indexed) {
	MeshIndirectInputs in;
	in.indexed              = indexed ? 1 : 0;
	in.index_size           = indexed ? 2 : 0;
	in.index_base_lo        = 0xfffffff0u; // the sum carries into the high word
	in.index_base_hi        = 5;
	in.index_buffer_size    = indexed ? 900 : 0;
	in.primitives_per_group = 32;
	return in;
}

PSM_TEST(restart_marker) {
	using P = Prospero::PrimitiveType;
	PSM_CHECK(RestartMarker(1, 0xffffffffu, P::kTriStrip, 2) == 0xffffu); // the marker in 16 bits
	PSM_CHECK(RestartMarker(1, 0xffffffffu, P::kTriFan, 4) == 0xffffffffu);
	PSM_CHECK(RestartMarker(1, 0xffffffffu, P::kLineStrip, 1) == 0xffu);
	PSM_CHECK(RestartMarker(1, 0x1234u, P::kTriStrip, 2) == 0x1234u); // the game's own
	// None: switched off, not a strip, not indexed, all 32 bits compared, a control word not known.
	PSM_CHECK(!RestartMarker(0, 0xffffffffu, P::kTriStrip, 2));
	PSM_CHECK(!RestartMarker(1, 0xffffffffu, P::kTriList, 2));
	PSM_CHECK(!RestartMarker(1, 0xffffffffu, P::kTriStrip, 0));
	PSM_CHECK(!RestartMarker(3, 0xffffffffu, P::kTriStrip, 2));
	PSM_CHECK(RestartMarker(3, 0xffffu, P::kTriStrip, 2) == 0xffffu);
	PSM_CHECK(!RestartMarker(4, 0xffffffffu, P::kTriStrip, 2));
}

PSM_TEST(restart_runs) {
	ShaderMeshInputInfo mesh;
	mesh.input_primitive = static_cast<uint32_t>(Prospero::PrimitiveType::kTriStrip);
	const auto runs = [&](std::vector<uint32_t> indices) {
		std::vector<MeshSegment>                   out {{9, 9}}; // what was in it goes
		std::vector<std::pair<uint32_t, uint32_t>> pairs;
		SplitAtMarkers(indices, 0xffffu, mesh, out);
		for (const auto& s: out) pairs.emplace_back(s.first, s.count);
		return pairs;
	};
	using R          = std::vector<std::pair<uint32_t, uint32_t>>;
	constexpr auto M = 0xffffu;
	PSM_CHECK(runs({0, 1, 2, 3}) == (R {{0, 4}}));
	PSM_CHECK(runs({0, 1, 2, 3, M, 4, 5, 6}) == (R {{0, 4}, {5, 3}}));
	PSM_CHECK(runs({M, M, 0, 1, 2, M}) == (R {{2, 3}}));
	PSM_CHECK(runs({0, 1, M, 2, 3, 4}) == (R {{3, 3}})); // two indices are no triangle
	PSM_CHECK(runs({M, M}).empty() && runs({}).empty() && runs({0, 1}).empty());
}

// Smaller groups of one shader: every primitive in exactly one, room for all a group's vertices.
PSM_TEST(a_large_mesh_is_drawn_in_smaller_groups) {
	for (const auto type: {Prospero::PrimitiveType::kTriList, Prospero::PrimitiveType::kTriStrip,
	                       Prospero::PrimitiveType::kPointList}) {
		for (const uint32_t out: {3u, 4u, 12u}) { // vertices a primitive puts out
			ShaderMeshInputInfo mesh;
			mesh.input_primitive      = static_cast<uint32_t>(type);
			mesh.primitives_per_group = 64;
			mesh.vertices_per_group   = mesh.InputVertexCount(64);
			mesh.max_vertices         = 64u * out;
			mesh.max_primitives       = 64u * (out - 2u);
			uint32_t last             = mesh.max_vertices;
			while (ShrinkMesh(mesh, mesh.primitives_per_group / 2)) {
				PSM_CHECK(mesh.max_vertices < last || last <= mesh.vertices_per_group * 2);
				last = mesh.max_vertices;
				PSM_CHECK(mesh.max_vertices >= mesh.primitives_per_group * out);
				PSM_CHECK(mesh.max_primitives >= mesh.primitives_per_group * (out - 2u));
				PSM_CHECK(mesh.max_vertices >= mesh.InputVertexCount(mesh.primitives_per_group));
				PSM_EQ(mesh.vertices_per_group, mesh.InputVertexCount(mesh.primitives_per_group));
				for (const uint32_t count: {3u, 65u, 300u, 999u}) {
					const auto primitives = mesh.InputPrimitiveCount(count);
					const auto groups     = MeshGroups(mesh, count);
					PSM_CHECK(groups * mesh.primitives_per_group >= primitives &&
					          (groups - 1u) * mesh.primitives_per_group < primitives);
				}
			}
			PSM_EQ(mesh.primitives_per_group, 1u);
		}
	}
	ShaderMeshInputInfo meshlet;
	meshlet.primitives_per_group = 64;
	meshlet.max_vertices         = 128;
	meshlet.fast_launch          = true;
	PSM_CHECK(!ShrinkMesh(meshlet, 32));
	PSM_EQ(FitMesh(meshlet, 50000), 0u);
}

// As many primitives a group as fit: one that is an eighth too large does not lose half of them.
PSM_TEST(a_large_mesh_loses_no_more_than_it_has_to) {
	ShaderMeshInputInfo mesh;
	mesh.input_primitive      = static_cast<uint32_t>(Prospero::PrimitiveType::kTriList);
	mesh.primitives_per_group = 18;
	mesh.vertices_per_group   = 54;
	mesh.max_vertices         = 256;
	mesh.max_primitives       = 200;
	PSM_EQ(MeshOutputBytes(mesh, 8), 36864u);
	PSM_EQ(FitMesh(mesh, 0), 9u);
	const auto fit = FitMesh(mesh, 36864);
	PSM_EQ(fit, 15u);
	auto small = mesh;
	PSM_CHECK(ShrinkMesh(small, fit));
	PSM_CHECK(MeshOutputBytes(small, 8) <= MaxMeshOutput);
	PSM_CHECK(small.max_vertices == 214 && small.max_primitives == 167 && small.vertices_per_group == 45);
	// Other draws of the same frame were prepared before it was known: they ask for the same.
	PSM_CHECK(!ShrinkMesh(small, fit) && !ShrinkMesh(small, 18) && !ShrinkMesh(small, 0));
	PSM_EQ(small.primitives_per_group, 15u);
	auto one = mesh;
	one.primitives_per_group = 1;
	PSM_EQ(FitMesh(one, 36864), 0u);
	PSM_EQ(FitMesh(mesh, 100u * 32768u), 1u); // as small as it gets
}

// Metal counts a threadgroup's vertices in fours: 170 of 192 bytes are 33,024, not 32,640.
PSM_TEST(a_mesh_s_vertices_count_in_fours) {
	ShaderMeshInputInfo mesh;
	mesh.input_primitive      = static_cast<uint32_t>(Prospero::PrimitiveType::kTriList);
	mesh.primitives_per_group = 18;
	mesh.vertices_per_group   = 54;
	mesh.max_vertices         = 170;
	mesh.max_primitives       = 136;
	PSM_EQ(MeshOutputBytes(mesh, 11), 33024u);
	mesh.max_vertices = 192;
	const auto bytes  = MeshOutputBytes(mesh, 11);
	PSM_EQ(bytes, 36864u);
	PSM_CHECK(ShrinkMesh(mesh, FitMesh(mesh, bytes)));
	PSM_CHECK(MeshOutputBytes(mesh, 11) <= MaxMeshOutput);
}

PSM_TEST(garbage_records_draw_nothing) {
	const auto instances = [](std::initializer_list<uint32_t> record, bool indexed) {
		ClampInputs in;
		in.indexed = indexed ? 1 : 0;
		uint32_t out[5] {};
		ClampRecord(in, record.begin(), out);
		for (size_t i: {0u, 2u, 3u}) PSM_EQ(out[i], record.begin()[i]);
		PSM_EQ(out[4], indexed ? record.begin()[4] : 0u);
		return out[1];
	};
	for (const bool indexed: {false, true}) {
		PSM_EQ(instances({12798, 14, 123336, 0xfffffff0u, 5}, indexed), 14u);
		PSM_EQ(instances({1u << 24u, 4, 0, 0, 0}, indexed), 4u);
		PSM_EQ(instances({1024, 1u << 16u, 0, 0, 0}, indexed), 1u << 16u);
		PSM_EQ(instances({0, 0, 0, 0, 0}, indexed), 0u);
		PSM_EQ(instances({(1u << 24u) + 1u, 1, 0, 0, 0}, indexed), 0u);
		PSM_EQ(instances({3, (1u << 16u) + 1u, 0, 0, 0}, indexed), 0u);
		PSM_EQ(instances({1u << 24u, 5, 0, 0, 0}, indexed), 0u); // too much in all
		PSM_EQ(instances({0x3f800000u, 0x3f800000u, 0, 0, 0}, indexed), 0u);
		PSM_EQ(instances({0xffffffffu, 0xffffffffu, 0, 0, 0}, indexed), 0u);
	}
}

// A record of an indexed indirect draw whose kernel has not written it yet (the command processor ahead of the GPU:
// NPS5_PSM_LABELS=auto), or of memory the game took back: Metal would read indices past the end of the index buffer.
PSM_TEST(records_outside_their_index_buffer_draw_nothing) {
	ClampInputs in;
	in.indexed = 1;
	const auto instances = [&](std::initializer_list<uint32_t> record, uint32_t elements) {
		uint32_t out[5] {};
		ClampRecord(in, record.begin(), out, elements);
		for (size_t i: {0u, 2u, 3u, 4u}) PSM_EQ(out[i], record.begin()[i]);
		return out[1];
	};
	// Inside: up to the last index.
	PSM_EQ(instances({300, 2, 0, 0, 0}, 300), 2u);
	PSM_EQ(instances({3, 1, 297, 0xfffffffcu, 7}, 300), 1u);
	PSM_CHECK(ClampCheck(in, std::array<uint32_t, 5> {3, 1, 297, 0, 0}.data(), 300) == ClampVerdict::Fits);
	// One index past the end, a first index behind the end, a first index that wraps.
	PSM_EQ(instances({3, 1, 298, 0, 0}, 300), 0u);
	PSM_EQ(instances({301, 1, 0, 0, 0}, 300), 0u);
	PSM_EQ(instances({6, 1, 0xfffffffeu, 0, 0}, 300), 0u);
	PSM_EQ(instances({6, 1, 5000000, 0, 0}, 300), 0u);
	PSM_CHECK(ClampCheck(in, std::array<uint32_t, 5> {6, 1, 5000000, 0, 0}.data(), 300) == ClampVerdict::Outside);
	// The race itself, as the two orders of one frame: the record as the game's kernel leaves it, and what was in its
	// memory before (the last user's bytes: floats) when the draw's kernel runs first.
	const std::array<uint32_t, 5> written {36, 1, 120, 0, 0}, before {0x3f000000u, 1, 0x42c80000u, 0x3f800000u, 0};
	PSM_CHECK(ClampCheck(in, written.data(), 4096) == ClampVerdict::Fits);
	PSM_CHECK(ClampCheck(in, before.data(), 4096) != ClampVerdict::Fits);
	const std::array<uint32_t, 5> stale {36, 1, 4090, 0, 0}; // a record of the frame before, of a larger mesh
	PSM_CHECK(ClampCheck(in, stale.data(), 4096) == ClampVerdict::Outside);
	// A record that draws nothing is not an error, wherever its first index points.
	PSM_EQ(instances({0, 4, 999999, 0, 0}, 300), 4u);
	PSM_CHECK(ClampCheck(in, std::array<uint32_t, 5> {12, 0, 999999, 0, 0}.data(), 300) == ClampVerdict::Fits);
	// Size not known, or a draw without indices: as before.
	PSM_EQ(instances({6, 1, 5000000, 0, 0}, ClampUnknownElements), 1u);
	in.indexed = 0;
	uint32_t out[5] {};
	const uint32_t plain[5] = {6, 1, 5000000, 0, 0};
	ClampRecord(in, plain, out, 300);
	PSM_EQ(out[1], 1u);
	// NPS5_PSM_CLAMP_DRAWS=2: counted, not changed.
	in.indexed = 1;
	in.watch   = 1;
	PSM_EQ(instances({6, 1, 5000000, 0, 0}, 300), 1u);
	PSM_CHECK(ClampCheck(in, plain, 300) == ClampVerdict::Outside);
	// Too large comes first (one counter each).
	in.watch = 0;
	PSM_CHECK(ClampCheck(in, std::array<uint32_t, 5> {(1u << 24u) + 1u, 1, 0, 0, 0}.data(), 300) == ClampVerdict::Large);
}

PSM_TEST(bounded_records_of_a_pass) {
	ClampedRun run;
	PSM_EQ(run.Find(0, false, 0), -1);
	PSM_EQ(run.StrideAt(0x1000, 20), 20u); // nothing known yet: records side by side
	run.first = 0x1000, run.pass = 7, run.stride = 32, run.count = 15, run.indexed = true, run.last = 0x1000;
	PSM_EQ(run.Find(0x1000, true, 7), 0);
	PSM_EQ(run.Find(0x1000 + 14 * 32, true, 7), 14);
	PSM_EQ(run.Find(0x1000 + 15 * 32, true, 7), -1);
	PSM_EQ(run.Find(0x1000 + 20, true, 7), -1);
	PSM_EQ(run.Find(0x0fe0, true, 7), -1);
	PSM_EQ(run.Find(0x1020, false, 7), -1);
	PSM_EQ(run.Find(0x1020, true, 8), -1); // another pass: they may have been written since
	PSM_EQ(run.Find(0x1020, true, 0), -1);
	PSM_EQ(run.StrideAt(0x1000 + 20, 20), 20u); // the way from the one before
	PSM_EQ(run.StrideAt(0x1000 + 48, 20), 48u);
	PSM_EQ(run.StrideAt(0x1000 + 8, 20), 32u);
	PSM_EQ(run.StrideAt(0x9000, 20), 32u);
}

PSM_TEST(mesh_record_twin_matches_the_cpu_path) {
	ShaderMeshInputInfo mesh;
	mesh.input_primitive      = static_cast<uint32_t>(Prospero::PrimitiveType::kTriList);
	mesh.primitives_per_group = 32;
	const uint32_t record[5]  = {300, 4, 12, 7, 3};
	uint32_t       out[10] {};
	ConvertMeshRecord(Inputs(true), record, out);
	PSM_CHECK(out[0] == MeshGroups(mesh, 300) && out[1] == 4 && out[2] == 1);
	MeshDraw draw;
	draw.count         = 300;
	draw.first_vertex  = 7;
	draw.first_instance = 3;
	draw.index_size    = 2;
	draw.index_address = 0x5fffffff0ull + 24;
	uint32_t push[7] {};
	MeshPush(draw, push, false);
	PSM_CHECK(std::memcmp(push, out + 4, 24) == 0);
	// Not indexed: {count, instances, first vertex, first instance}.
	ConvertMeshRecord(Inputs(false), record, out);
	PSM_CHECK(out[5] == 12 && out[6] == 7 && out[7] == 0 && out[8] == 0 && out[9] == 0);
}

PSM_TEST(mesh_record_refuses_garbage) {
	uint32_t out[10] {};
	for (const auto& record: kRecords) {
		ConvertMeshRecord(Inputs(false), record, out);
		PSM_CHECK(out[0] <= 65535u && out[1] <= 65535u);
		PSM_CHECK(uint64_t {out[0]} * out[1] <= (1u << 16u));
		PSM_CHECK((out[0] == 0) == (out[1] == 0));
	}
}

PSM_TEST(mesh_draws_have_a_size_limit) {
	ShaderMeshInputInfo mesh;
	mesh.input_primitive      = static_cast<uint32_t>(Prospero::PrimitiveType::kTriList);
	mesh.primitives_per_group = 128;
	PSM_CHECK(MeshDrawFits(mesh, 0, 1));
	PSM_CHECK(MeshDrawFits(mesh, 2621440, 1));      // a 10 MiB index buffer, all of it
	PSM_CHECK(!MeshDrawFits(mesh, 2621440, 2));     // over a million primitives
	PSM_CHECK(!MeshDrawFits(mesh, 300, 0xffffffffu));
	PSM_CHECK(!MeshDrawFits(mesh, 0xffffffffu, 1));
	mesh.primitives_per_group = 1;
	PSM_CHECK(!MeshDrawFits(mesh, 3u * 65537u, 1)); // too many groups
}

PSM_TEST(mesh_record_kernel_matches_the_twin) {
	id<MTLDevice> device = PsmTest::Device();
	if (device == nil) {
		return;
	}
	for (int indexed = 0; indexed < 2; indexed++) {
		for (const auto& record: kRecords) {
			id<MTLBuffer> in  = [device newBufferWithBytes:record length:20 options:MTLResourceStorageModeShared];
			id<MTLBuffer> out = [device newBufferWithLength:MeshIndirectBytes options:MTLResourceStorageModeShared];
			PsmTest::Run(^(id<MTLCommandBuffer> cb) {
				g_encoder = [cb computeCommandEncoder];
				PSM_CHECK(EncodeMeshIndirect(in, 0, Inputs(indexed != 0), out, 0));
				[g_encoder endEncoding];
				g_encoder = nil;
			});
			uint32_t expected[10] {};
			ConvertMeshRecord(Inputs(indexed != 0), record, expected);
			PSM_CHECK(std::memcmp(out.contents, expected, sizeof(expected)) == 0);
		}
	}
}

// NPS5_PSM_MESH_SPLIT: a draw over the bounds becomes parts that each fit and together cover every primitive of every
// instance exactly once, in order.
namespace {
ShaderMeshInputInfo SplitMesh(Prospero::PrimitiveType type, uint32_t per_group) {
	ShaderMeshInputInfo m;
	m.input_primitive      = static_cast<uint32_t>(type);
	m.primitives_per_group = per_group;
	m.max_vertices         = 64;
	m.max_primitives       = per_group;
	return m;
}
// Checks the parts of a draw: each fits, the primitive ranges tile [0, primitives) for every instance range, and the
// part draws address the right indices / vertices.
void CheckParts(const ShaderMeshInputInfo& m, uint32_t count, uint32_t instances, bool indexed) {
	std::vector<MeshPart> parts;
	PSM_CHECK(!MeshDrawFits(m, count, instances));
	PSM_CHECK(SplitMeshDraw(m, count, instances, parts) == MeshSplit::Split);
	PSM_CHECK(!parts.empty() && parts.size() <= MaxSplitParts);
	const uint32_t primitives = m.InputPrimitiveCount(count);
	const bool     strip      = m.InputPrimitiveStep() != m.InputPrimitiveSize();
	MeshDraw       draw;
	draw.count = count; draw.instance_count = instances; draw.first_vertex = 7; draw.first_instance = 3;
	draw.index_size = indexed ? 2 : 0; draw.index_address = indexed ? 0x10000 : 0;
	uint64_t covered = 0;
	uint32_t next_prim = 0, inst = 0;
	for (const auto& p: parts) {
		const auto d = MeshPartDraw(m, draw, p);
		PSM_CHECK(MeshDrawFits(m, d.count, d.instance_count));
		PSM_CHECK(m.InputPrimitiveCount(d.count) == p.primitives);
		if (p.first_instance != inst) { // a new instance range starts at primitive 0
			PSM_CHECK(next_prim == primitives);
			PSM_CHECK(p.first_instance == inst + parts[0].instances);
			inst = p.first_instance; next_prim = 0;
		}
		PSM_CHECK(p.first_primitive == next_prim);
		if (strip) {
			PSM_CHECK(p.first_primitive % 2 == 0); // the winding stays
		}
		const uint32_t start = p.first_primitive * m.InputPrimitiveStep();
		if (indexed) {
			PSM_CHECK(d.index_address == 0x10000 + uint64_t {start} * 2 && d.first_vertex == 7);
		} else {
			PSM_CHECK(d.first_vertex == 7 + start && d.index_address == 0);
		}
		PSM_CHECK(d.first_instance == 3 + p.first_instance);
		next_prim += p.primitives;
		covered += uint64_t {p.primitives} * p.instances;
	}
	PSM_CHECK(next_prim == primitives);
	PSM_CHECK(covered == uint64_t {primitives} * instances);
}
} // namespace

PSM_TEST(mesh_split_too_many_groups) {
	const auto list = SplitMesh(Prospero::PrimitiveType::kTriList, 1);
	CheckParts(list, 3u * 70000u, 1, true);    // 70,000 groups
	CheckParts(list, 3u * 70000u, 1, false);
	const auto strip = SplitMesh(Prospero::PrimitiveType::kTriStrip, 3);
	CheckParts(strip, 2u + 3u * 70001u, 1, true);
}
PSM_TEST(mesh_split_too_many_instances) {
	const auto list = SplitMesh(Prospero::PrimitiveType::kTriList, 64);
	CheckParts(list, 3u * 64u * 300u, 400, true); // 300 groups x 400 instances
	CheckParts(list, 3u * 64u, 70000, false);     // one group, 70,000 instances
}
PSM_TEST(mesh_split_too_many_primitives) {
	const auto list = SplitMesh(Prospero::PrimitiveType::kTriList, 128);
	CheckParts(list, 3u * 128u * 9000u, 1, true); // 1.15 M primitives, 9,000 groups
}
// Negative controls: draws that fit are not split, fans and absurd draws stay left out.
PSM_TEST(mesh_split_refuses) {
	std::vector<MeshPart> parts;
	const auto list = SplitMesh(Prospero::PrimitiveType::kTriList, 64);
	PSM_CHECK(SplitMeshDraw(list, 3u * 64u * 10u, 2, parts) == MeshSplit::Fits && parts.empty());
	PSM_CHECK(SplitMeshDraw(list, 0, 1, parts) == MeshSplit::Empty);
	PSM_CHECK(SplitMeshDraw(list, 300, 0, parts) == MeshSplit::Empty);
	const auto fan = SplitMesh(Prospero::PrimitiveType::kTriFan, 1);
	PSM_CHECK(SplitMeshDraw(fan, 2u + 70000u, 1, parts) == MeshSplit::Fan && parts.empty());
	PSM_CHECK(SplitMeshDraw(list, 0xFFFFFFF0u, 60000, parts) == MeshSplit::TooMany && parts.empty());
}

// meshnow K1: mode 4's conversion keeps first + count inside the index buffer (the mesh shader reads its indices at
// base + first x size). The old rule (clamp_first 0, kept for mode 3) is the negative control.
PSM_TEST(first_plus_count_stays_in_the_index_buffer) {
	auto           in        = Inputs(true); // 900 indices
	const uint32_t record[5] = {6, 1, 900 - 2, 0, 0};
	uint32_t       out[10] {};
	ConvertMeshRecord(in, record, out); // old rule
	const uint64_t base = uint64_t {in.index_base_lo} | (uint64_t {in.index_base_hi} << 32u);
	const uint64_t past = base + uint64_t {in.index_buffer_size} * in.index_size;
	const uint64_t end  = (uint64_t {out[8]} | (uint64_t {out[9]} << 32u)) + uint64_t {out[4]} * in.index_size;
	PSM_CHECK(out[0] > 0 && end > past); // control: the old kernel reads past the buffer
	in.clamp_first = 1;
	ConvertMeshRecord(in, record, out);
	PSM_EQ(out[0], 0u);
	PSM_EQ(out[1], 0u);
	const uint32_t inside[5] = {6, 1, 900 - 6, 0, 0}; // exactly to the end: drawn
	ConvertMeshRecord(in, inside, out);
	PSM_CHECK(out[0] > 0 && out[1] == 1);
	const uint32_t huge_first[5] = {3, 1, 0xfffffffeu, 0, 0}; // first + count wraps 32 bits
	ConvertMeshRecord(in, huge_first, out);
	PSM_EQ(out[0], 0u);
	in.indexed    = 0; // not indexed: no index buffer, nothing to clamp
	in.index_size = 0;
	ConvertMeshRecord(in, record, out);
	PSM_CHECK(out[0] > 0);
}

PSM_TEST(an_indexed_record_without_a_buffer_size_is_not_eligible) {
	auto in              = Inputs(true);
	in.index_buffer_size = 0;
	const uint32_t record[5] = {6, 1, 0, 0, 0};
	uint32_t       out[10] {};
	ConvertMeshRecord(in, record, out);
	PSM_CHECK(out[0] > 0); // control: the old rule draws it, unbounded
	in.clamp_first = 1;
	ConvertMeshRecord(in, record, out);
	PSM_EQ(out[0], 0u);
}

PSM_TEST(kernel_and_twin_agree) {
	id<MTLDevice> device = PsmTest::Device();
	if (device == nil) {
		return;
	}
	constexpr uint32_t N = 10000;
	uint32_t           seed = 0x2468aceu;
	const auto         next = [&] {
		seed = seed * 1664525u + 1013904223u;
		return seed;
	};
	std::vector<uint32_t> records(N * 5);
	std::vector<MeshIndirectInputs> inputs(N);
	for (uint32_t i = 0; i < N; i++) {
		auto& in                = inputs[i];
		in.indexed              = next() & 1u;
		in.index_size           = in.indexed != 0 ? (next() % 3 == 0 ? 4u : (next() & 1u) ? 2u : 1u) : 0u;
		in.index_base_lo        = next();
		in.index_base_hi        = next() & 0xffu;
		in.index_buffer_size    = next() % 4 == 0 ? 0u : next() % 5000u;
		in.primitive_size       = 3;
		in.primitive_step       = (next() & 1u) ? 3u : 1u;
		in.primitives_per_group = 1u + next() % 128u;
		in.clamp_first          = next() % 8 == 0 ? 0u : 1u;
		for (uint32_t w = 0; w < 5; w++) { // garbage, small and edge values
			const uint32_t r = next();
			records[i * 5 + w] = (r & 3u) == 0 ? next() : (r & 3u) == 1 ? next() % 70000u : (r & 3u) == 2 ? next() % 16u : in.index_buffer_size - (next() & 7u);
		}
	}
	id<MTLBuffer> rec = [device newBufferWithBytes:records.data() length:records.size() * 4 options:MTLResourceStorageModeShared];
	id<MTLBuffer> out = [device newBufferWithLength:uint64_t {N} * 64 options:MTLResourceStorageModeShared];
	PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		g_encoder = [cb computeCommandEncoder];
		for (uint32_t i = 0; i < N; i++) {
			PSM_CHECK(EncodeMeshIndirect(rec, uint64_t {i} * 20, inputs[i], out, uint64_t {i} * 64));
		}
		[g_encoder endEncoding];
		g_encoder = nil;
	});
	uint32_t differ = 0;
	for (uint32_t i = 0; i < N; i++) {
		uint32_t expected[10] {};
		ConvertMeshRecord(inputs[i], records.data() + i * 5, expected);
		differ += std::memcmp(static_cast<const uint8_t*>(out.contents) + uint64_t {i} * 64, expected, sizeof(expected)) != 0 ? 1u : 0u;
	}
	PSM_EQ(differ, 0u);
}

// The bounding kernel on the GPU against its twin: random and edge records, per-record index buffer sizes, both modes;
// and the counters. The sizes are written AFTER the kernel is recorded (as a later draw of the run does) and before the
// commit: the kernel must see them.
PSM_TEST(clamp_kernel_and_twin_agree) {
	id<MTLDevice> device = PsmTest::Device();
	if (device == nil) {
		return;
	}
	constexpr uint32_t N = 4096;
	uint32_t           seed = 0x13572468u;
	const auto         next = [&] {
		seed = seed * 1664525u + 1013904223u;
		return seed;
	};
	for (const uint32_t watch: {0u, 1u}) {
		for (const uint32_t indexed: {1u, 0u}) {
			std::vector<uint32_t> records(N * 5), sizes(N);
			for (uint32_t i = 0; i < N; i++) {
				sizes[i] = next() % 5 == 0 ? ClampUnknownElements : next() % 6000u;
				for (uint32_t w = 0; w < 5; w++) {
					const uint32_t r   = next();
					records[i * 5 + w] = (r & 3u) == 0 ? next() : (r & 3u) == 1 ? next() % 7000u : (r & 3u) == 2 ? next() % 16u : sizes[i] - (next() & 7u);
				}
			}
			ClampInputs in;
			in.indexed = indexed;
			in.watch   = watch;
			in.stride  = 20;
			id<MTLBuffer> rec  = [device newBufferWithBytes:records.data() length:records.size() * 4 options:MTLResourceStorageModeShared];
			id<MTLBuffer> out  = [device newBufferWithLength:uint64_t {N} * ClampedStride options:MTLResourceStorageModeShared];
			id<MTLBuffer> left = [device newBufferWithLength:ClampLeftDwords * 4 options:MTLResourceStorageModeShared];
			id<MTLBuffer> elem = [device newBufferWithLength:uint64_t {N} * 4 options:MTLResourceStorageModeShared];
			std::memset(left.contents, 0, ClampLeftDwords * 4);
			std::memset(elem.contents, 0xff, uint64_t {N} * 4); // not known yet
			PsmTest::Run(^(id<MTLCommandBuffer> cb) {
				g_encoder = [cb computeCommandEncoder];
				PSM_CHECK(EncodeClampRecords(rec, 0, in, N, out, 0, left, elem, 0));
				[g_encoder endEncoding];
				g_encoder = nil;
				std::memcpy(elem.contents, sizes.data(), uint64_t {N} * 4); // the later draws' sizes, before the commit
			});
			uint32_t differ = 0, large = 0, outside = 0;
			for (uint32_t i = 0; i < N; i++) {
				uint32_t    expected[5] {};
				const auto* record = records.data() + i * 5;
				ClampRecord(in, record, expected, sizes[i]);
				differ += std::memcmp(static_cast<const uint8_t*>(out.contents) + uint64_t {i} * ClampedStride, expected, sizeof(expected)) != 0 ? 1u : 0u;
				const auto verdict = ClampCheck(in, record, sizes[i]);
				large   += verdict == ClampVerdict::Large && record[0] != 0 && record[1] != 0 ? 1u : 0u;
				outside += verdict == ClampVerdict::Outside ? 1u : 0u;
			}
			const auto* counters = static_cast<const uint32_t*>(left.contents);
			PSM_EQ(differ, 0u);
			PSM_EQ(counters[ClampLeftLarge], large);
			PSM_EQ(counters[ClampLeftOutside], outside);
			PSM_CHECK(indexed != 0 ? outside > 100 : outside == 0); // the test does test it
			if (outside != 0) { // the first one the kernel met is one of them, with its buffer's size
				const uint32_t* first = counters + ClampLeftFirst;
				bool            found = false;
				for (uint32_t i = 0; i < N && !found; i++) {
					found = std::equal(first, first + 5, records.data() + i * 5) && counters[ClampLeftFirstElements] == sizes[i] &&
					        ClampCheck(in, records.data() + i * 5, sizes[i]) == ClampVerdict::Outside;
				}
				PSM_CHECK(found);
			}
		}
	}
}

// meshnow K5: mode 4's kernels are asked for (and so built) at start, and expected there.
PSM_TEST(mesh_kernels_are_built_at_start) {
	Compute::g_expected.clear();
	Compute::g_built.clear();
	PrebuildMeshKernels();
	const auto has = [](const std::vector<std::string>& v, const char* k) { return std::find(v.begin(), v.end(), k) != v.end(); };
	PSM_CHECK(has(Compute::g_expected, "psm_mesh_indirect") && has(Compute::g_expected, "psm_clamp_records"));
	PSM_CHECK(has(Compute::g_built, "psm_mesh_indirect") && has(Compute::g_built, "psm_clamp_records"));
}

PSM_TEST_MAIN()
