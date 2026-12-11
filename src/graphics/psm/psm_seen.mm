#include "graphics/psm/psm_seen.h"

#include "graphics/psm/psm.h"
#include "graphics/psm/psm_compute.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_sync.h"
#include "graphics/psm/psm_target.h"

#include <algorithm>

// See psm_seen.h. NPS5_PSM_SEEN=1 turns it on; 3 (tests): as if nothing were seen. A line every 300 frames.
// NPS5_PSM_SEEN_LOG=<frame> (off): that frame's draws, what became of each and why.

namespace Libs::Graphics::Psm::Seen {

namespace {

NSString* const Kernels = @R"(
#include <metal_stdlib>
using namespace metal;
struct Entry { ulong indices; uint base, triangles; int base_vertex; uint pad; };
kernel void psm_seen_mark(texture2d<uint, access::read> image [[texture(0)]], device uchar* marks [[buffer(0)]],
                          constant uint& triangles [[buffer(1)]], uint2 at [[thread_position_in_grid]]) {
  const uint id = image.read(at).x;
  if (id < triangles) marks[id] = 1;
}
kernel void psm_seen_list(constant Entry* entries [[buffer(0)]], device uint* marks [[buffer(1)]], device ushort* list [[buffer(2)]],
                          device uint* records [[buffer(3)]], device atomic_uint* left [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  const Entry e = entries[i];
  const device ushort* indices = reinterpret_cast<const device ushort*>(e.indices);
  const uint first = e.base * 3u;
  uint n = first;
  for (uint word = 0; word * 4u < e.triangles; word++) {
    const uint four = marks[e.base / 4u + word];
    if (four == 0u) continue;
    marks[e.base / 4u + word] = 0u;
    for (uint k = 0; k < 4u; k++) {
      if ((four >> (8u * k) & 1u) == 0u) continue;
      const uint t = (word * 4u + k) * 3u;
      list[n] = indices[t]; list[n + 1u] = indices[t + 1u]; list[n + 2u] = indices[t + 2u];
      n += 3u;
    }
  }
  device uint* r = records + i * 5u;
  r[0] = n - first; r[1] = 1u; r[2] = first; r[3] = uint(e.base_vertex); r[4] = 0u;
  if (n != first) atomic_fetch_add_explicit(left, (n - first) / 3u, memory_order_relaxed);
}
)";

constexpr uint64_t Remembered = 4; // frames

struct State {
	Table                                  table;
	std::unordered_map<uint64_t, uint64_t> meshes; // drawn behind an equal test: the last frame + 1
	std::unordered_map<uint64_t, uint64_t> depths; // the depth buffers of those
	uint64_t                               frame  = 1;
	uint64_t                               depth  = 0; // the pre-pass's, 0: none in this frame
	uint64_t                               pass   = 0; // its pass
	bool                                   listed = false;
	uint32_t                               width = 0, height = 0;
	std::vector<uint32_t>                  found;
	id<MTLTexture>                         image   = nil;
	id<MTLBuffer>                          marks   = nil; // a byte a triangle
	id<MTLBuffer>                          list    = nil; // six bytes a triangle
	id<MTLBuffer>                          records = nil;
	id<MTLBuffer>                          left    = nil; // a count of all triangles listed
	// Since the last line.
	uint64_t frames = 0, passes = 0, triangles = 0, instances = 0, draws = 0, found_draws = 0, found_instances = 0, unknown = 0, missed = 0;
	uint32_t left_before = 0;
};
State& S() {
	static auto* state = new State;
	return *state;
}

int64_t Word() {
	static const int64_t word = EnvInt("NPS5_PSM_SEEN", 0);
	return word;
}

// `buffer` with room for `bytes`.
id<MTLBuffer> Grown(id<MTLBuffer> buffer, uint64_t bytes, MTLResourceOptions options) {
	if (buffer != nil && buffer.length >= bytes) {
		return buffer;
	}
	return [Device() newBufferWithLength:std::max<uint64_t>(bytes + bytes / 4u, 1u << 16u) options:options];
}

} // namespace

bool On() noexcept {
	static const bool on = Word() != 0;
	return on;
}

static bool Logs() {
	static const int64_t frame = EnvInt("NPS5_PSM_SEEN_LOG", -1);
	return static_cast<int64_t>(S().frame) == frame;
}

void LogDraw(const char* what, const Mesh& mesh, uint32_t instances, uint32_t arrays, std::span<const ShaderRecompiler::IR::DescriptorValue> buffers,
             uint64_t vertex) {
	if (!Logs()) [[likely]] {
		return;
	}
	std::string sizes;
	for (const auto& b: buffers) {
		const uint64_t stride = (b.dwords[1] >> 16u) & 0x3fffu;
		sizes += " " + std::to_string(stride != 0 ? stride * b.dwords[2] : b.dwords[2]);
	}
	PSM_LOG("seen-log: %s vs %016llx indices %llx n %u base %d instances %u arrays %u | buffers%s", what, static_cast<unsigned long long>(vertex),
	        static_cast<unsigned long long>(mesh.indices), mesh.count, mesh.base, instances, arrays, sizes.c_str());
}

bool ReadMatrices(Draw& draw, std::span<const ShaderRecompiler::IR::DescriptorValue> buffers) {
	std::array<uint64_t, MostArrays> arrays {};
	draw.matrices.clear();
	draw.arrays = draw.instances != 0 && draw.instances <= 4096 ? MatrixArrays(buffers, draw.instances, arrays) : 0;
	uint32_t                          good = 0;
	static std::vector<uint8_t>       bytes;
	static std::vector<uint64_t>      hashes;
	hashes.assign(size_t {draw.instances} * MostArrays, 0);
	bytes.resize(size_t {draw.instances} * MatrixBytes);
	for (uint32_t a = 0; a < draw.arrays; a++) {
		if (Memory::IsGpuWritten(arrays[a], bytes.size()) || !Memory::Read(arrays[a], bytes.data(), bytes.size())) {
			continue;
		}
		bool matrices = true;
		for (uint32_t i = 0; i < draw.instances && matrices; i++) {
			matrices = LooksLikeMatrix(&bytes[size_t {i} * MatrixBytes]);
		}
		if (!matrices) {
			continue;
		}
		for (uint32_t i = 0; i < draw.instances; i++) {
			hashes[size_t {i} * MostArrays + good] = HashBytes(&bytes[size_t {i} * MatrixBytes], MatrixBytes);
		}
		good++;
	}
	draw.arrays = good;
	for (uint32_t i = 0; i < draw.instances && good != 0; i++) {
		draw.matrices.insert(draw.matrices.end(), &hashes[size_t {i} * MostArrays], &hashes[size_t {i} * MostArrays] + good);
	}
	return good != 0;
}

std::span<const uint32_t> Find(Draw& draw, uint64_t depth, std::span<const ShaderRecompiler::IR::DescriptorValue> buffers) {
	auto& s                  = S();
	s.meshes[draw.mesh.Key()] = s.frame;
	s.depths[depth]           = s.frame;
	s.draws++;
	s.found.clear();
	if (s.depth != depth || s.table.Empty()) {
		LogDraw("equal, no pre-pass", draw.mesh, draw.instances, 0, buffers, draw.vertex);
		return {};
	}
	if (!ReadMatrices(draw, buffers)) {
		s.unknown++;
		LogDraw("equal, no matrices", draw.mesh, draw.instances, draw.arrays, buffers, draw.vertex);
		return {};
	}
	for (uint32_t i = 0; i < draw.instances; i++) {
		const auto entry = s.table.Find(draw.mesh, draw.Of(i));
		if (!entry) {
			s.found.clear();
			LogDraw("equal, not found", draw.mesh, draw.instances, draw.arrays, buffers, draw.vertex);
			return {};
		}
		s.found.push_back(*entry);
	}
	LogDraw("equal, found", draw.mesh, draw.instances, draw.arrays, buffers, draw.vertex);
	s.found_draws++;
	s.found_instances += draw.instances;
	return s.found;
}

bool Wanted(const Mesh& mesh) {
	const auto& s  = S();
	const auto  it = s.meshes.find(mesh.Key());
	return it != s.meshes.end() && it->second + Remembered > s.frame;
}

bool Writes(uint64_t pass_serial) noexcept {
	const auto& s = S();
	return s.pass != 0 && s.pass == pass_serial && !s.listed;
}

void Miss(const Mesh& mesh, uint64_t depth) {
	auto& s = S();
	if (s.depth == depth) {
		s.missed++;
		s.table.Miss(mesh);
	}
}

bool Unlisted() noexcept {
	const auto& s = S();
	return s.depth != 0 && !s.listed && !s.table.Empty();
}

bool Listed() noexcept {
	const auto& s = S();
	return s.depth != 0 && s.listed;
}

void List() {
	auto& s  = S();
	s.listed = true;
	s.pass   = 0;
	const auto                  entries   = s.table.Entries();
	const uint32_t              triangles = s.table.Triangles();
	id<MTLComputePipelineState> mark      = Compute::BuiltinPipeline("psm_seen_mark", Kernels, @"psm_seen_mark");
	id<MTLComputePipelineState> list      = Compute::BuiltinPipeline("psm_seen_list", Kernels, @"psm_seen_list");
	// (Metal orders what touches these by itself: they are bound, never reached through an address.)
	s.marks   = Grown(s.marks, triangles, MTLResourceStorageModePrivate);
	s.list    = Grown(s.list, uint64_t {triangles} * 6u, MTLResourceStorageModePrivate);
	s.records = Grown(s.records, entries.size() * RecordBytes, MTLResourceStorageModePrivate);
	if (s.left == nil) {
		s.left = [Device() newBufferWithLength:16 options:MTLResourceStorageModeShared];
	}
	id<MTLComputeCommandEncoder> encoder = ComputeEncoder(); // ends the pass
	const auto                   upload  = Memory::Upload(entries.data(), entries.size_bytes(), 16);
	if (mark == nil || list == nil || encoder == nil || upload.buffer == nil || s.marks == nil || s.list == nil || s.records == nil || s.left == nil) {
		s.table.Clear();
		s.depth = 0;
		return;
	}
	Sync::BeforeDispatch(encoder, true);
	[encoder setComputePipelineState:mark];
	[encoder setTexture:s.image atIndex:0];
	[encoder setBuffer:s.marks offset:0 atIndex:0];
	const uint32_t all = Word() != 3 ? triangles : 0;
	[encoder setBytes:&all length:sizeof(all) atIndex:1];
	[encoder dispatchThreads:MTLSizeMake(s.width, s.height, 1) threadsPerThreadgroup:MTLSizeMake(32, 32, 1)];
	Sync::BeforeDispatch(encoder, true);
	[encoder setComputePipelineState:list];
	[encoder setBuffer:upload.buffer offset:upload.offset atIndex:0];
	[encoder setBuffer:s.marks offset:0 atIndex:1];
	[encoder setBuffer:s.list offset:0 atIndex:2];
	[encoder setBuffer:s.records offset:0 atIndex:3];
	[encoder setBuffer:s.left offset:0 atIndex:4];
	[encoder dispatchThreads:MTLSizeMake(entries.size(), 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<size_t>(entries.size(), 32), 1, 1)];
	s.passes++;
	s.triangles += triangles;
	s.instances += entries.size();
}

id<MTLTexture> PassBegins(const PassInfo& pass, bool cleared) {
	auto&      s     = S();
	const auto depth = pass.depth.surface.address;
	if (!pass.depth.bound || !cleared) {
		return nil;
	}
	if (s.depth == depth) { // what is in it now is something else
		s.table.Clear();
		s.depth = 0;
	}
	const auto it = s.depths.find(depth);
	if (it == s.depths.end() || it->second + Remembered <= s.frame || pass.color_mask != 0 || pass.layers > 1 || pass.formats.samples > 1) {
		return nil;
	}
	if (s.image == nil || s.width != pass.width || s.height != pass.height) {
		auto* d       = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:pass.width height:pass.height mipmapped:NO];
		d.usage       = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
		d.storageMode = MTLStorageModePrivate;
		s.image       = [Device() newTextureWithDescriptor:d];
		s.image.label = @"psm seen";
		s.width       = pass.width;
		s.height      = pass.height;
	}
	if (s.image == nil) {
		return nil;
	}
	s.table.Clear();
	s.depth  = depth;
	s.listed = false;
	return s.image;
}

void PassBegan(uint64_t pass_serial) {
	S().pass = pass_serial;
}

Ids AddDraw(Draw& draw, std::span<const ShaderRecompiler::IR::DescriptorValue> buffers) {
	auto& s = S();
	if (!ReadMatrices(draw, buffers)) {
		s.unknown++;
		LogDraw("pre-pass, no matrices", draw.mesh, draw.instances, draw.arrays, buffers, draw.vertex);
		return {};
	}
	static std::vector<uint32_t> first;
	first.clear();
	for (uint32_t i = 0; i < draw.instances; i++) {
		const auto entry = s.table.Add(draw.mesh, draw.gpu_indices, draw.Of(i));
		if (!entry) {
			return {};
		}
		first.push_back(s.table.Entries()[*entry].base);
	}
	LogDraw("pre-pass, added", draw.mesh, draw.instances, draw.arrays, buffers, draw.vertex);
	const auto upload = Memory::Upload(first.data(), first.size() * 4u, 16);
	return {upload.buffer, upload.offset};
}

id<MTLBuffer> Indices() noexcept { return S().list; }
id<MTLBuffer> Records() noexcept { return S().records; }

void FrameEnd() {
	if (!On()) {
		return;
	}
	auto& s = S();
	s.frame++;
	s.depth = 0; // a pre-pass is its frame's
	s.pass  = 0;
	s.table.Clear();
	if (s.frame % 64u == 0) {
		const auto old = [&](const auto& m) { return m.second + Remembered <= s.frame; };
		std::erase_if(s.meshes, old);
		std::erase_if(s.depths, old);
	}
	if (++s.frames < 300) {
		return;
	}
	const double   f    = static_cast<double>(s.frames);
	const uint32_t left = s.left != nil ? *static_cast<const uint32_t*>(s.left.contents) : 0;
	PSM_LOG("seen: a frame: %.2f passes of %.0f instances, %.0f triangles, %.0f of them seen | behind an equal test %.1f draws, %.1f of them cut "
	        "short (%.0f instances) | no matrices %.1f, missed %.1f",
	        double(s.passes) / f, double(s.instances) / f, double(s.triangles) / f, double(left - s.left_before) / f, double(s.draws) / f,
	        double(s.found_draws) / f, double(s.found_instances) / f, double(s.unknown) / f, double(s.missed) / f);
	s.left_before = left;
	s.frames = s.passes = s.triangles = s.instances = s.draws = s.found_draws = s.found_instances = s.unknown = s.missed = 0;
}

} // namespace Libs::Graphics::Psm::Seen
