#ifndef KYTY_GRAPHICS_PSM_PSM_SEEN_H_
#define KYTY_GRAPHICS_PSM_PSM_SEEN_H_

// psm: NPS5_PSM_SEEN=1 (off): what a depth pre-pass has hidden is not shaded again.
//
// A draw behind an EQUAL depth test (a level's plants) goes over what a pre-pass has drawn, to give it its colours.
// Most of its triangles are behind something there or smaller than a pixel, and all of their vertices are worked out
// for nothing. With this word the pre-pass's draws also write which triangle each pixel shows (an image in colour slot
// 7, beside the depth); a kernel lists those triangles, and the later draw, made once for each of its instances, has
// only them.
//
// Which triangle of the pre-pass is which of the later draw's: the same indices, and an instance with the same 64
// bytes, its matrix (the positions are the same bit by bit, or the equal test would fail). They are looked for in every
// buffer of the vertex program that holds 64 bytes for each instance and looks like matrices: other buffers have that
// size by chance (the 256 bytes of a table of numbers in a draw of four). Where two of them say two things the draw is left
// alone. What is not found is drawn as ever, and a triangle that is listed and hidden after all is only work: the depth
// test still decides.
//
// The pass that gets the image: one with no colours that clears a depth buffer which a draw behind an equal test used
// in one of the frames before. Its draws of meshes that such a draw used write; all others leave the image alone.

#include "graphics/shader/recompiler/ir/ResourceSnapshot.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Libs::Graphics::Psm {
struct PassInfo;
}

namespace Libs::Graphics::Psm::Seen {

inline constexpr uint32_t Slot          = 7;        // of the image, among a pass's colour targets
inline constexpr uint32_t InstanceIndex = 5;        // [[buffer(n)]] of a vertex function's table or instance (psm_spirv.h)
inline constexpr uint32_t MatrixBytes   = 64;
inline constexpr uint32_t MostTriangles = 4u << 20; // of a pre-pass, all instances
inline constexpr uint32_t MostEntries   = 32768;    // instances of a pre-pass
inline constexpr uint32_t MostArrays    = 4;        // buffers of 64 bytes an instance that are looked at

inline uint64_t Mix(uint64_t h, uint64_t v) {
	h = (h ^ v) * 0xff51afd7ed558ccdull;
	return h ^ (h >> 32u);
}
inline uint64_t HashBytes(const uint8_t* bytes, size_t size, uint64_t h = 0xcbf29ce484222325ull) {
	for (size_t at = 0; at + 8 <= size; at += 8) {
		uint64_t v = 0;
		std::memcpy(&v, bytes + at, 8);
		h = Mix(h, v);
	}
	return h;
}

// What a draw takes its triangles from.
struct Mesh {
	uint64_t indices = 0; // guest address
	uint32_t count   = 0; // of them
	int32_t  base    = 0; // added to each

	[[nodiscard]] uint64_t Key() const { return Mix(Mix(Mix(0x9e3779b97f4a7c15ull, indices), count), static_cast<uint32_t>(base)); }
};

// An instance of a mesh in the pre-pass: its triangles' numbers are `base` on.
struct Entry {
	uint64_t indices   = 0; // GPU address of its 16-bit indices
	uint32_t base      = 0; // a multiple of 4
	uint32_t triangles = 0;
	int32_t  vertex    = 0; // the mesh's base vertex
	uint32_t pad       = 0;
};
static_assert(sizeof(Entry) == 24);

// A pre-pass's instances.
class Table {
public:
	void Clear() {
		m_entries.clear();
		m_keys.clear();
		m_missed.clear();
		m_triangles = 0;
	}
	[[nodiscard]] bool                   Empty() const { return m_entries.empty(); }
	[[nodiscard]] std::span<const Entry> Entries() const { return m_entries; }
	[[nodiscard]] uint32_t               Triangles() const { return m_triangles; }

	// An instance with these matrices (hashes, one of each array; all it has). Its entry; nothing: no room.
	std::optional<uint32_t> Add(const Mesh& mesh, uint64_t gpu_indices, std::span<const uint64_t> matrices) {
		const uint64_t key   = mesh.Key();
		uint32_t       known = None;
		bool           same  = !matrices.empty();
		for (const auto m: matrices) { // the same instance once more
			const auto it = m_keys.find(Mix(key, m));
			if (it == m_keys.end() || it->second == None || (known != None && known != it->second)) {
				same = false;
				break;
			}
			known = it->second;
		}
		if (same) {
			return known;
		}
		const uint32_t triangles = mesh.count / 3u, room = (triangles + 3u) & ~3u;
		if (matrices.empty() || triangles == 0 || m_entries.size() >= MostEntries || m_triangles + room > MostTriangles) {
			return std::nullopt;
		}
		const auto entry = static_cast<uint32_t>(m_entries.size());
		m_entries.push_back({gpu_indices, m_triangles, triangles, mesh.base, 0});
		m_triangles += room;
		for (const auto m: matrices) {
			const auto [it, added] = m_keys.try_emplace(Mix(key, m), entry);
			if (!added) {
				it->second = None; // two instances have it: not what tells them apart
			}
		}
		return entry;
	}
	// The pre-pass draws this mesh without writing what it draws: no draw of it is cut short.
	void Miss(const Mesh& mesh) { m_missed.insert(mesh.Key()); }
	// The entry of a later draw's instance: the one that all of these that are known name (there is last frame's matrix,
	// too, which is the same for what stands still).
	[[nodiscard]] std::optional<uint32_t> Find(const Mesh& mesh, std::span<const uint64_t> matrices) const {
		const uint64_t key = mesh.Key();
		if (m_missed.contains(key)) {
			return std::nullopt;
		}
		std::optional<uint32_t> found;
		for (const auto m: matrices) {
			if (const auto it = m_keys.find(Mix(key, m)); it != m_keys.end() && it->second != None) {
				if (found && *found != it->second) {
					return std::nullopt;
				}
				found = it->second;
			}
		}
		return found;
	}

private:
	static constexpr uint32_t              None = UINT32_MAX;
	std::vector<Entry>                     m_entries;
	std::unordered_map<uint64_t, uint32_t> m_keys;
	std::unordered_set<uint64_t>           m_missed;
	uint32_t                               m_triangles = 0;
};

// The buffers among a stage's V#s that hold exactly 64 bytes for each of `instances`.
inline uint32_t MatrixArrays(std::span<const ShaderRecompiler::IR::DescriptorValue> buffers, uint32_t instances,
                             std::array<uint64_t, MostArrays>& out) {
	uint32_t n = 0;
	for (const auto& b: buffers) {
		const uint64_t address = b.dwords[0] | (uint64_t {b.dwords[1] & 0xffffu} << 32u);
		const uint64_t stride  = (b.dwords[1] >> 16u) & 0x3fffu;
		const uint64_t bytes   = stride != 0 ? stride * b.dwords[2] : b.dwords[2];
		if (address != 0 && bytes == uint64_t {instances} * MatrixBytes && n < MostArrays &&
		    std::find(out.begin(), out.begin() + n, address) == out.begin() + n) {
			out[n++] = address;
		}
	}
	return n;
}

// Four rows of four floats, the fourth column 0, 0, 0, 1.
inline bool LooksLikeMatrix(const uint8_t* bytes) {
	uint32_t w[16];
	std::memcpy(w, bytes, MatrixBytes);
	return (w[3] | w[7] | w[11]) << 1u == 0 && w[15] == 0x3f800000u;
}

// --- psm_seen.mm (the recording thread) -------------------------------------------------------------------------
[[nodiscard]] bool On() noexcept;

// A draw of 16-bit indices, a list of triangles, without base instance.
struct Draw {
	Mesh                  mesh;
	uint64_t              gpu_indices = 0;
	uint64_t              vertex      = 0; // the guest program's hash, for the log
	uint32_t              instances   = 0;
	std::vector<uint64_t> matrices; // hashes: instance after instance, `arrays` each
	uint32_t              arrays = 0;

	[[nodiscard]] std::span<const uint64_t> Of(uint32_t instance) const { return std::span(matrices).subspan(size_t {instance} * arrays, arrays); }
};
// Fills in the matrices. False: none are known (no such buffer, or the GPU writes it).
bool ReadMatrices(Draw& draw, std::span<const ShaderRecompiler::IR::DescriptorValue> buffers);

// A draw behind an equal test uses this mesh and depth buffer. The pre-pass's entries for its instances (valid until
// the next call); empty: it is drawn as it is.
std::span<const uint32_t> Find(Draw& draw, uint64_t depth, std::span<const ShaderRecompiler::IR::DescriptorValue> buffers);
// Draws of this mesh are wanted in the pre-pass.
[[nodiscard]] bool Wanted(const Mesh& mesh);
// The pass of this serial has the image.
[[nodiscard]] bool Writes(uint64_t pass_serial) noexcept;
// This mesh is drawn into this depth buffer without writing to the image.
void Miss(const Mesh& mesh, uint64_t depth);
// The image's pass is over, or will be, and its triangles are not listed yet: before the next pass begins.
[[nodiscard]] bool Unlisted() noexcept;
void               List();
[[nodiscard]] bool Listed() noexcept;
void               FrameEnd();
// NPS5_PSM_SEEN_LOG: what became of a draw.
void LogDraw(const char* what, const Mesh& mesh, uint32_t instances, uint32_t arrays, std::span<const ShaderRecompiler::IR::DescriptorValue> buffers,
             uint64_t vertex);

#ifdef __OBJC__
// psm_pass: a pass begins; cleared: it clears its depth buffer. The image for it to have, or nil.
id<MTLTexture> PassBegins(const PassInfo& pass, bool cleared);
void           PassBegan(uint64_t pass_serial); // ... the one with the image
// A draw of that pass: the table of its instances' first triangles. Nil: there is no room.
struct Ids {
	__unsafe_unretained id<MTLBuffer> buffer = nil;
	uint64_t                          offset = 0;
};
Ids AddDraw(Draw& draw, std::span<const ShaderRecompiler::IR::DescriptorValue> buffers);
// The listed triangles: 16-bit indices, and an entry's record (MTLDrawIndexedPrimitivesIndirectArguments).
[[nodiscard]] id<MTLBuffer> Indices() noexcept;
[[nodiscard]] id<MTLBuffer> Records() noexcept;
inline constexpr uint32_t   RecordBytes = 20;
#endif

} // namespace Libs::Graphics::Psm::Seen

#endif // KYTY_GRAPHICS_PSM_PSM_SEEN_H_
