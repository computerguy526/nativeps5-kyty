#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_GATHER_GPU_READS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_GATHER_GPU_READS_H_

// nps5 ryhitch2: KYTY_WRITE_RANGE_GATHER_GPU_READS=1 (live, default 0; with
// KYTY_WRITE_RANGE_GATHER): the gather evaluation (writeRangeGather.h) reads a scatter's index
// bytes as the dispatch will read them, also where the backing is not current for the GPU.
//
// The gather's Loads read through the exact clean gate (TryReadGpuCleanBacking): bytes with no
// buffer GPU-dirty mark, no pending publication, no GPU-modified image. A scatter that binds a
// whole buffer writable marks every byte of it GPU-dirty with its tick (the store index is a loaded
// value), and when its next dispatch's CPU-written source records lie in bytes an earlier
// whole-binding mark left GPU-dirty, every Load is refused -> "address" -> the whole binding is
// marked again (PPSA34056 CS 767501249fd1c77a, the per-draw-constant buffer: the certunclean
// storm). What the dispatch reads is the cache buffer's content after its bindings' uploads, i.e.
// per 4 KiB tracker page:
//   - a page the GPU does not own (CPU-dirty, clean, or only lagging marks): the backing (the read
//   binding's upload
//     copies CPU-dirty pages in; a clean page's buffer bytes equal the backing);
//   - a GPU-owned page: the device buffer's bytes, once every writer of it has completed (its exact
//   GPU-dirty bytes'
//     newest write tick is known complete and no address-writing shader is pending); KosmicKrisp's
//     one host-visible memory type lets the host read them (Buffer::ReadHostRanges, as
//     KYTY_FAULT_HOST_READBACK does);
//   - refused (the Load stays unknown, the whole binding as before): a pending publication or side
//   readback (or a
//     KYTY_FALSE_SHARING_WRITES early-released range, whose bytes uploads skip), a
//     GPU-modified image, a page both CPU-dirty and GPU-owned, a writer not known complete, an
//     address writer pending, the range not inside one cache buffer, or a buffer the host cannot
//     read.
// The soundness argument of the gather is unchanged (writeRangeGather.h): each Load equals what the
// GPU will load.
//
// Header only, no project includes (tests/GatherGpuReadsTests.cpp).

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace Libs::Graphics::GatherGpuReads {

[[nodiscard]] inline int64_t ParseLive(const char* value) {
	return value != nullptr && std::strcmp(value, "1") == 0 ? 1 : 0;
}

enum class Source : uint8_t {
	Backing = 0, // the guest backing holds what the dispatch reads
	Buffer  = 1, // the device buffer holds it (GPU-owned page, writers complete)
	Refuse  = 2, // unknown: the Load stays unknown
};

struct Range {
	bool unbounded_pending = false; // address-writing shader not known complete
	bool pending           = false; // publication or side readback over the range
	bool gpu_image         = false; // GPU-modified image over the range
	bool one_buffer        = false; // the range lies inside one cache buffer
};

struct Page {
	bool     known     = false; // the tracker answered for the page
	bool     cpu_dirty = false;
	bool     gpu_owned = false;
	bool     has_exact = false; // exact GPU-dirty bytes on the page
	uint64_t newest    = 0;     // their newest write tick
};

[[nodiscard]] constexpr Source PageSource(const Range& r, const Page& p, uint64_t known_done) {
	if (!r.one_buffer || r.pending || r.gpu_image || !p.known) {
		return Source::Refuse;
	}
	if (!p.gpu_owned) {
		return Source::Backing;
	}
	if (p.cpu_dirty || r.unbounded_pending || (p.has_exact && p.newest > known_done)) {
		return Source::Refuse;
	}
	return Source::Buffer;
}

} // namespace Libs::Graphics::GatherGpuReads

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_GATHER_GPU_READS_H_
