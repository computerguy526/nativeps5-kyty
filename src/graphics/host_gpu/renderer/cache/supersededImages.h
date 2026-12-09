#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_SUPERSEDEDIMAGES_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_SUPERSEDEDIMAGES_H_

// A GPU-modified colour image that a CPU write made definitely CPU-dirty, with no kept ranges
// (KYTY_IMAGE_GPU_KEEP), is no source of guest bytes any more: its next GPU use refreshes it whole
// from guest memory, and TextureCache::IsRegionGpuOwnedForRead passes it over for that reason. The
// clean-for-a-backing-read predicate (TextureCache::IsRegionGpuModified, kernel/memory.cpp) still
// counts it as long as its GPU-modified flag stays set, and only a later GPU write, an alias that
// disowns it, or its release clears that flag.
//
// KYTY_MOVIE_LEAN (movieLean.h) is how such images pile up: while a movie plays, the passes that
// would write (and so disown, rewrite or free) them are dropped, and the title's CPU reuses their
// memory for data that every draw reads (per-draw constants). Each of those draws then fails its
// commit-time certificate ("certunclean") and runs on the serial path, frame after frame, for the
// rest of the run. TextureCache::ReleaseSupersededGpuOwnership drops the GPU ownership of exactly
// these images (the "lean exit settle"); this header holds the switch-independent rule
// (tests/MovieLeanTests.cpp drives it on a synthetic image model).
namespace Libs::Graphics::SupersededImages {

// `ImageT` has IsGpuModified(), IsDefinitelyCpuDirty(), HasKeptDirty() and a `depth_id` that
// converts to bool (Image, or a test stand-in). Depth images are not part of the clean predicate.
template <typename ImageT>
[[nodiscard]] bool Superseded(const ImageT& image) {
	return image.IsGpuModified() && !static_cast<bool>(image.depth_id) && image.IsDefinitelyCpuDirty() &&
	       !image.HasKeptDirty();
}

} // namespace Libs::Graphics::SupersededImages

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_SUPERSEDEDIMAGES_H_
