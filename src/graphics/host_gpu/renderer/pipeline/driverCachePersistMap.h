#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_DRIVERCACHEPERSISTMAP_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_DRIVERCACHEPERSISTMAP_H_

// nps5 shmem16: KYTY_DRIVER_CACHE_PERSIST_MAP=1 (default off;
// PipelineCache::InitializeDriverCache).
//
// The driver cache file is mapped read-only (MAP_SHARED, PROT_READ) and the mapping is kept for the
// life of the process, never unmapped. Its payload is handed to vkCreatePipelineCache as the
// initial data, and KosmicKrisp is told through KK_PIPELINE_CACHE_BORROW=<hex addr>:<hex size>
// (KK kk-shmem16 vk_cache_borrow.h) that this range stays valid: KK then keeps its imported
// objects and the packed MSL of every shader loaded from the cache as pointers into the file
// (U11: 709 MB of heap copies) instead of copying them. Clean file pages are not part of the
// process footprint (phys_footprint) and the kernel can drop and re-read them.
//
// Safety: every save writes <file>.tmp and rename(2)s it over the file (WriteDriverCache), so the
// mapped inode is never written or truncated while it is mapped; a later save makes a new inode.
// Header only, no GPU; driver_cache_persist_map_tests.

#include <cerrno>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <xxhash.h>

namespace Libs::Graphics::DriverCachePersistMap {

struct Image {
	const uint8_t* map          = nullptr; // whole file (kept mapped)
	size_t         map_size     = 0;
	const uint8_t* payload      = nullptr; // vkCreatePipelineCache initial data
	size_t         payload_size = 0;
};

// The file layout of WriteDriverCache: signature text, XXH3-64 of the payload, payload. True and
// payload set only for a complete, matching image within cap bytes.
inline bool Validate(const uint8_t* data, size_t size, std::string_view signature, size_t cap,
                     Image* out) {
	if (data == nullptr || size > cap || size < signature.size() + sizeof(uint64_t)) return false;
	if (std::memcmp(data, signature.data(), signature.size()) != 0) return false;
	uint64_t hash = 0;
	std::memcpy(&hash, data + signature.size(), sizeof(hash));
	const uint8_t* payload      = data + signature.size() + sizeof(hash);
	const size_t   payload_size = size - signature.size() - sizeof(hash);
	if (payload_size == 0 || XXH3_64bits(payload, payload_size) != hash) return false;
	out->payload      = payload;
	out->payload_size = payload_size;
	return true;
}

// Maps path read-only and validates it. On failure nothing stays mapped and reason names why.
inline bool MapAndValidate(const char* path, std::string_view signature, size_t cap, Image* out,
                           std::string* reason) {
	*out   = {};
	int fd = ::open(path, O_RDONLY | O_CLOEXEC);
	if (fd < 0) {
		*reason = std::string("open: ") + std::strerror(errno);
		return false;
	}
	struct stat st {};
	if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
		::close(fd);
		*reason = "empty or unreadable file";
		return false;
	}
	const auto size = static_cast<size_t>(st.st_size);
	void*      map  = ::mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
	::close(fd); // the mapping keeps the inode
	if (map == MAP_FAILED) {
		*reason = std::string("mmap: ") + std::strerror(errno);
		return false;
	}
	Image image;
	image.map      = static_cast<const uint8_t*>(map);
	image.map_size = size;
	if (!Validate(image.map, size, signature, cap, &image)) {
		::munmap(map, size);
		*reason = "driver, emulator, or data mismatch";
		return false;
	}
	*out = image;
	return true;
}

// The KK_PIPELINE_CACHE_BORROW value for the payload range.
inline std::string BorrowText(const void* payload, size_t size) {
	char text[64];
	std::snprintf(text, sizeof(text), "%" PRIxPTR ":%zx", reinterpret_cast<uintptr_t>(payload),
	              size);
	return text;
}

} // namespace Libs::Graphics::DriverCachePersistMap

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_DRIVERCACHEPERSISTMAP_H_ */
