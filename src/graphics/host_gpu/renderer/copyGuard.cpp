#include "graphics/host_gpu/renderer/copyGuard.h"

#include "graphics/host_gpu/renderer/copyGuardLogic.h"

#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <execinfo.h>
#include <mutex>
#include <unordered_map>
#include <vulkan/vulkan_format_traits.hpp>

namespace Libs::Graphics::CopyGuard {

using namespace CopyGuardLogic;

int Mode() noexcept {
	static const int mode = [] {
		const char* v = std::getenv("KYTY_COPY_GUARD");
		const int   m = v == nullptr || v[0] == '\0'                             ? 0
		                : std::strcmp(v, "2") == 0 || std::strcmp(v, "fix") == 0 ? 2
		                : std::strcmp(v, "0") == 0                               ? 0
		                                                                         : 1;
		if (m != 0) {
			std::printf("Kyty copy guard (KYTY_COPY_GUARD=%s): transfer regions checked against "
			            "their buffers and "
			            "images (%s)\n",
			            v,
			            m == 2 ? "fix: overrunning regions dropped, extents clamped to the mip"
			                   : "report only");
			std::fflush(stdout);
		}
		return m;
	}();
	return mode;
}

bool SlicesEnabled() noexcept {
	static const bool on = [] {
		const char* v  = std::getenv("KYTY_COPY_SLICES");
		const bool  sw = v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
		if (sw) {
			std::printf("Kyty copy slices (KYTY_COPY_SLICES=%s): vkCmdCopyImage regions between "
			            "different formats that "
			            "span several slices are recorded one slice per region (KosmicKrisp stages "
			            "one slice)\n",
			            v);
			std::fflush(stdout);
		}
		return sw || Mode() == 2;
	}();
	return on;
}

namespace {

bool RegistryOn() noexcept {
	return Enabled() || SlicesEnabled();
}

struct ImageEntry {
	uint32_t      width = 1, height = 1, depth = 1, levels = 1, layers = 1;
	vk::Format    format  = vk::Format::eUndefined;
	vk::ImageType type    = vk::ImageType::e2D;
	uint32_t      samples = 1;
};

std::mutex                               g_mutex;
std::unordered_map<uint64_t, uint64_t>   g_buffers; // VkBuffer -> size
std::unordered_map<uint64_t, ImageEntry> g_images;  // VkImage -> create info
std::array<std::atomic<uint64_t>, static_cast<size_t>(Violation::Count)> g_counts {};
std::atomic<uint64_t> g_checked {0}, g_fixed {0}, g_dropped {0};
std::atomic<uint64_t> g_split_regions {0}, g_split_pieces {0}, g_image_unknown {0};
std::atomic<int64_t>  g_last_print_ns {0};

uint64_t Key(vk::Buffer b) noexcept {
	return reinterpret_cast<uint64_t>(static_cast<VkBuffer>(b));
}
uint64_t Key(vk::Image i) noexcept {
	return reinterpret_cast<uint64_t>(static_cast<VkImage>(i));
}

uint64_t BufferSize(vk::Buffer b) {
	std::scoped_lock lock(g_mutex);
	const auto       it = g_buffers.find(Key(b));
	return it != g_buffers.end() ? it->second : 0;
}

bool FindImage(vk::Image i, ImageEntry& out) {
	std::scoped_lock lock(g_mutex);
	const auto       it = g_images.find(Key(i));
	if (it == g_images.end()) return false;
	out = it->second;
	return true;
}

bool IsDepthStencil(vk::Format f) noexcept {
	return f == vk::Format::eD16UnormS8Uint || f == vk::Format::eD24UnormS8Uint ||
	       f == vk::Format::eD32SfloatS8Uint;
}

// The copied aspect's texel block in buffer memory (Vulkan: depth of D24S8 = 4 bytes, stencil = 1
// byte).
Image ToLogic(const ImageEntry& e, uint32_t aspect_bits) {
	Image img;
	img.width         = e.width;
	img.height        = e.height;
	img.depth         = e.depth;
	img.levels        = e.levels;
	img.layers        = e.layers;
	img.depth_stencil = IsDepthStencil(e.format);
	if (aspect_bits == AspectStencil) {
		img.block_bytes = 1;
	} else if (aspect_bits == AspectDepth) {
		img.block_bytes =
		    e.format == vk::Format::eD16Unorm || e.format == vk::Format::eD16UnormS8Uint ? 2u : 4u;
	} else if (aspect_bits == AspectColor && e.format != vk::Format::eUndefined) {
		const auto extent = vk::blockExtent(e.format);
		img.block_w       = extent[0];
		img.block_h       = extent[1];
		img.block_bytes   = vk::blockSize(e.format);
	}
	return img;
}

void Backtrace() {
	void*     frames[24];
	const int n = ::backtrace(frames, 24);
	std::fflush(stdout);
	::backtrace_symbols_fd(frames, n, 1);
}

bool ShouldPrint(Violation v) {
	const auto n = g_counts[static_cast<size_t>(v)].fetch_add(1, std::memory_order_relaxed) + 1;
	return n <= 16 || std::has_single_bit(n);
}

void PrintTotals() {
	const auto now  = std::chrono::duration_cast<std::chrono::nanoseconds>(
	                      std::chrono::steady_clock::now().time_since_epoch())
	                      .count();
	auto       last = g_last_print_ns.load(std::memory_order_relaxed);
	if (now - last < 10'000'000'000ll || !g_last_print_ns.compare_exchange_strong(last, now))
		return;
	std::printf("CopyGuard 10s: checked %" PRIu64 " regions | buffer-overrun %" PRIu64
	            " image-outside %" PRIu64 " aspect-mask %" PRIu64 " source-overrun %" PRIu64
	            " target-overrun %" PRIu64 " staging-slices %" PRIu64 " | fixed %" PRIu64
	            " dropped %" PRIu64 " | split %" PRIu64 " regions into %" PRIu64
	            " (image copies with an unregistered image %" PRIu64 ")\n",
	            g_checked.load(), g_counts[1].load(), g_counts[2].load(), g_counts[3].load(),
	            g_counts[4].load(), g_counts[5].load(), g_counts[6].load(), g_fixed.load(),
	            g_dropped.load(), g_split_regions.load(), g_split_pieces.load(),
	            g_image_unknown.load());
	std::fflush(stdout);
}

CopyImageSide Side(const ImageEntry& e) noexcept {
	CopyImageSide s;
	s.is_3d   = e.type == vk::ImageType::e3D;
	s.format  = static_cast<uint32_t>(e.format);
	s.samples = e.samples;
	s.layers  = e.layers;
	return s;
}

ImageCopy ToLogic(const VkImageCopy& v) noexcept {
	ImageCopy r;
	r.src_aspect      = v.srcSubresource.aspectMask;
	r.src_level       = v.srcSubresource.mipLevel;
	r.src_base_layer  = v.srcSubresource.baseArrayLayer;
	r.src_layer_count = v.srcSubresource.layerCount;
	r.dst_aspect      = v.dstSubresource.aspectMask;
	r.dst_level       = v.dstSubresource.mipLevel;
	r.dst_base_layer  = v.dstSubresource.baseArrayLayer;
	r.dst_layer_count = v.dstSubresource.layerCount;
	r.src_x = v.srcOffset.x, r.src_y = v.srcOffset.y, r.src_z = v.srcOffset.z;
	r.dst_x = v.dstOffset.x, r.dst_y = v.dstOffset.y, r.dst_z = v.dstOffset.z;
	r.w = v.extent.width, r.h = v.extent.height, r.d = v.extent.depth;
	return r;
}

VkImageCopy ToVk(const ImageCopy& r) noexcept {
	VkImageCopy v {};
	v.srcSubresource = {r.src_aspect, r.src_level, r.src_base_layer, r.src_layer_count};
	v.dstSubresource = {r.dst_aspect, r.dst_level, r.dst_base_layer, r.dst_layer_count};
	v.srcOffset      = {r.src_x, r.src_y, r.src_z};
	v.dstOffset      = {r.dst_x, r.dst_y, r.dst_z};
	v.extent         = {r.w, r.h, r.d};
	return v;
}

// vkCmdCopyImage regions (dispatcher hook): report / split the regions KosmicKrisp would push
// through its one-slice temporary buffer. Returns `regions` or `storage` (count updated).
const VkImageCopy* ImageCopies(VkImage source, VkImage destination, uint32_t& count,
                               const VkImageCopy*        regions,
                               std::vector<VkImageCopy>& storage) noexcept {
	if (count == 0 || regions == nullptr) return regions;
	ImageEntry src_entry, dst_entry;
	{
		std::scoped_lock lock(g_mutex);
		const auto       s = g_images.find(reinterpret_cast<uint64_t>(source));
		const auto       d = g_images.find(reinterpret_cast<uint64_t>(destination));
		if (s == g_images.end() || d == g_images.end()) {
			g_image_unknown.fetch_add(1, std::memory_order_relaxed);
			return regions;
		}
		src_entry = s->second;
		dst_entry = d->second;
	}
	const auto src = Side(src_entry);
	const auto dst = Side(dst_entry);
	if (!ThroughBuffer(src, dst)) return regions;
	const bool split = SlicesEnabled();
	bool       any   = false;
	for (uint32_t i = 0; i < count; i++) {
		g_checked.fetch_add(1, std::memory_order_relaxed);
		const auto     r = ToLogic(regions[i]);
		const uint32_t n = ThroughBufferSlices(r, src, dst);
		if (n <= 1) continue;
		any = true;
		if (Enabled() && ShouldPrint(Violation::StagingSlices)) {
			const auto aspect = r.src_aspect == AspectStencil ? AspectStencil
			                    : r.src_aspect == AspectDepth ? AspectDepth
			                                                  : AspectColor;
			const auto blk    = ToLogic(src_entry, aspect);
			const auto bytes =
			    ThroughBufferBytes(r, src, dst, blk.block_w, blk.block_h, blk.block_bytes);
			std::printf(
			    "CopyGuard[vk]: %s image->image region %u/%u: %u slices through a "
			    "one-slice staging buffer "
			    "(KK allocates ~%" PRIu64 " bytes, copies ~%" PRIu64 ")%s | source 0x%" PRIx64
			    " %s vk%u %ux%ux%u levels %u layers %u samples %u: aspect 0x%x level %u "
			    "layers %u+%u offset "
			    "%d,%d,%d | destination 0x%" PRIx64
			    " %s vk%u %ux%ux%u levels %u layers %u samples %u: aspect "
			    "0x%x level %u layers %u+%u offset %d,%d,%d | extent %ux%ux%u\n",
			    ViolationName(Violation::StagingSlices), i, count, n, bytes.allocated, bytes.used,
			    split ? " (split)" : "", reinterpret_cast<uint64_t>(source),
			    src.is_3d ? "3D" : "2D", static_cast<uint32_t>(src_entry.format), src_entry.width,
			    src_entry.height, src_entry.depth, src_entry.levels, src_entry.layers,
			    src_entry.samples, r.src_aspect, r.src_level, r.src_base_layer, r.src_layer_count,
			    r.src_x, r.src_y, r.src_z, reinterpret_cast<uint64_t>(destination),
			    dst.is_3d ? "3D" : "2D", static_cast<uint32_t>(dst_entry.format), dst_entry.width,
			    dst_entry.height, dst_entry.depth, dst_entry.levels, dst_entry.layers,
			    dst_entry.samples, r.dst_aspect, r.dst_level, r.dst_base_layer, r.dst_layer_count,
			    r.dst_x, r.dst_y, r.dst_z, r.w, r.h, r.d);
			Backtrace();
		} else if (!Enabled()) {
			g_counts[static_cast<size_t>(Violation::StagingSlices)].fetch_add(
			    1, std::memory_order_relaxed);
		}
	}
	if (Enabled()) PrintTotals();
	if (!any || !split) return regions;
	storage.clear();
	for (uint32_t i = 0; i < count; i++) {
		const auto     r = ToLogic(regions[i]);
		const uint32_t n = ThroughBufferSlices(r, src, dst);
		if (n <= 1) {
			storage.push_back(regions[i]);
			continue;
		}
		for (uint32_t k = 0; k < n; k++)
			storage.push_back(ToVk(ThroughBufferSlice(r, src, dst, k)));
		const auto done = g_split_regions.fetch_add(1, std::memory_order_relaxed) + 1;
		g_split_pieces.fetch_add(n, std::memory_order_relaxed);
		if (!Enabled() && (done <= 4 || std::has_single_bit(done))) {
			std::printf("Kyty copy slices: image copy %s vk%u -> %s vk%u, extent %ux%ux%u: %u "
			            "slices recorded one per "
			            "region (%" PRIu64 " regions split so far)\n",
			            src.is_3d ? "3D" : "2D", src.format, dst.is_3d ? "3D" : "2D", dst.format,
			            r.w, r.h, r.d, n, done);
			std::fflush(stdout);
		}
	}
	count = static_cast<uint32_t>(storage.size());
	return storage.data();
}

} // namespace

void NoteBuffer(vk::Buffer buffer, uint64_t size) noexcept {
	if (!Enabled() || !buffer) return;
	std::scoped_lock lock(g_mutex);
	g_buffers[Key(buffer)] = size;
}
void ForgetBuffer(vk::Buffer buffer) noexcept {
	if (!Enabled() || !buffer) return;
	std::scoped_lock lock(g_mutex);
	g_buffers.erase(Key(buffer));
}
void NoteImage(vk::Image image, const vk::ImageCreateInfo& info) noexcept {
	if (!RegistryOn() || !image) return;
	ImageEntry e;
	e.width   = info.extent.width;
	e.height  = info.extent.height;
	e.depth   = info.extent.depth;
	e.levels  = info.mipLevels;
	e.layers  = info.arrayLayers;
	e.format  = info.format;
	e.type    = info.imageType;
	e.samples = static_cast<uint32_t>(info.samples);
	std::scoped_lock lock(g_mutex);
	g_images[Key(image)] = e;
}
void ForgetImage(vk::Image image) noexcept {
	if (!RegistryOn() || !image) return;
	std::scoped_lock lock(g_mutex);
	g_images.erase(Key(image));
}

const vk::BufferImageCopy* BufferImage(bool to_image, vk::Buffer buffer, vk::Image image,
                                       uint32_t& count, const vk::BufferImageCopy* regions,
                                       std::vector<vk::BufferImageCopy>& storage,
                                       const char*                       via) noexcept {
	ImageEntry entry;
	if (!Enabled() || count == 0 || regions == nullptr || !FindImage(image, entry)) return regions;
	const uint64_t buffer_size = BufferSize(buffer);
	const bool     fix         = Mode() == 2;
	bool           changed     = false;
	storage.clear();
	for (uint32_t i = 0; i < count; i++) {
		const auto& vr = regions[i];
		Region      r;
		r.buffer_offset = vr.bufferOffset;
		r.row_length    = vr.bufferRowLength;
		r.image_height  = vr.bufferImageHeight;
		r.aspect_bits   = static_cast<uint32_t>(vr.imageSubresource.aspectMask);
		r.level         = vr.imageSubresource.mipLevel;
		r.base_layer    = vr.imageSubresource.baseArrayLayer;
		r.layer_count   = vr.imageSubresource.layerCount;
		r.x = vr.imageOffset.x, r.y = vr.imageOffset.y, r.z = vr.imageOffset.z;
		r.w = vr.imageExtent.width, r.h = vr.imageExtent.height, r.d = vr.imageExtent.depth;
		const auto img =
		    ToLogic(entry, r.aspect_bits & (AspectColor | AspectDepth | AspectStencil));
		g_checked.fetch_add(1, std::memory_order_relaxed);
		const auto v       = CheckBufferImage(r, buffer_size, img);
		auto       kept    = vr;
		bool       clamped = false;
		if (v == Violation::ImageOutside && fix) {
			Region c = r;
			if (ClampToLevel(c, buffer_size, img)) {
				kept.imageExtent = vk::Extent3D {c.w, c.h, c.d};
				g_fixed.fetch_add(1, std::memory_order_relaxed);
				changed = true;
				clamped = true;
			}
		}
		if (v != Violation::None && ShouldPrint(v)) {
			std::printf(
			    "CopyGuard[%s]: %s %s region %u/%u: buffer 0x%" PRIx64 " size %" PRIu64
			    " offset %" PRIu64 " row %u height %u -> footprint end %" PRIu64
			    " | image 0x%" PRIx64 " vk%u %ux%ux%u levels %u "
			    "layers %u: aspect 0x%x level %u layers %u+%u offset %d,%d,%d extent %ux%ux%u%s\n",
			    via, ViolationName(v), to_image ? "buffer->image" : "image->buffer", i, count,
			    Key(buffer), buffer_size, r.buffer_offset, r.row_length, r.image_height,
			    BufferEnd(r, img), Key(image), static_cast<uint32_t>(entry.format), entry.width,
			    entry.height, entry.depth, entry.levels, entry.layers, r.aspect_bits, r.level,
			    r.base_layer, r.layer_count, r.x, r.y, r.z, r.w, r.h, r.d,
			    v == Violation::BufferOverrun && fix ? " (dropped)"
			    : clamped                            ? " (clamped to the level)"
			                                         : "");
			Backtrace();
		}
		if (fix && v == Violation::BufferOverrun) {
			g_dropped.fetch_add(1, std::memory_order_relaxed);
			changed = true;
			continue;
		}
		storage.push_back(kept);
	}
	PrintTotals();
	if (!changed) return regions;
	count = static_cast<uint32_t>(storage.size());
	return storage.data();
}

const vk::BufferCopy* BufferCopy(vk::Buffer source, vk::Buffer destination, uint32_t& count,
                                 const vk::BufferCopy*        regions,
                                 std::vector<vk::BufferCopy>& storage, const char* via) noexcept {
	if (!Enabled() || count == 0 || regions == nullptr) return regions;
	const uint64_t src_size = BufferSize(source);
	const uint64_t dst_size = BufferSize(destination);
	if (src_size == 0 && dst_size == 0) return regions;
	const bool fix     = Mode() == 2;
	bool       changed = false;
	storage.clear();
	for (uint32_t i = 0; i < count; i++) {
		const auto& r = regions[i];
		g_checked.fetch_add(1, std::memory_order_relaxed);
		const auto v = CheckBufferCopy(r.srcOffset, r.dstOffset, r.size, src_size, dst_size);
		if (v != Violation::None && ShouldPrint(v)) {
			std::printf("CopyGuard[%s]: %s buffer->buffer region %u/%u: source 0x%" PRIx64
			            " size %" PRIu64 " offset %" PRIu64 " | destination 0x%" PRIx64
			            " size %" PRIu64 " offset %" PRIu64 " | bytes %" PRIu64 "%s\n",
			            via, ViolationName(v), i, count, Key(source), src_size, r.srcOffset,
			            Key(destination), dst_size, r.dstOffset, r.size, fix ? " (dropped)" : "");
			Backtrace();
		}
		if (fix && v != Violation::None) {
			g_dropped.fetch_add(1, std::memory_order_relaxed);
			changed = true;
			continue;
		}
		storage.push_back(r);
	}
	PrintTotals();
	if (!changed) return regions;
	count = static_cast<uint32_t>(storage.size());
	return storage.data();
}

namespace {
PFN_vkCreateBuffer         g_real_create_buffer  = nullptr;
PFN_vkDestroyBuffer        g_real_destroy_buffer = nullptr;
PFN_vkCreateImage          g_real_create_image   = nullptr;
PFN_vkDestroyImage         g_real_destroy_image  = nullptr;
PFN_vkCmdCopyBuffer        g_real_copy_buffer    = nullptr;
PFN_vkCmdCopyBufferToImage g_real_buffer_image   = nullptr;
PFN_vkCmdCopyImageToBuffer g_real_image_buffer   = nullptr;
PFN_vkCmdCopyImage         g_real_copy_image     = nullptr;

VKAPI_ATTR VkResult VKAPI_CALL HookCreateBuffer(VkDevice device, const VkBufferCreateInfo* info,
                                                const VkAllocationCallbacks* allocator,
                                                VkBuffer*                    buffer) {
	const VkResult result = g_real_create_buffer(device, info, allocator, buffer);
	if (result == VK_SUCCESS && info != nullptr && buffer != nullptr)
		NoteBuffer(vk::Buffer(*buffer), info->size);
	return result;
}
VKAPI_ATTR void VKAPI_CALL HookDestroyBuffer(VkDevice device, VkBuffer buffer,
                                             const VkAllocationCallbacks* allocator) {
	ForgetBuffer(vk::Buffer(buffer));
	g_real_destroy_buffer(device, buffer, allocator);
}
VKAPI_ATTR VkResult VKAPI_CALL HookCreateImage(VkDevice device, const VkImageCreateInfo* info,
                                               const VkAllocationCallbacks* allocator,
                                               VkImage*                     image) {
	const VkResult result = g_real_create_image(device, info, allocator, image);
	if (result == VK_SUCCESS && info != nullptr && image != nullptr) {
		NoteImage(vk::Image(*image), *reinterpret_cast<const vk::ImageCreateInfo*>(info));
	}
	return result;
}
VKAPI_ATTR void VKAPI_CALL HookDestroyImage(VkDevice device, VkImage image,
                                            const VkAllocationCallbacks* allocator) {
	ForgetImage(vk::Image(image));
	g_real_destroy_image(device, image, allocator);
}
VKAPI_ATTR void VKAPI_CALL HookCopyBuffer(VkCommandBuffer command, VkBuffer source,
                                          VkBuffer destination, uint32_t count,
                                          const VkBufferCopy* regions) {
	std::vector<vk::BufferCopy> storage;
	const auto* kept = BufferCopy(vk::Buffer(source), vk::Buffer(destination), count,
	                              reinterpret_cast<const vk::BufferCopy*>(regions), storage, "vk");
	if (count == 0) return;
	g_real_copy_buffer(command, source, destination, count,
	                   reinterpret_cast<const VkBufferCopy*>(kept));
}
VKAPI_ATTR void VKAPI_CALL HookCopyBufferToImage(VkCommandBuffer command, VkBuffer source,
                                                 VkImage destination, VkImageLayout layout,
                                                 uint32_t count, const VkBufferImageCopy* regions) {
	std::vector<vk::BufferImageCopy> storage;
	const auto*                      kept =
	    BufferImage(true, vk::Buffer(source), vk::Image(destination), count,
	                reinterpret_cast<const vk::BufferImageCopy*>(regions), storage, "vk");
	if (count == 0) return;
	g_real_buffer_image(command, source, destination, layout, count,
	                    reinterpret_cast<const VkBufferImageCopy*>(kept));
}
VKAPI_ATTR void VKAPI_CALL HookCopyImageToBuffer(VkCommandBuffer command, VkImage source,
                                                 VkImageLayout layout, VkBuffer destination,
                                                 uint32_t count, const VkBufferImageCopy* regions) {
	std::vector<vk::BufferImageCopy> storage;
	const auto*                      kept =
	    BufferImage(false, vk::Buffer(destination), vk::Image(source), count,
	                reinterpret_cast<const vk::BufferImageCopy*>(regions), storage, "vk");
	if (count == 0) return;
	g_real_image_buffer(command, source, layout, destination, count,
	                    reinterpret_cast<const VkBufferImageCopy*>(kept));
}
VKAPI_ATTR void VKAPI_CALL HookCopyImage(VkCommandBuffer command, VkImage source,
                                         VkImageLayout source_layout, VkImage destination,
                                         VkImageLayout destination_layout, uint32_t count,
                                         const VkImageCopy* regions) {
	std::vector<VkImageCopy> storage;
	const auto*              kept = ImageCopies(source, destination, count, regions, storage);
	if (count == 0) return;
	g_real_copy_image(command, source, source_layout, destination, destination_layout, count, kept);
}
} // namespace

void InstallHooks() noexcept {
	if (!RegistryOn()) return;
	static std::once_flag once;
	std::call_once(once, [] {
		auto&      d    = VULKAN_HPP_DEFAULT_DISPATCHER;
		const auto swap = [](auto& slot, auto& real, auto hook) {
			if (slot != nullptr) {
				real = slot;
				slot = hook;
			}
		};
		// A hook whose real entry is missing would call null: install the image-copy pieces only
		// together.
		const bool image_copy = d.vkCreateImage != nullptr && d.vkDestroyImage != nullptr &&
		                        d.vkCmdCopyImage != nullptr;
		if (image_copy) {
			swap(d.vkCreateImage, g_real_create_image, &HookCreateImage);
			swap(d.vkDestroyImage, g_real_destroy_image, &HookDestroyImage);
			swap(d.vkCmdCopyImage, g_real_copy_image, &HookCopyImage);
		}
		if (Enabled()) {
			swap(d.vkCreateBuffer, g_real_create_buffer, &HookCreateBuffer);
			swap(d.vkDestroyBuffer, g_real_destroy_buffer, &HookDestroyBuffer);
			swap(d.vkCmdCopyBuffer, g_real_copy_buffer, &HookCopyBuffer);
			swap(d.vkCmdCopyBufferToImage, g_real_buffer_image, &HookCopyBufferToImage);
			swap(d.vkCmdCopyImageToBuffer, g_real_image_buffer, &HookCopyImageToBuffer);
		}
		std::printf("Kyty copy guard: dispatcher hooks installed (%s%s)\n",
		            image_copy ? "vkCreate/DestroyImage, vkCmdCopyImage"
		                       : "NO image-copy hooks: an entry is missing",
		            Enabled() ? ", vkCreate/DestroyBuffer, vkCmdCopyBuffer, "
		                        "vkCmdCopyBufferToImage, vkCmdCopyImageToBuffer"
		                      : "");
		std::fflush(stdout);
	});
}

} // namespace Libs::Graphics::CopyGuard
