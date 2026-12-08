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
		const int   m = v == nullptr || v[0] == '\0' ? 0 : std::strcmp(v, "2") == 0 || std::strcmp(v, "fix") == 0 ? 2
		                                                 : std::strcmp(v, "0") == 0                             ? 0
		                                                                                                        : 1;
		if (m != 0) {
			std::printf("Kyty copy guard (KYTY_COPY_GUARD=%s): transfer regions checked against their buffers and "
			            "images (%s)\n",
			            v, m == 2 ? "fix: overrunning regions dropped, extents clamped to the mip" : "report only");
			std::fflush(stdout);
		}
		return m;
	}();
	return mode;
}

namespace {

struct ImageEntry {
	uint32_t   width = 1, height = 1, depth = 1, levels = 1, layers = 1;
	vk::Format format = vk::Format::eUndefined;
};

std::mutex                                  g_mutex;
std::unordered_map<uint64_t, uint64_t>      g_buffers; // VkBuffer -> size
std::unordered_map<uint64_t, ImageEntry>    g_images;  // VkImage -> create info
std::array<std::atomic<uint64_t>, 6>        g_counts {};
std::atomic<uint64_t>                       g_checked {0}, g_fixed {0}, g_dropped {0};
std::atomic<int64_t>                        g_last_print_ns {0};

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
	return f == vk::Format::eD16UnormS8Uint || f == vk::Format::eD24UnormS8Uint || f == vk::Format::eD32SfloatS8Uint;
}

// The copied aspect's texel block in buffer memory (Vulkan: depth of D24S8 = 4 bytes, stencil = 1 byte).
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
		img.block_bytes = e.format == vk::Format::eD16Unorm || e.format == vk::Format::eD16UnormS8Uint ? 2u : 4u;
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
	const auto now = std::chrono::duration_cast<std::chrono::nanoseconds>(
	                     std::chrono::steady_clock::now().time_since_epoch())
	                     .count();
	auto last = g_last_print_ns.load(std::memory_order_relaxed);
	if (now - last < 10'000'000'000ll || !g_last_print_ns.compare_exchange_strong(last, now)) return;
	std::printf("CopyGuard 10s: checked %" PRIu64 " regions | buffer-overrun %" PRIu64 " image-outside %" PRIu64
	            " aspect-mask %" PRIu64 " source-overrun %" PRIu64 " target-overrun %" PRIu64 " | fixed %" PRIu64
	            " dropped %" PRIu64 "\n",
	            g_checked.load(), g_counts[1].load(), g_counts[2].load(), g_counts[3].load(), g_counts[4].load(),
	            g_counts[5].load(), g_fixed.load(), g_dropped.load());
	std::fflush(stdout);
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
	if (!Enabled() || !image) return;
	ImageEntry e;
	e.width  = info.extent.width;
	e.height = info.extent.height;
	e.depth  = info.extent.depth;
	e.levels = info.mipLevels;
	e.layers = info.arrayLayers;
	e.format = info.format;
	std::scoped_lock lock(g_mutex);
	g_images[Key(image)] = e;
}
void ForgetImage(vk::Image image) noexcept {
	if (!Enabled() || !image) return;
	std::scoped_lock lock(g_mutex);
	g_images.erase(Key(image));
}

const vk::BufferImageCopy* BufferImage(bool to_image, vk::Buffer buffer, vk::Image image, uint32_t& count,
                                       const vk::BufferImageCopy* regions, std::vector<vk::BufferImageCopy>& storage,
                                       const char* via) noexcept {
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
		const auto img = ToLogic(entry, r.aspect_bits & (AspectColor | AspectDepth | AspectStencil));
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
			std::printf("CopyGuard[%s]: %s %s region %u/%u: buffer 0x%" PRIx64 " size %" PRIu64 " offset %" PRIu64
			            " row %u height %u -> footprint end %" PRIu64 " | image 0x%" PRIx64 " vk%u %ux%ux%u levels %u "
			            "layers %u: aspect 0x%x level %u layers %u+%u offset %d,%d,%d extent %ux%ux%u%s\n",
			            via, ViolationName(v), to_image ? "buffer->image" : "image->buffer", i, count, Key(buffer),
			            buffer_size, r.buffer_offset, r.row_length, r.image_height, BufferEnd(r, img), Key(image),
			            static_cast<uint32_t>(entry.format), entry.width, entry.height, entry.depth, entry.levels,
			            entry.layers, r.aspect_bits, r.level, r.base_layer, r.layer_count, r.x, r.y, r.z, r.w, r.h,
			            r.d, v == Violation::BufferOverrun && fix ? " (dropped)" : clamped ? " (clamped to the level)" : "");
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
                                 const vk::BufferCopy* regions, std::vector<vk::BufferCopy>& storage,
                                 const char* via) noexcept {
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
			std::printf("CopyGuard[%s]: %s buffer->buffer region %u/%u: source 0x%" PRIx64 " size %" PRIu64
			            " offset %" PRIu64 " | destination 0x%" PRIx64 " size %" PRIu64 " offset %" PRIu64
			            " | bytes %" PRIu64 "%s\n",
			            via, ViolationName(v), i, count, Key(source), src_size, r.srcOffset, Key(destination), dst_size,
			            r.dstOffset, r.size, fix ? " (dropped)" : "");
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

VKAPI_ATTR VkResult VKAPI_CALL HookCreateBuffer(VkDevice device, const VkBufferCreateInfo* info,
                                                const VkAllocationCallbacks* allocator, VkBuffer* buffer) {
	const VkResult result = g_real_create_buffer(device, info, allocator, buffer);
	if (result == VK_SUCCESS && info != nullptr && buffer != nullptr) NoteBuffer(vk::Buffer(*buffer), info->size);
	return result;
}
VKAPI_ATTR void VKAPI_CALL HookDestroyBuffer(VkDevice device, VkBuffer buffer, const VkAllocationCallbacks* allocator) {
	ForgetBuffer(vk::Buffer(buffer));
	g_real_destroy_buffer(device, buffer, allocator);
}
VKAPI_ATTR VkResult VKAPI_CALL HookCreateImage(VkDevice device, const VkImageCreateInfo* info,
                                               const VkAllocationCallbacks* allocator, VkImage* image) {
	const VkResult result = g_real_create_image(device, info, allocator, image);
	if (result == VK_SUCCESS && info != nullptr && image != nullptr) {
		NoteImage(vk::Image(*image), *reinterpret_cast<const vk::ImageCreateInfo*>(info));
	}
	return result;
}
VKAPI_ATTR void VKAPI_CALL HookDestroyImage(VkDevice device, VkImage image, const VkAllocationCallbacks* allocator) {
	ForgetImage(vk::Image(image));
	g_real_destroy_image(device, image, allocator);
}
VKAPI_ATTR void VKAPI_CALL HookCopyBuffer(VkCommandBuffer command, VkBuffer source, VkBuffer destination,
                                          uint32_t count, const VkBufferCopy* regions) {
	std::vector<vk::BufferCopy> storage;
	const auto* kept = BufferCopy(vk::Buffer(source), vk::Buffer(destination), count,
	                              reinterpret_cast<const vk::BufferCopy*>(regions), storage, "vk");
	if (count == 0) return;
	g_real_copy_buffer(command, source, destination, count, reinterpret_cast<const VkBufferCopy*>(kept));
}
VKAPI_ATTR void VKAPI_CALL HookCopyBufferToImage(VkCommandBuffer command, VkBuffer source, VkImage destination,
                                                 VkImageLayout layout, uint32_t count, const VkBufferImageCopy* regions) {
	std::vector<vk::BufferImageCopy> storage;
	const auto* kept = BufferImage(true, vk::Buffer(source), vk::Image(destination), count,
	                               reinterpret_cast<const vk::BufferImageCopy*>(regions), storage, "vk");
	if (count == 0) return;
	g_real_buffer_image(command, source, destination, layout, count, reinterpret_cast<const VkBufferImageCopy*>(kept));
}
VKAPI_ATTR void VKAPI_CALL HookCopyImageToBuffer(VkCommandBuffer command, VkImage source, VkImageLayout layout,
                                                 VkBuffer destination, uint32_t count, const VkBufferImageCopy* regions) {
	std::vector<vk::BufferImageCopy> storage;
	const auto* kept = BufferImage(false, vk::Buffer(destination), vk::Image(source), count,
	                               reinterpret_cast<const vk::BufferImageCopy*>(regions), storage, "vk");
	if (count == 0) return;
	g_real_image_buffer(command, source, layout, destination, count, reinterpret_cast<const VkBufferImageCopy*>(kept));
}
} // namespace

void InstallHooks() noexcept {
	if (!Enabled()) return;
	static std::once_flag once;
	std::call_once(once, [] {
		auto&      d    = VULKAN_HPP_DEFAULT_DISPATCHER;
		const auto swap = [](auto& slot, auto& real, auto hook) {
			if (slot != nullptr) {
				real = slot;
				slot = hook;
			}
		};
		swap(d.vkCreateBuffer, g_real_create_buffer, &HookCreateBuffer);
		swap(d.vkDestroyBuffer, g_real_destroy_buffer, &HookDestroyBuffer);
		swap(d.vkCreateImage, g_real_create_image, &HookCreateImage);
		swap(d.vkDestroyImage, g_real_destroy_image, &HookDestroyImage);
		swap(d.vkCmdCopyBuffer, g_real_copy_buffer, &HookCopyBuffer);
		swap(d.vkCmdCopyBufferToImage, g_real_buffer_image, &HookCopyBufferToImage);
		swap(d.vkCmdCopyImageToBuffer, g_real_image_buffer, &HookCopyImageToBuffer);
		std::printf("Kyty copy guard: dispatcher hooks installed (vkCreate/DestroyBuffer, vkCreate/DestroyImage, "
		            "vkCmdCopyBuffer, vkCmdCopyBufferToImage, vkCmdCopyImageToBuffer)\n");
		std::fflush(stdout);
	});
}

} // namespace Libs::Graphics::CopyGuard
