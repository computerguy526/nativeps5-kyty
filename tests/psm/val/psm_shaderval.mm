// psm_shaderval: one Kyty SPIR-V module, two ways to run it, the same inputs, every output compared.
//   R (reference) = the Vulkan driver in VK_DRIVER_FILES (the shipped stack's), P = graphics/psm's MSL.
//   psm_shaderval [options] module.spv...
//     --profiles unit,signed,hdr,ints,edge,oob   --seeds N   --flags 700,0,100 (hex ShaderFlags sets)
//     --math 0|1|2 (P's MTLMathMode)   --capture-vs file.spv (the pixel test's vertex shader)
//     --out FILE (JSON lines, appended)   --dump N (first N differences)   --no-bda
// Outputs: pixel = the colour targets (RGBA32Float) + depth, vertex = position and parameters (stored
// to a buffer by a rewrite both sides get), compute = buffers, storage images, the BDA page.
// Built and run by work/psmetal/shaderval.sh on a build machine. Local shader dumps only.
#include "graphics/psm/psm_spirv.h"
#include "shader_inputs.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <vulkan/vulkan.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <sys/mman.h>

using namespace Libs::Graphics;
using namespace val;

namespace {

constexpr uint32_t Size           = 32; // render target
constexpr uint32_t CaptureBinding = 57; // unused by the recompiler's output here
constexpr uint32_t PageTableBytes = 512u << 20u;
constexpr uint32_t ClearBits      = 0x42f6e979u; // what a pixel nobody wrote reads
const uint32_t     Groups[3]      = {2, 2, 1};

// ---- GPU safety: one hang takes every other GPU job on the machine down with it.
//  - val::LimitLoops: one iteration budget per invocation, in the module both sides run
//  - every case starts with a probe (a 4x4 pixel / one group / three vertices run); slow = refused
//  - a command buffer that is not done after CbTimeoutMs, or fails, ends the process at once
//    (exit 5 timeout / 4 error); the module under test stays in --inflight for the skip list
//  - buffers are padded: reads psm does not check (up to 64 KiB) stay inside the allocation
constexpr uint32_t CbTimeoutMs = 3000, ProbeMs = 150;
constexpr size_t   PadBytes    = 131072;
constexpr uint32_t LoopBudget  = 256;

uint32_t g_probe_size = 4; // --probe-size (with --probe-only: how the time grows, to find what hangs)
bool     g_probe_times = false;
uint32_t g_instances   = 1; // a vertex shader's draw: this many instances of the same vertices

[[noreturn]] void Stop(int code, const std::string& why) {
	std::printf("{\"stop\":%d,\"why\":\"%s\"}\n", code, why.c_str());
	std::fflush(nullptr);
	_exit(code);
}

uint64_t NowMs() {
	return static_cast<uint64_t>(CFAbsoluteTimeGetCurrent() * 1000.0);
}

// The output words of one run, in a fixed order.
struct Output {
	std::string           name;
	bool                  floats = false;
	bool                  ignore = false;
	std::vector<uint32_t> words;
	const std::vector<uint32_t>* before = nullptr; // buffers: what they held
};
using Outputs = std::vector<Output>;

// ---- R: Vulkan ---------------------------------------------------------------------------------

#define VK(x)                                                                                        \
	do {                                                                                             \
		const VkResult vr_ = (x);                                                                    \
		if (vr_ != VK_SUCCESS) {                                                                     \
			error = std::string(#x).substr(0, 40) + " = " + std::to_string(int(vr_));                \
			return false;                                                                            \
		}                                                                                            \
	} while (0)

struct Vk {
	VkInstance       instance {};
	VkPhysicalDevice physical {};
	VkDevice         dev {};
	VkQueue          queue {};
	VkCommandPool    pool {};
	std::string      error;
	struct Buf {
		VkBuffer       b {};
		VkDeviceMemory m {};
		void*          p = nullptr;
		VkDeviceSize   size = 0, address = 0;
	};
	struct Img {
		VkImage        i {};
		VkDeviceMemory m {};
		VkImageView    v {};
	};
	Buf table, fault, page;
	bool table_ready = false;

	bool Init() {
		VkApplicationInfo app {VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "shaderval", 1, nullptr, 0, VK_API_VERSION_1_3};
		const char*          ie[] = {"VK_KHR_portability_enumeration"};
		VkInstanceCreateInfo ii {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR, &app, 0, nullptr, 1, ie};
		VK(vkCreateInstance(&ii, nullptr, &instance));
		uint32_t n = 1;
		if (vkEnumeratePhysicalDevices(instance, &n, &physical) < 0 || n == 0) {
			error = "no physical device";
			return false;
		}
		VkPhysicalDeviceVulkan13Features      f13 {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
		VkPhysicalDeviceVulkan12Features      f12 {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
		VkPhysicalDeviceVulkan11Features      f11 {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
		VkPhysicalDeviceFeatures2             f {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
		VkPhysicalDeviceRobustness2FeaturesEXT r2 {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT};
		VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR ba {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR};
		f13.pNext = &r2;
		r2.pNext  = &ba;
		vkGetPhysicalDeviceFeatures2(physical, &f);
		uint32_t en = 0;
		vkEnumerateDeviceExtensionProperties(physical, nullptr, &en, nullptr);
		std::vector<VkExtensionProperties> have(en);
		vkEnumerateDeviceExtensionProperties(physical, nullptr, &en, have.data());
		const char* wanted[] = {"VK_KHR_portability_subset", "VK_KHR_shader_float_controls2", "VK_KHR_shader_subgroup_extended_types",
		                        "VK_EXT_subgroup_size_control", "VK_KHR_compute_shader_derivatives", "VK_KHR_fragment_shader_barycentric",
		                        "VK_EXT_robustness2"};
		std::vector<const char*> enabled;
		for (auto* x: wanted) for (auto& h: have) if (std::strcmp(x, h.extensionName) == 0) enabled.push_back(x);
		float                   prio = 1;
		VkDeviceQueueCreateInfo qi {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, 0, 1, &prio};
		VkDeviceCreateInfo      di {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f, 0, 1, &qi, 0, nullptr, uint32_t(enabled.size()), enabled.data(), nullptr};
		VK(vkCreateDevice(physical, &di, nullptr, &dev));
		vkGetDeviceQueue(dev, 0, 0, &queue);
		VkCommandPoolCreateInfo pi {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, 0};
		VK(vkCreateCommandPool(dev, &pi, nullptr, &pool));
		return true;
	}
	uint32_t Type(uint32_t bits, VkMemoryPropertyFlags want) {
		VkPhysicalDeviceMemoryProperties mp;
		vkGetPhysicalDeviceMemoryProperties(physical, &mp);
		for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
			if ((bits >> i & 1u) != 0 && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
		}
		return 0;
	}
	bool MakeBuf(Buf& b, VkDeviceSize size) {
		b.size = std::max<VkDeviceSize>(size, 16);
		VkBufferCreateInfo bi {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, b.size,
		                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
		                           VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT};
		VK(vkCreateBuffer(dev, &bi, nullptr, &b.b));
		VkMemoryRequirements mr;
		vkGetBufferMemoryRequirements(dev, b.b, &mr);
		VkMemoryAllocateFlagsInfo fi {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
		VkMemoryAllocateInfo ai {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &fi, mr.size,
		                         Type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
		VK(vkAllocateMemory(dev, &ai, nullptr, &b.m));
		VK(vkBindBufferMemory(dev, b.b, b.m, 0));
		VK(vkMapMemory(dev, b.m, 0, VK_WHOLE_SIZE, 0, &b.p));
		VkBufferDeviceAddressInfo da {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, b.b};
		b.address = vkGetBufferDeviceAddress(dev, &da);
		return true;
	}
	void Free(Buf& b) {
		vkDestroyBuffer(dev, b.b, nullptr);
		vkFreeMemory(dev, b.m, nullptr);
		b = {};
	}
	bool MakeImg(Img& x, VkImageType type, VkImageViewType view, VkFormat format, uint32_t w, uint32_t h, uint32_t d, uint32_t layers,
	             uint32_t mips, VkImageUsageFlags usage, VkImageAspectFlags aspect) {
		VkImageCreateInfo ci {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
		ci.imageType   = type;
		ci.format      = format;
		ci.extent      = {w, h, d};
		ci.mipLevels   = mips;
		ci.arrayLayers = layers;
		ci.samples     = VK_SAMPLE_COUNT_1_BIT;
		ci.usage       = usage;
		VK(vkCreateImage(dev, &ci, nullptr, &x.i));
		VkMemoryRequirements mr;
		vkGetImageMemoryRequirements(dev, x.i, &mr);
		VkMemoryAllocateInfo ai {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, Type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
		VK(vkAllocateMemory(dev, &ai, nullptr, &x.m));
		VK(vkBindImageMemory(dev, x.i, x.m, 0));
		VkImageViewCreateInfo vi {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
		vi.image            = x.i;
		vi.viewType         = view;
		vi.format           = format;
		vi.subresourceRange = {aspect, 0, mips, 0, layers};
		VK(vkCreateImageView(dev, &vi, nullptr, &x.v));
		return true;
	}
	void Free(Img& x) {
		vkDestroyImageView(dev, x.v, nullptr);
		vkDestroyImage(dev, x.i, nullptr);
		vkFreeMemory(dev, x.m, nullptr);
		x = {};
	}
};

// One module on R.
struct RefProgram {
	Vk&                   vk;
	const Iface&          f;
	std::string           error;
	VkDescriptorSetLayout set_layout {};
	VkPipelineLayout      layout {};
	VkPipeline            pipeline {};
	VkDescriptorPool      pool {};
	VkShaderStageFlags    stage = 0;
	uint32_t              color_count = 0, stride = 0;
	bool                  compute = false, with_depth = false;

	RefProgram(Vk& v, const Iface& i): vk(v), f(i) {}
	double ms = 0; // the last run, submit to fence
	bool Module(const std::vector<uint32_t>& w, VkShaderModule& m) {
		VkShaderModuleCreateInfo mi {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, w.size() * 4, w.data()};
		VK(vkCreateShaderModule(vk.dev, &mi, nullptr, &m));
		return true;
	}
	bool Build(const std::vector<uint32_t>& w, const std::vector<uint32_t>& pass_vertex, uint32_t capture_stride) {
		stride  = capture_stride;
		compute = f.model == 5;
		stage   = f.model == 0 ? VK_SHADER_STAGE_VERTEX_BIT : f.model == 4 ? VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_COMPUTE_BIT;
		std::vector<VkDescriptorSetLayoutBinding> b;
		std::map<VkDescriptorType, uint32_t>      n;
		for (const auto& x: f.bindings) {
			const auto t = x.res == Res::Ssbo ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : x.res == Res::Sampler ? VK_DESCRIPTOR_TYPE_SAMPLER
			               : x.res == Res::Storage ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
			b.push_back({x.binding, t, std::max(x.count, 1u), stage, nullptr});
			n[t] += std::max(x.count, 1u);
		}
		if (stride != 0) {
			b.push_back({CaptureBinding, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, stage, nullptr});
			n[VK_DESCRIPTOR_TYPE_STORAGE_BUFFER]++;
		}
		VkDescriptorSetLayoutCreateInfo li {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, uint32_t(b.size()), b.data()};
		VK(vkCreateDescriptorSetLayout(vk.dev, &li, nullptr, &set_layout));
		VkPushConstantRange        range {stage, 0, 128};
		VkPipelineLayoutCreateInfo pl {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &set_layout, 1, &range};
		VK(vkCreatePipelineLayout(vk.dev, &pl, nullptr, &layout));
		std::vector<VkDescriptorPoolSize> ps;
		for (auto& [t, c]: n) ps.push_back({t, c * 4});
		if (ps.empty()) ps.push_back({VK_DESCRIPTOR_TYPE_SAMPLER, 1});
		VkDescriptorPoolCreateInfo dp {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 4, uint32_t(ps.size()), ps.data()};
		VK(vkCreateDescriptorPool(vk.dev, &dp, nullptr, &pool));
		VkShaderModule m {}, partner {};
		if (!Module(w, m)) return false;
		if (compute) {
			VkComputePipelineCreateInfo ci {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
			ci.stage  = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, m, "main", nullptr};
			ci.layout = layout;
			VK(vkCreateComputePipelines(vk.dev, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline));
			return true;
		}
		const bool                      pixel = f.model == 4;
		VkPipelineShaderStageCreateInfo st[2];
		uint32_t                        sc = 0;
		if (pixel) {
			if (!Module(pass_vertex, partner)) return false;
			st[sc++] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, partner, "main", nullptr};
		}
		st[sc++] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VkShaderStageFlagBits(stage), m, "main", nullptr};
		std::vector<VkVertexInputAttributeDescription> va;
		const uint32_t vstride = pixel ? 16 * (1 + VaryingCount) : 16 * AttributeSlots;
		if (pixel) {
			for (uint32_t a = 0; a <= VaryingCount; a++) va.push_back({a, 0, VK_FORMAT_R32G32B32A32_SFLOAT, a * 16});
		} else {
			for (const auto& a: f.inputs) {
				va.push_back({a.location, 0, a.component == 0 ? VK_FORMAT_R32G32B32A32_SFLOAT : a.component == 1 ? VK_FORMAT_R32G32B32A32_UINT : VK_FORMAT_R32G32B32A32_SINT, a.location * 16});
			}
		}
		VkVertexInputBindingDescription      vb {0, vstride, VK_VERTEX_INPUT_RATE_VERTEX};
		VkPipelineVertexInputStateCreateInfo vi {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, va.empty() ? 0u : 1u, &vb, uint32_t(va.size()), va.data()};
		VkPipelineInputAssemblyStateCreateInfo ia {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
		VkViewport                           vpv {0, 0, float(Size), float(Size), 0, 1};
		VkRect2D                             sci {{0, 0}, {Size, Size}};
		VkPipelineViewportStateCreateInfo    vp {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, &vpv, 1, &sci};
		VkPipelineRasterizationStateCreateInfo rs {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
		rs.lineWidth               = 1;
		rs.frontFace               = VK_FRONT_FACE_COUNTER_CLOCKWISE;
		rs.rasterizerDiscardEnable = !pixel;
		VkPipelineMultisampleStateCreateInfo  ms {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
		VkPipelineDepthStencilStateCreateInfo ds {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
		with_depth         = pixel && (f.writes_depth || f.outputs.empty());
		ds.depthTestEnable = ds.depthWriteEnable = with_depth;
		ds.depthCompareOp  = VK_COMPARE_OP_ALWAYS;
		for (const auto& o: f.outputs) if (pixel) color_count = std::max(color_count, o.location + 1);
		std::vector<VkPipelineColorBlendAttachmentState> ba(color_count);
		std::vector<VkFormat>                            fm(color_count, VK_FORMAT_UNDEFINED);
		for (auto& x: ba) x.colorWriteMask = 15;
		if (pixel) for (const auto& o: f.outputs) fm[o.location] = VK_FORMAT_R32G32B32A32_SFLOAT;
		VkPipelineColorBlendStateCreateInfo cb {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, 0, VK_LOGIC_OP_COPY, color_count, ba.data()};
		VkPipelineRenderingCreateInfo       rc {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, nullptr, 0, color_count, fm.data(),
                                      with_depth ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_UNDEFINED, VK_FORMAT_UNDEFINED};
		VkGraphicsPipelineCreateInfo gi {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &rc, 0, sc, st};
		gi.pVertexInputState = &vi, gi.pInputAssemblyState = &ia, gi.pViewportState = &vp, gi.pRasterizationState = &rs;
		const VkDynamicState             dyn[] = {VK_DYNAMIC_STATE_SCISSOR};
		VkPipelineDynamicStateCreateInfo dy {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 1, dyn};
		gi.pDynamicState     = &dy;
		gi.pMultisampleState = &ms, gi.pDepthStencilState = &ds, gi.pColorBlendState = &cb, gi.layout = layout;
		VK(vkCreateGraphicsPipelines(vk.dev, VK_NULL_HANDLE, 1, &gi, nullptr, &pipeline));
		return true;
	}

	bool Run(const Inputs& in, Outputs& out, bool probe = false) {
		out.clear();
		error = vk.error;
		vk.error.clear();
		VK(vkResetDescriptorPool(vk.dev, pool, 0));
		VkDescriptorSet             set {};
		VkDescriptorSetAllocateInfo ai {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, pool, 1, &set_layout};
		VK(vkAllocateDescriptorSets(vk.dev, &ai, &set));
		std::map<Slot, Vk::Buf> bufs;
		std::map<Slot, Vk::Img> imgs;
		std::vector<VkSampler>  samplers;
		std::vector<Vk::Buf>    staging;
		Vk::Buf                 capture, vertices, readback;
		VkCommandBuffer             c {};
		VkCommandBufferAllocateInfo ca {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, vk.pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
		VK(vkAllocateCommandBuffers(vk.dev, &ca, &c));
		VkCommandBufferBeginInfo bi {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
		VK(vkBeginCommandBuffer(c, &bi));
		const auto barrier = [&](VkImage i, VkImageAspectFlags a, VkImageLayout from, VkImageLayout to) {
			VkImageMemoryBarrier b {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
			                        from, to, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, i, {a, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}};
			vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
		};
		const auto put = [&](VkDescriptorType t, uint32_t binding, uint32_t e, const VkDescriptorBufferInfo* b, const VkDescriptorImageInfo* i) {
			VkWriteDescriptorSet ws {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, binding, e, 1, t, i, b, nullptr};
			vkUpdateDescriptorSets(vk.dev, 1, &ws, 0, nullptr);
		};
		for (const auto& [slot, x]: in.buffers) {
			VkDescriptorBufferInfo info {};
			if (x.big) {
				if (!vk.table_ready) {
					if (!vk.MakeBuf(vk.table, PageTableBytes) || !vk.MakeBuf(vk.page, 65536)) return error = vk.error, false;
					auto* t = static_cast<uint64_t*>(vk.table.p);
					for (size_t k = 0; k < PageTableBytes / 8; k++) t[k] = vk.page.address;
					vk.table_ready = true;
				}
				std::memcpy(vk.page.p, in.bda_page.data(), 65536);
				info = {vk.table.b, 0, VK_WHOLE_SIZE};
			} else {
				auto& b = bufs[slot];
				if (!vk.MakeBuf(b, x.data.size() * 4)) return error = vk.error, false;
				std::memcpy(b.p, x.data.data(), x.data.size() * 4);
				info = {x.range == 0 ? VK_NULL_HANDLE : b.b, 0, x.range == 0 ? VK_WHOLE_SIZE : VkDeviceSize(x.range)};
			}
			put(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, slot.first, slot.second, &info, nullptr);
		}
		if (stride != 0) {
			if (!vk.MakeBuf(capture, stride * 4)) return error = vk.error, false; // (stride: dwords of the capture)
			std::memset(capture.p, 0xee, capture.size);
			VkDescriptorBufferInfo info {capture.b, 0, VK_WHOLE_SIZE};
			put(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, CaptureBinding, 0, &info, nullptr);
		}
		for (const auto& [slot, t]: in.textures) {
			auto&      x      = imgs[slot];
			const auto format = t.storage ? VK_FORMAT_R32G32B32A32_SFLOAT : t.depth ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_R16G16B16A16_SFLOAT;
			const VkImageAspectFlags aspect = t.depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
			const auto view = t.dim == 2 ? VK_IMAGE_VIEW_TYPE_3D : t.arrayed ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
			if (!vk.MakeImg(x, t.dim == 2 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D, view, format, t.w, t.h, t.d, t.layers, t.mips,
			                (t.storage ? VK_IMAGE_USAGE_STORAGE_BIT : VK_IMAGE_USAGE_SAMPLED_BIT) | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, aspect)) return error = vk.error, false;
			barrier(x.i, aspect, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
			for (uint32_t m = 0; m < t.mips; m++) {
				staging.emplace_back();
				if (!vk.MakeBuf(staging.back(), t.levels[m].size())) return error = vk.error, false;
				std::memcpy(staging.back().p, t.levels[m].data(), t.levels[m].size());
				VkBufferImageCopy copy {0, 0, 0, {aspect, m, 0, t.layers}, {0, 0, 0}, {std::max(t.w >> m, 1u), std::max(t.h >> m, 1u), std::max(t.d >> m, 1u)}};
				vkCmdCopyBufferToImage(c, staging.back().b, x.i, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
			}
			barrier(x.i, aspect, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL);
			VkDescriptorImageInfo info {VK_NULL_HANDLE, x.v, VK_IMAGE_LAYOUT_GENERAL};
			put(t.storage ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, slot.first, slot.second, nullptr, &info);
		}
		for (const auto& [slot, s]: in.samplers) {
			VkSamplerCreateInfo si {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
			si.magFilter = si.minFilter = s.linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
			si.mipmapMode               = s.mip_linear ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
			si.addressModeU = si.addressModeV = si.addressModeW =
			    s.address == 0 ? VK_SAMPLER_ADDRESS_MODE_REPEAT : s.address == 1 ? VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
			si.maxLod        = VK_LOD_CLAMP_NONE;
			si.compareEnable = s.compare;
			si.compareOp     = s.compare ? VK_COMPARE_OP_LESS_OR_EQUAL : VK_COMPARE_OP_NEVER;
			VkSampler v {};
			VK(vkCreateSampler(vk.dev, &si, nullptr, &v));
			samplers.push_back(v);
			VkDescriptorImageInfo info {v, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
			put(VK_DESCRIPTOR_TYPE_SAMPLER, slot.first, slot.second, nullptr, &info);
		}
		VkMemoryBarrier mb {VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
		const auto      full = [&] { vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr); };
		full();
		const auto bind = compute ? VK_PIPELINE_BIND_POINT_COMPUTE : VK_PIPELINE_BIND_POINT_GRAPHICS;
		vkCmdBindPipeline(c, bind, pipeline);
		vkCmdBindDescriptorSets(c, bind, layout, 0, 1, &set, 0, nullptr);
		vkCmdPushConstants(c, layout, stage, 0, 128, in.push);
		std::vector<Vk::Img> colors(color_count);
		Vk::Img              depth;
		if (compute) {
			if (probe) vkCmdDispatch(c, 1, 1, 1);
			else vkCmdDispatch(c, Groups[0], Groups[1], Groups[2]);
		} else {
			if (!vk.MakeBuf(vertices, in.vertices.size() * 4)) return error = vk.error, false;
			std::memcpy(vertices.p, in.vertices.data(), in.vertices.size() * 4);
			std::vector<VkRenderingAttachmentInfo> at(color_count);
			float                                  clear;
			std::memcpy(&clear, &ClearBits, 4);
			for (uint32_t k = 0; k < color_count; k++) at[k] = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
			for (const auto& o: f.outputs) {
				if (f.model != 4) break;
				auto& x = colors[o.location];
				if (!vk.MakeImg(x, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R32G32B32A32_SFLOAT, Size, Size, 1, 1, 1,
				                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT)) return error = vk.error, false;
				barrier(x.i, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
				at[o.location].imageView   = x.v;
				at[o.location].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
				at[o.location].loadOp      = VK_ATTACHMENT_LOAD_OP_CLEAR;
				at[o.location].storeOp     = VK_ATTACHMENT_STORE_OP_STORE;
				for (auto& q: at[o.location].clearValue.color.float32) q = clear;
			}
			VkRenderingAttachmentInfo da {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
			if (with_depth) {
				if (!vk.MakeImg(depth, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_D32_SFLOAT, Size, Size, 1, 1, 1,
				                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_DEPTH_BIT)) return error = vk.error, false;
				barrier(depth.i, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
				da.imageView = depth.v, da.imageLayout = VK_IMAGE_LAYOUT_GENERAL, da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
			}
			VkRenderingInfo ri {VK_STRUCTURE_TYPE_RENDERING_INFO};
			ri.renderArea = {{0, 0}, {Size, Size}}, ri.layerCount = 1, ri.colorAttachmentCount = color_count, ri.pColorAttachments = at.data();
			ri.pDepthAttachment = with_depth ? &da : nullptr;
			vkCmdBeginRendering(c, &ri);
			VkDeviceSize zero = 0;
			vkCmdBindVertexBuffers(c, 0, 1, &vertices.b, &zero);
			VkRect2D sci {{0, 0}, {probe ? g_probe_size : Size, probe ? g_probe_size : Size}};
			vkCmdSetScissor(c, 0, 1, &sci);
			vkCmdDraw(c, f.model == 4 ? 6 : probe ? 3 : VertexCount, f.model == 4 || probe ? 1 : g_instances, 0, 0);
			vkCmdEndRendering(c);
		}
		full();
		// Read back.
		struct Back { std::string name; VkImage i; VkImageAspectFlags a; uint32_t w, h, d; VkDeviceSize at, bytes; };
		std::vector<Back> backs;
		VkDeviceSize      total = 0;
		const auto        want  = [&](const std::string& name, VkImage i, VkImageAspectFlags a, uint32_t w, uint32_t h, uint32_t d, uint32_t texel) {
            backs.push_back({name, i, a, w, h, d, total, VkDeviceSize(w) * h * d * texel});
            total += VkDeviceSize(w) * h * d * texel;
		};
		for (uint32_t k = 0; k < color_count; k++) if (colors[k].i != VK_NULL_HANDLE) want("mrt" + std::to_string(k), colors[k].i, VK_IMAGE_ASPECT_COLOR_BIT, Size, Size, 1, 16);
		if (depth.i != VK_NULL_HANDLE) want("depth", depth.i, VK_IMAGE_ASPECT_DEPTH_BIT, Size, Size, 1, 4);
		for (const auto& [slot, t]: in.textures) {
			if (t.storage) want("image" + std::to_string(slot.first) + "." + std::to_string(slot.second), imgs[slot].i, VK_IMAGE_ASPECT_COLOR_BIT, t.w, t.h, t.d, 16);
		}
		if (total != 0 && !vk.MakeBuf(readback, total)) return error = vk.error, false;
		for (const auto& b: backs) {
			VkBufferImageCopy copy {b.at, 0, 0, {b.a, 0, 0, 1}, {0, 0, 0}, {b.w, b.h, b.d}};
			vkCmdCopyImageToBuffer(c, b.i, VK_IMAGE_LAYOUT_GENERAL, readback.b, 1, &copy);
		}
		full();
		VK(vkEndCommandBuffer(c));
		VkSubmitInfo      si {VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0, nullptr, nullptr, 1, &c};
		VkFence           fence {};
		VkFenceCreateInfo fi {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
		VK(vkCreateFence(vk.dev, &fi, nullptr, &fence));
		const auto   t0 = NowMs();
		const double w0 = CFAbsoluteTimeGetCurrent();
		if (const auto r = vkQueueSubmit(vk.queue, 1, &si, fence); r != VK_SUCCESS) Stop(4, "R submit " + std::to_string(int(r)));
		if (const auto r = vkWaitForFences(vk.dev, 1, &fence, VK_TRUE, uint64_t(CbTimeoutMs) * 1000 * 1000); r != VK_SUCCESS) Stop(r == VK_TIMEOUT ? 5 : 4, "R wait " + std::to_string(int(r)));
		ms = (CFAbsoluteTimeGetCurrent() - w0) * 1000.0;
		if (g_probe_times) std::printf("   R %u x %u: %llu ms submit to fence\n", g_probe_size, g_probe_size, NowMs() - t0), std::fflush(stdout);
		if (probe && NowMs() - t0 > ProbeMs) return error = "R probe slow: " + std::to_string(NowMs() - t0) + " ms", false;
		const auto words = [](const void* p, size_t bytes) {
			std::vector<uint32_t> v(bytes / 4);
			std::memcpy(v.data(), p, v.size() * 4);
			return v;
		};
		for (const auto& b: backs) out.push_back({b.name, true, false, words(static_cast<uint8_t*>(readback.p) + b.at, b.bytes)});
		if (stride != 0) out.push_back({f.model != 0 ? "site" : "vertex", f.model == 0, false, words(capture.p, capture.size)});
		for (auto& [slot, b]: bufs) {
			if (f.written.contains(slot.first)) {
				const uint32_t kind = slot.first % 58u;
				out.push_back({"buf" + std::to_string(slot.first) + "." + std::to_string(slot.second), false, kind == 55 || kind == 52, words(b.p, kind == 52 ? 65536 : b.size), &in.buffers.at(slot).data});
			}
		}
		if (vk.table_ready && std::ranges::any_of(in.buffers, [](const auto& x) { return x.second.big; })) out.push_back({"bda", false, false, words(vk.page.p, 65536), &in.bda_page});
		vkDestroyFence(vk.dev, fence, nullptr);
		vkFreeCommandBuffers(vk.dev, vk.pool, 1, &c);
		for (auto& [s, b]: bufs) vk.Free(b);
		for (auto& [s, i]: imgs) vk.Free(i);
		for (auto& b: staging) vk.Free(b);
		for (auto& i: colors) if (i.i != VK_NULL_HANDLE) vk.Free(i);
		if (depth.i != VK_NULL_HANDLE) vk.Free(depth);
		for (auto s: samplers) vkDestroySampler(vk.dev, s, nullptr);
		if (capture.b != VK_NULL_HANDLE) vk.Free(capture);
		if (vertices.b != VK_NULL_HANDLE) vk.Free(vertices);
		if (readback.b != VK_NULL_HANDLE) vk.Free(readback);
		return true;
	}
};

// ---- P: Metal ----------------------------------------------------------------------------------

struct Mt {
	id<MTLDevice>       dev;
	id<MTLCommandQueue> queue;
	id<MTLBuffer>       table = nil, page = nil;
	NSUInteger          math  = 1;
	bool                precise = false; // --precise: Metal's precise sin, log2 ... (what is only noise?)
};

struct NewProgram {
	double                     ms = 0; // the last run, GPU
	bool                       timed = false;
	bool                       position = false; // timed: the position alone is read
	uint32_t                   layers = 1, order = 0; // timed, pixel
	bool                       early = false, no_discard = false, never = false; // timed, pixel: what the text is made to do
	std::string                sink; // timed: the pixel function
	Mt&                        mt;
	const Iface&               f;
	std::string                error, msl;
	Psm::ShaderReflection      refl;
	id<MTLComputePipelineState> cpso = nil;
	id<MTLRenderPipelineState>  rpso = nil;
	id<MTLDepthStencilState>    dss  = nil;
	uint32_t                    stride = 0;
	bool                        link   = false; // (flag bit 31) MslLink with the other stage's text
	Psm::LinkStats              linked;
	// Vertex, a pair: grids of small triangles on the screen; `sink` (set by SinkOf) reads what the pixel program reads.
	static constexpr uint32_t GridCells = 100, GridSide = 1024, GridDraws = 100;
	bool                      grid = false, keep_picture = false;

	NewProgram(Mt& m, const Iface& i): mt(m), f(i) {}
	// A pixel function that adds up the inputs a pixel program's text reads. "": it reads none.
	static std::string SinkOf(const std::string& ps) {
		const std::string open  = "struct main0_in\n{\n";
		const auto        start = ps.find(open);
		if (start == std::string::npos) return {};
		std::string members, sum;
		int         n = 0;
		size_t      pos = start + open.size();
		for (; ps.compare(pos, 2, "};") != 0;) {
			const auto end  = ps.find('\n', pos);
			const auto line = ps.substr(pos, end - pos);
			pos             = end + 1;
			if (line.find("[[user(locn") == std::string::npos || !line.starts_with("    float4 ")) continue;
			members += line + "\n";
			const auto name = line.substr(11, line.find(' ', 11) - 11);
			for (const char c: {'x', 'y', 'z', 'w'}) {
				const auto whole = "in." + name, one = whole + "." + c;
				bool       read = false;
				for (size_t at = 0; !read && (at = ps.find(whole, at)) != std::string::npos;) {
					at += whole.size();
					read = ps[at] != '.' && !std::isalnum(static_cast<unsigned char>(ps[at])) && ps[at] != '_';
					for (size_t q = at + 1; !read && ps[at] == '.' && std::isalpha(static_cast<unsigned char>(ps[q])); q++) read = ps[q] == c;
				}
				if (read) sum += std::string("    r.") + "xyzw"[n % 4] + " += " + one + " * " + std::to_string(1 + n / 4) + ".0;\n", n++;
			}
		}
		if (n == 0) return {};
		return "#include <metal_stdlib>\nusing namespace metal;\nstruct main0_out\n{\n    float4 c [[color(0)]];\n};\n\n" + open + members +
		       "};\n\nfragment main0_out main0(main0_in in [[stage_in]])\n{\n    main0_out out = {};\n    float4 r = float4(0.0);\n" + sum + "    out.c = r;\n    return out;\n}\n";
	}
	id<MTLFunction> Function(const std::string& text) {
		MTLCompileOptions* o = [MTLCompileOptions new];
		o.languageVersion    = MTLLanguageVersion3_2;
		o.mathMode           = static_cast<MTLMathMode>(mt.math);
		o.preserveInvariance = YES;
		if (mt.precise) o.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
		NSError*       e = nil;
		id<MTLLibrary> l = [mt.dev newLibraryWithSource:@(text.c_str()) options:o error:&e];
		if (l == nil) error = std::string("msl: ") + e.localizedDescription.UTF8String;
		return [l newFunctionWithName:@"main0"];
	}
	bool Convert(const std::vector<uint32_t>& w, uint32_t flags) {
		const auto stage = f.model == 0 ? ShaderType::Vertex : f.model == 4 ? ShaderType::Pixel : ShaderType::Compute;
		link             = flags >> 31u != 0;
		auto       r     = Psm::SpirvToMsl(w, stage, flags & 0x1fffffffu);
		position         = (flags >> 29u & 1u) != 0;
		if (!r.ok) return error = "convert: " + r.error, false;
		msl  = r.msl;
		if (timed && f.model == 0) {
			// Every instance reads the first one's data (a number the compiler doesn't know). Bit 30: the number of
			// the instance is the draw's, not the vertex's.
			const std::string id = "uint gl_InstanceIndex [[instance_id]]";
			const auto        at = msl.find(id), body = at == std::string::npos ? at : msl.find("\n{\n", at);
			if (body != std::string::npos) {
				msl.insert(body + 3, (flags >> 30u & 1u) != 0 ? "    uint gl_InstanceIndex = psm_instance;\n" : "    uint gl_InstanceIndex = psm_number & psm_instance;\n");
				msl.replace(at, id.size(), "uint psm_number [[instance_id]], constant uint& psm_instance [[buffer(5)]]");
			}
		}
		refl = r.refl;
		return true;
	}
	bool Build(const std::vector<uint32_t>& pass_vertex, uint32_t capture_stride) {
		stride             = capture_stride;
		NSError*        e  = nil;
		if (timed && f.model == 4) {
			const auto all = [&](const std::string& from, const std::string& to) {
				for (size_t at = 0; (at = msl.find(from, at)) != std::string::npos; at += to.size()) msl.replace(at, from.size(), to);
			};
			if (!early) all("[[ early_fragment_tests ]] ", "");
			if (no_discard) all("discard_fragment();", ";");
			// (The shader can discard and never does.)
			if (never) all("discard_fragment();", msl.find("& vsharp [[buffer(1)]]") != std::string::npos ? "if (vsharp._m0[31] == 3735928559u) discard_fragment();" : ";");
		}
		std::string pass_text;
		if (f.model == 4) {
			const auto vr = Psm::SpirvToMsl(pass_vertex, ShaderType::Vertex, 0);
			if (!vr.ok) return error = "pass vertex: " + vr.error, false;
			pass_text = vr.msl;
			if (link) (void)Psm::MslLink(pass_text, msl, &linked);
		}
		if (grid) {
			if (link && !Psm::MslLink(msl, sink, &linked)) return error = "not linked", false;
			// The program's own position is worked out and then only looked at.
			const std::string back = "    return out;\n", entry = "vertex main0_out main0(";
			const auto        at = msl.rfind(back), in = msl.find(entry);
			if (at == std::string::npos || in == std::string::npos) return error = "grid: unexpected text", false;
			const bool has_id = msl.find("gl_VertexIndex [[vertex_id]]") != std::string::npos;
			msl.insert(at, std::string("    out.gl_Position = float4(float2(uint2(") + (has_id ? "gl_VertexIndex" : "psm_vid") + " % 101u, " + (has_id ? "gl_VertexIndex" : "psm_vid") +
			                   " / 101u)) / 50.0 - 1.0, dot(out.gl_Position, float4(1.0)) > 1e37 ? 0.25 : 0.5, 1.0);\n" +
			                   (msl.find("gl_ClipDistance [[") != std::string::npos ? "    out.gl_ClipDistance[0] = max(out.gl_ClipDistance[0], 0.0);\n" : ""));
			if (!has_id) msl.insert(in + entry.size(), "uint psm_vid [[vertex_id]], ");
		}
		if (timed && f.model == 0 && !grid) {
			// Only timed, so the game's own text (nothing is stored): every vertex ends up at one point, so
			// that no triangle is clipped or drawn, and a pixel function reads all outputs and the position.
			const std::string back = "\n    return out;\n", open = "struct main0_out\n{\n";
			const auto        start = msl.find(open);
			const auto        at    = msl.rfind(back);
			if (start == std::string::npos || at == std::string::npos) return error = "timed: unexpected text", false;
			std::string members, sum = "i.psm_pos";
			for (size_t pos = start + open.size(); msl.compare(pos, 2, "};") != 0;) {
				const auto end  = msl.find('\n', pos);
				const auto line = msl.substr(pos, end - pos);
				if (!position && line.find("[[user(locn") != std::string::npos && line.find("float4 ") != std::string::npos) {
					members += line + "\n";
					const auto name = line.find("float4 ") + 7;
					sum += " + i." + line.substr(name, line.find(' ', name) - name);
				}
				pos = end + 1;
			}
			sink = "#include <metal_stdlib>\nusing namespace metal;\nstruct psm_in\n{\n" + members + "    float4 psm_pos [[user(psmpos)]];\n};\n"
			       "fragment float4 main0(psm_in i [[stage_in]]) { return " + sum + "; }\n";
			msl.insert(at, std::string("\n    out.psm_pos = out.gl_Position; out.gl_Position = float4(0.0, 0.0, 0.5, 1.0);") +
			                   (msl.find("gl_ClipDistance [[") != std::string::npos ? " out.gl_ClipDistance[0] = 0.0;" : ""));
			msl.insert(start + open.size(), "    float4 psm_pos [[user(psmpos)]];\n");
		}
		id<MTLFunction> fn = Function(msl);
		if (fn == nil) return false;
		if (f.model == 5) {
			cpso = [mt.dev newComputePipelineStateWithFunction:fn error:&e];
			if (cpso == nil) return error = std::string("pso: ") + e.localizedDescription.UTF8String, false;
			return true;
		}
		const bool                   pixel = f.model == 4;
		MTLRenderPipelineDescriptor* d     = [MTLRenderPipelineDescriptor new];
		MTLVertexDescriptor*         v     = [MTLVertexDescriptor vertexDescriptor];
		v.layouts[Psm::VertexBufferTop].stride = pixel ? 16 * (1 + VaryingCount) : 16 * AttributeSlots;
		if (pixel) {
			d.vertexFunction   = Function(pass_text);
			d.fragmentFunction = fn;
			for (uint32_t a = 0; a <= VaryingCount; a++) {
				v.attributes[a].format      = MTLVertexFormatFloat4;
				v.attributes[a].bufferIndex = Psm::VertexBufferTop;
				v.attributes[a].offset      = a * 16;
			}
			for (const auto& o: f.outputs) d.colorAttachments[o.location].pixelFormat = timed ? MTLPixelFormatRGBA16Float : MTLPixelFormatRGBA32Float;
			const bool depth = timed || f.writes_depth || f.outputs.empty(); // (nothing but discards to see)
			if (depth) d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
			MTLDepthStencilDescriptor* sd = [MTLDepthStencilDescriptor new];
			sd.depthCompareFunction       = timed ? MTLCompareFunctionLess : MTLCompareFunctionAlways;
			sd.depthWriteEnabled          = depth;
			dss                           = [mt.dev newDepthStencilStateWithDescriptor:sd];
		} else {
			d.vertexFunction       = fn;
			if (!sink.empty()) d.fragmentFunction = Function(sink);
			d.colorAttachments[0].pixelFormat = grid ? MTLPixelFormatRGBA32Float : MTLPixelFormatRGBA8Unorm;
			bool any = false;
			for (const auto& a: f.inputs) {
				if ((refl.attributes >> a.location & 1u) == 0) continue;
				any                                  = true;
				v.attributes[a.location].format      = a.component == 0 ? MTLVertexFormatFloat4 : a.component == 1 ? MTLVertexFormatUInt4 : MTLVertexFormatInt4;
				v.attributes[a.location].bufferIndex = Psm::VertexBufferTop;
				v.attributes[a.location].offset      = a.location * 16;
			}
			if (!any) v = nil;
		}
		d.vertexDescriptor = v;
		rpso               = [mt.dev newRenderPipelineStateWithDescriptor:d error:&e];
		if (rpso == nil) return error = std::string("pso: ") + (e != nil ? e.localizedDescription.UTF8String : "?"), false;
		return true;
	}
	id<MTLBuffer> Shared(const void* p, size_t bytes) {
		const size_t n = std::max<size_t>(bytes, 16);
		id<MTLBuffer> b = [mt.dev newBufferWithLength:n options:MTLResourceStorageModeShared];
		if (bytes != 0 && p != nullptr) std::memcpy(b.contents, p, bytes);
		return b;
	}
	bool Run(const Inputs& in, Outputs& out, bool probe = false) {
		out.clear();
		@autoreleasepool {
			id<MTLCommandBuffer>             cb   = [mt.queue commandBuffer];
			NSMutableArray<id<MTLResource>>* keep = [NSMutableArray array];
			std::map<Slot, id<MTLBuffer>>    bufs;
			std::map<Slot, id<MTLTexture>>   texs;
			id<MTLBuffer>                    args = [mt.dev newBufferWithLength:std::max<size_t>(refl.ArgBytes(), 16) options:MTLResourceStorageModeShared];
			Psm::ArgWriter                   aw(refl, args.contents, args.gpuAddress);
			const auto slot_of = [&](const Slot& s) -> int {
				const auto* b = refl.Find(static_cast<ShaderRecompiler::IR::DescriptorBindingKind>(s.first % 58u));
				return b == nullptr || s.second >= b->count ? -1 : int(b->slot + s.second);
			};
			for (const auto& [s, x]: in.buffers) {
				const int k = slot_of(s);
				if (x.big) {
					if (mt.table == nil) {
						mt.table = [mt.dev newBufferWithLength:PageTableBytes options:MTLResourceStorageModeShared];
						mt.page  = [mt.dev newBufferWithLength:65536 options:MTLResourceStorageModeShared];
						auto* t  = static_cast<uint64_t*>(mt.table.contents);
						for (size_t q = 0; q < PageTableBytes / 8; q++) t[q] = mt.page.gpuAddress;
					}
					std::memcpy(mt.page.contents, in.bda_page.data(), 65536);
					[keep addObject:mt.page];
					[keep addObject:mt.table];
					if (k >= 0) aw.Buffer(uint32_t(k), mt.table.gpuAddress, PageTableBytes);
					continue;
				}
				// The data, then neighbours (poison) up to what an unchecked read can reach.
				const size_t  bytes = x.data.size() * 4;
				id<MTLBuffer> b     = [mt.dev newBufferWithLength:std::max(bytes, PadBytes) options:MTLResourceStorageModeShared];
				std::memcpy(b.contents, x.data.data(), bytes);
				for (size_t q = bytes / 4; q < b.length / 4; q++) static_cast<uint32_t*>(b.contents)[q] = Bits(7.7e7f);
				bufs[s] = b;
				[keep addObject:b];
				if (k >= 0) aw.Buffer(uint32_t(k), b.gpuAddress, x.range);
			}
			id<MTLBuffer> capture = nil;
			if (stride != 0) {
				capture = [mt.dev newBufferWithLength:std::max<size_t>(stride * 4, 16) options:MTLResourceStorageModeShared];
				std::memset(capture.contents, 0xee, capture.length);
				[keep addObject:capture];
				const int k = slot_of({CaptureBinding, 0});
				if (k < 0) return error = "no capture slot", false;
				aw.Buffer(uint32_t(k), capture.gpuAddress, capture.length);
			}
			id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
			for (const auto& [s, t]: in.textures) {
				MTLTextureDescriptor* d = [MTLTextureDescriptor new];
				d.textureType           = t.dim == 2 ? MTLTextureType3D : t.arrayed ? MTLTextureType2DArray : MTLTextureType2D;
				d.pixelFormat           = t.storage ? MTLPixelFormatRGBA32Float : t.depth ? MTLPixelFormatDepth32Float : MTLPixelFormatRGBA16Float;
				d.width = t.w, d.height = t.h, d.depth = t.d, d.mipmapLevelCount = t.mips, d.arrayLength = t.layers;
				d.storageMode = MTLStorageModePrivate;
				d.usage       = t.storage ? MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite : MTLTextureUsageShaderRead;
				id<MTLTexture> x = [mt.dev newTextureWithDescriptor:d];
				texs[s]          = x;
				[keep addObject:x];
				for (uint32_t m = 0; m < t.mips; m++) {
					const uint32_t w = std::max(t.w >> m, 1u), h = std::max(t.h >> m, 1u), dd = std::max(t.d >> m, 1u);
					id<MTLBuffer>  st = Shared(t.levels[m].data(), t.levels[m].size());
					const size_t   image = size_t(w) * h * t.texel;
					for (uint32_t l = 0; l < t.layers; l++) {
						[blit copyFromBuffer:st sourceOffset:l * image * dd sourceBytesPerRow:w * t.texel sourceBytesPerImage:image
						          sourceSize:MTLSizeMake(w, h, dd) toTexture:x destinationSlice:l destinationLevel:m destinationOrigin:MTLOriginMake(0, 0, 0)];
					}
				}
				if (const int k = slot_of(s); k >= 0) aw.Resource(uint32_t(k), x.gpuResourceID);
			}
			[blit endEncoding];
			NSMutableArray* samplers = [NSMutableArray array];
			for (const auto& [s, x]: in.samplers) {
				MTLSamplerDescriptor* d   = [MTLSamplerDescriptor new];
				d.supportArgumentBuffers  = YES;
				d.minFilter = d.magFilter = x.linear ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
				d.mipFilter               = x.mip_linear ? MTLSamplerMipFilterLinear : MTLSamplerMipFilterNearest;
				d.sAddressMode = d.tAddressMode = d.rAddressMode =
				    x.address == 0 ? MTLSamplerAddressModeRepeat : x.address == 1 ? MTLSamplerAddressModeMirrorRepeat : MTLSamplerAddressModeClampToEdge;
				d.compareFunction = x.compare ? MTLCompareFunctionLessEqual : MTLCompareFunctionNever;
				id<MTLSamplerState> st = [mt.dev newSamplerStateWithDescriptor:d];
				[samplers addObject:st];
				if (const int k = slot_of(s); k >= 0) aw.Resource(uint32_t(k), st.gpuResourceID);
			}
			std::map<uint32_t, id<MTLTexture>> colors;
			id<MTLTexture>                     depth = nil;
			if (f.model == 5) {
				id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
				[e setComputePipelineState:cpso];
				[e setBuffer:args offset:0 atIndex:Psm::ArgsBufferIndex];
				[e setBytes:in.push length:128 atIndex:Psm::PushBufferIndex];
				for (id<MTLResource> x in keep) [e useResource:x usage:MTLResourceUsageRead | MTLResourceUsageWrite];
				[e dispatchThreadgroups:probe ? MTLSizeMake(1, 1, 1) : MTLSizeMake(Groups[0], Groups[1], Groups[2])
				    threadsPerThreadgroup:MTLSizeMake(f.local[0], f.local[1], f.local[2])];
				[e endEncoding];
			} else {
				MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor new];
				float                    clear;
				std::memcpy(&clear, &ClearBits, 4);
				const uint32_t        area = timed && f.model == 4 ? 512 : Size;
				MTLTextureDescriptor* td   = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:timed && f.model == 4 ? MTLPixelFormatRGBA16Float : MTLPixelFormatRGBA32Float width:area height:area mipmapped:NO];
				td.usage                 = MTLTextureUsageRenderTarget;
				td.storageMode           = MTLStorageModePrivate;
				if (f.model == 4) {
					for (const auto& o: f.outputs) {
						auto x                    = [mt.dev newTextureWithDescriptor:td];
						colors[o.location]        = x;
						rp.colorAttachments[o.location].texture     = x;
						rp.colorAttachments[o.location].loadAction  = MTLLoadActionClear;
						rp.colorAttachments[o.location].storeAction = MTLStoreActionStore;
						rp.colorAttachments[o.location].clearColor  = MTLClearColorMake(clear, clear, clear, clear);
					}
					if (timed || f.writes_depth || f.outputs.empty()) {
						td.pixelFormat                  = MTLPixelFormatDepth32Float;
						depth                           = [mt.dev newTextureWithDescriptor:td];
						rp.depthAttachment.texture      = depth;
						rp.depthAttachment.loadAction   = MTLLoadActionClear;
						rp.depthAttachment.storeAction  = MTLStoreActionStore;
						rp.depthAttachment.clearDepth   = timed ? 1 : 0;
					}
				} else {
					td.pixelFormat                     = grid ? MTLPixelFormatRGBA32Float : MTLPixelFormatRGBA8Unorm;
					if (grid) td.width = td.height = GridSide;
					rp.colorAttachments[0].texture     = [mt.dev newTextureWithDescriptor:td];
					rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
					rp.colorAttachments[0].storeAction = grid ? MTLStoreActionStore : MTLStoreActionDontCare;
				}
				id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
				[e setRenderPipelineState:rpso];
				id<MTLBuffer> vb = Shared(in.vertices.data(), in.vertices.size() * 4);
				[e setVertexBuffer:vb offset:0 atIndex:Psm::VertexBufferTop];
				for (id<MTLResource> x in keep) [e useResource:x usage:MTLResourceUsageRead | MTLResourceUsageWrite stages:MTLRenderStageVertex | MTLRenderStageFragment];
				if (f.model == 4) {
					[e setDepthStencilState:dss];
					[e setFragmentBuffer:args offset:0 atIndex:Psm::ArgsBufferIndex];
					[e setFragmentBytes:in.push length:128 atIndex:Psm::PushBufferIndex];
					[e setViewport:(MTLViewport) {0, double(Size), double(Size), -double(Size), 0, 1}];
					[e setFrontFacingWinding:MTLWindingCounterClockwise];
					if (probe) [e setScissorRect:(MTLScissorRect) {0, 0, g_probe_size, g_probe_size}];
					// Timed: opaque layers over each other, the nearest first (order 0) or last.
					for (uint32_t layer = 0; layer < (timed ? layers : 1u); layer++) {
						if (timed) {
							const double z = 0.1 + 0.8 * double(order == 0 ? layer : layers - 1 - layer) / double(layers);
							[e setViewport:(MTLViewport) {0, double(area), double(area), -double(area), z, z}];
						}
						[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
					}
				} else {
					[e setVertexBuffer:args offset:0 atIndex:Psm::ArgsBufferIndex];
					[e setVertexBytes:in.push length:128 atIndex:Psm::PushBufferIndex];
					if (timed) { const uint32_t zero = 0; [e setVertexBytes:&zero length:4 atIndex:5]; }
					if (grid) {
						// The captured vertices over and over; the triangles in columns eight cells wide.
						const uint32_t     side = GridCells + 1, bytes = uint32_t(in.vertices.size() * 4);
						id<MTLBuffer>      many = [mt.dev newBufferWithLength:size_t(side) * side * 16 * AttributeSlots options:MTLResourceStorageModeShared];
						for (size_t at = 0; bytes != 0 && at + bytes <= many.length; at += bytes) std::memcpy(static_cast<char*>(many.contents) + at, in.vertices.data(), bytes);
						std::vector<uint16_t> cells;
						for (uint32_t b = 0; b < GridCells; b += 8) for (uint32_t y = 0; y < GridCells; y++) for (uint32_t x = b; x < std::min(b + 8, GridCells); x++) {
							const uint32_t a = y * side + x;
							for (const uint32_t i: {a, a + 1, a + side, a + 1, a + side + 1, a + side}) cells.push_back(uint16_t(i));
						}
						id<MTLBuffer> ib = Shared(cells.data(), cells.size() * 2);
						[e setVertexBuffer:many offset:0 atIndex:Psm::VertexBufferTop];
						for (uint32_t q = 0; q < GridDraws; q++) {
							const double tile = double(GridSide) / 10.0;
							[e setViewport:(MTLViewport) {double(q % 10) * tile, double(q / 10) * tile, tile, tile, 0, 1}];
							[e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:cells.size() indexType:MTLIndexTypeUInt16 indexBuffer:ib indexBufferOffset:0];
						}
					}
					// (no fragment function; timed with a viewport that leaves no triangle a pixel)
					else if (g_instances > 1) [e setViewport:(MTLViewport) {0, 0, 1e-3, 1e-3, 0, 1}];
					if (grid && keep_picture) colors[0] = rp.colorAttachments[0].texture;
					if (!grid) [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:probe ? 3 : VertexCount instanceCount:probe ? 1 : g_instances];
				}
				[e endEncoding];
			}
			struct Back { std::string name; id<MTLBuffer> b; };
			std::vector<Back> backs;
			blit = [cb blitCommandEncoder];
			const auto want = [&](const std::string& name, id<MTLTexture> x, uint32_t w, uint32_t h, uint32_t d, uint32_t texel) {
				id<MTLBuffer> b = [mt.dev newBufferWithLength:size_t(w) * h * d * texel options:MTLResourceStorageModeShared];
				[blit copyFromTexture:x sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, d)
				             toBuffer:b destinationOffset:0 destinationBytesPerRow:w * texel destinationBytesPerImage:size_t(w) * h * texel];
				backs.push_back({name, b});
			};
			const bool drawn = timed && f.model == 4; // (nothing to compare)
			for (auto& [k, x]: colors) if (!drawn) want("mrt" + std::to_string(k), x, grid ? GridSide : Size, grid ? GridSide : Size, 1, 16);
			if (depth != nil && !drawn) want("depth", depth, Size, Size, 1, 4);
			for (const auto& [s, t]: in.textures) {
				if (t.storage && !drawn) want("image" + std::to_string(s.first) + "." + std::to_string(s.second), texs[s], t.w, t.h, t.d, 16);
			}
			[blit endEncoding];
			dispatch_semaphore_t done = dispatch_semaphore_create(0);
			[cb addCompletedHandler:^(id<MTLCommandBuffer>) { dispatch_semaphore_signal(done); }];
			[cb commit];
			if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, int64_t(CbTimeoutMs) * int64_t(NSEC_PER_MSEC))) != 0) Stop(5, "P command buffer timeout");
			if (cb.status == MTLCommandBufferStatusError) Stop(4, std::string("P gpu error: ") + cb.error.localizedDescription.UTF8String);
			if (g_probe_times) std::printf("   P %u x %u: %.2f ms GPU\n", g_probe_size, g_probe_size, (cb.GPUEndTime - cb.GPUStartTime) * 1000.0), std::fflush(stdout);
			ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
			if (probe && ms > ProbeMs) return error = "P probe slow: " + std::to_string(int(ms)) + " ms", false;
			const auto words = [](const void* p, size_t bytes) {
				std::vector<uint32_t> v(bytes / 4);
				std::memcpy(v.data(), p, v.size() * 4);
				return v;
			};
			for (const auto& b: backs) out.push_back({b.name, true, false, words(b.b.contents, b.b.length)});
			if (capture != nil) out.push_back({f.model != 0 ? "site" : "vertex", f.model == 0, false, words(capture.contents, capture.length)});
			for (auto& [s, b]: bufs) {
				if (f.written.contains(s.first)) {
					const uint32_t kind = s.first % 58u;
					out.push_back({"buf" + std::to_string(s.first) + "." + std::to_string(s.second), false, kind == 55 || kind == 52, words(b.contents, kind == 52 ? 65536 : in.buffers.at(s).data.size() * 4)});
				}
			}
			if (std::ranges::any_of(in.buffers, [](const auto& x) { return x.second.big; })) out.push_back({"bda", false, false, words(mt.page.contents, 65536)});
		}
		return true;
	}
};

std::vector<uint32_t> ReadWords(const std::string& path) {
	std::ifstream         in(path, std::ios::binary);
	std::string           bytes((std::istreambuf_iterator<char>(in)), {});
	std::vector<uint32_t> w(bytes.size() / 4);
	std::memcpy(w.data(), bytes.data(), w.size() * 4);
	return w;
}

std::string Esc(std::string s) {
	std::string o;
	for (char c: s.substr(0, 300)) {
		if (c == '"' || c == '\\') o += '\\';
		o += c == '\n' ? ' ' : c;
	}
	return o;
}

std::string Hex(uint64_t v, int n = 8) {
	char t[24];
	std::snprintf(t, sizeof(t), "%0*llx", n, static_cast<unsigned long long>(v));
	return t;
}

} // namespace

int main(int argc, char** argv) {
	std::vector<std::string> files;
	std::vector<Profile>     profiles = {Profile::Unit, Profile::Signed, Profile::Hdr, Profile::Ints, Profile::Edge, Profile::Oob};
	std::vector<uint32_t>    flag_sets = {0x700, 0};
	std::string              out_path, pass_path, inflight; // inflight: file naming the module on the GPU
	std::string              inputs_dir;
	std::map<std::string, std::vector<std::string>> pairs;
	bool                     probe_only = false;
	Watch                    watch; // --watch: triage of one compute module
	uint32_t                 seeds = 1, dump = 0, budget = LoopBudget, vtime = 0, overdraw = 0;
	Mt                       mt;
	for (int i = 1; i < argc; i++) {
		const std::string a = argv[i];
		const auto        next = [&] { return std::string(i + 1 < argc ? argv[++i] : ""); };
		if (a == "--profiles") {
			profiles.clear();
			std::stringstream ss(next());
			for (std::string t; std::getline(ss, t, ',');) for (int p = 0; p < ProfileCount; p++) if (t == ProfileName(Profile(p))) profiles.push_back(Profile(p));
		} else if (a == "--flags") {
			flag_sets.clear();
			std::stringstream ss(next());
			for (std::string t; std::getline(ss, t, ',');) flag_sets.push_back(std::strtoul(t.c_str(), nullptr, 16));
		} else if (a == "--seeds") seeds = std::stoul(next());
		else if (a == "--dump") dump = std::stoul(next());
		else if (a == "--math") mt.math = std::stoul(next());
		else if (a == "--capture-vs") pass_path = next();
		else if (a == "--inflight") inflight = next();
		else if (a == "--precise") mt.precise = true;
		else if (a == "--watch") std::sscanf(next().c_str(), "%u,%u,%u", &watch.lo, &watch.hi, &watch.count); // lo,hi,count
		else if (a == "--probe-size") g_probe_size = uint32_t(std::clamp(std::stoul(next()), 1ul, 32ul));
		else if (a == "--probe-only") probe_only = g_probe_times = true; // only the 4x4 / one group runs, to find what hangs
		else if (a == "--inputs") inputs_dir = next(); // captured inputs: <dir>/<module>.inp
		else if (a == "--budget") budget = std::stoul(next());
		else if (a == "--vtime") vtime = uint32_t(std::clamp(std::stoul(next()), 0ul, 40000ul)); // vertex: time with this many instances
		else if (a == "--overdraw") overdraw = uint32_t(std::clamp(std::stoul(next()), 0ul, 16ul)); // pixel: time this many layers
		else if (a == "--out") out_path = next();
		else if (a == "--pairs") { // lines "<vertex module> <pixel .spv>": MslLink on the pair
			std::ifstream in(next());
			for (std::string v, p; in >> v >> p;) pairs[v].push_back(p);
		} else if (a.starts_with("--")) {
			std::fprintf(stderr, "unknown option %s\n", a.c_str());
			return 2;
		} else files.push_back(a);
	}
	mt.dev  = MTLCreateSystemDefaultDevice();
	mt.queue = [mt.dev newCommandQueue];
	Vk vk;
	if (!vk.Init()) {
		std::fprintf(stderr, "vulkan: %s\n", vk.error.c_str());
		return 2;
	}
	const auto pass = ReadWords(pass_path);
	FILE*      jf   = out_path.empty() ? stdout : std::fopen(out_path.c_str(), "a");
	for (const auto& file: files) @autoreleasepool {
		auto        w    = ReadWords(file);
		const auto  slash = file.find_last_of('/');
		std::string name  = file.substr(slash + 1);
		name              = name.substr(0, name.find('.'));
		const auto skip = [&](const std::string& why) {
			std::fprintf(jf, "{\"f\":\"%s\",\"v\":\"CANNOT\",\"why\":\"%s\"}\n", name.c_str(), Esc(why).c_str());
			std::fflush(jf);
		};
		Iface f = Parse(w);
		if (!f.ok) {
			skip(f.error);
			continue;
		}
		if (f.model != 0 && f.model != 4 && f.model != 5) {
			skip("stage " + std::to_string(f.model));
			continue;
		}
		uint32_t                 stride = 0, capture = 0; // capture: dwords both sides note their stores in
		if (f.model == 4 && watch.count != 0) {
			watch.ids.clear(), watch.index.clear();
			capture = CaptureCompute(w, CaptureBinding, 32, 1, &watch) * 8 * 32 * 32; // (the target's pixels)
		}
		if (f.model == 5) {
			const uint32_t local = f.local[0] * f.local[1] * f.local[2];
			watch.ids.clear(), watch.index.clear();
			capture = CaptureCompute(w, CaptureBinding, Groups[0], local, watch.count != 0 ? &watch : nullptr) * 8 * local * Groups[0] * Groups[1];
		}
		std::vector<std::string> names;
		const auto               original = w; // (timed: what the game runs)
		if (f.model == 0) {
			const auto cap = CaptureVertex(w, CaptureBinding, VertexCount);
			stride         = cap.stride;
			capture        = VertexCount * stride;
			names          = cap.names;
			if (stride == 0) {
				skip("no vertex capture");
				continue;
			}
		}
		if (!LimitLoops(w, budget, f.error)) {
			skip("loops: " + f.error);
			continue;
		}
		if (!inflight.empty()) std::ofstream(inflight) << name << "\n";
		RefProgram ref(vk, f);
		if (!ref.Build(w, pass, capture)) {
			skip("R: " + ref.error);
			continue;
		}
		std::vector<std::unique_ptr<NewProgram>> news;
		bool                                     ok = true;
		for (const auto flags: flag_sets) {
			auto p = std::make_unique<NewProgram>(mt, f);
			bool same = false;
			if (!p->Convert(w, flags)) {
				skip("P: " + p->error);
				ok = false;
				break;
			}
			for (auto& q: news) same |= q->msl == p->msl;
			if (!same && !p->Build(pass, capture)) {
				skip("P: " + p->error);
				ok = false;
				break;
			}
			news.push_back(std::move(p));
		}
		if (!ok) continue;
		for (const auto profile: profiles) {
			for (uint32_t s = 1; s <= seeds; s++) {
				auto        in   = MakeInputs(f, profile, s);
				const char* prof = ProfileName(profile);
				uint32_t    seed = s;
				if (!inputs_dir.empty()) {
					// Captured inputs; the profile fills in what was not captured (interpolated values).
					if (!OverlayCaptured(ReadWords(inputs_dir + "/" + name + ".inp"), in)) {
						skip("no captured inputs");
						continue;
					}
					prof = "real";
					seed = uint32_t(profile) * 10 + s;
				}
				// What is on the GPU now, for the skip list's reason should this process end here.
				const auto mark = [&](const std::string& what) {
					if (!inflight.empty()) std::ofstream(inflight) << name << "\n" << prof << " seed " << seed << " " << what << "\n";
				};
				const auto flag_name = [&](size_t k) { return "P flags " + Hex(flag_sets[k], 3); };
				Outputs    ra, rb;
				mark("R probe");
				bool safe = ref.Run(in, ra, true);
				if (!safe) skip(ref.error);
				for (size_t k = 0; safe && k < news.size(); k++) {
					if (news[k]->cpso == nil && news[k]->rpso == nil) continue; // same text as another
					mark(flag_name(k) + " probe");
					safe = news[k]->Run(in, rb, true);
					if (!safe) skip(news[k]->error);
				}
				rb.clear();
				if (!safe) continue;
				if (probe_only) {
					std::printf("%s %s seed %u: probes done\n", name.c_str(), prof, seed);
					continue;
				}
				mark("R");
				if (!ref.Run(in, ra) || (f.model == 5 && !ref.Run(in, rb))) {
					skip("R run: " + ref.error);
					continue;
				}
				// Stores noted per invocation: memory itself is the race's result, not the shader's.
				if (f.model == 5 && capture != 0) for (auto& o: ra) o.ignore = o.name != "site";
				std::vector<Outputs> outs(news.size());
				for (size_t k = 0; k < news.size(); k++) {
					size_t same = k;
					for (size_t q = 0; q < k; q++) if (news[q]->msl == news[k]->msl) same = q;
					mark(flag_name(k));
					if (same != k) {
						outs[k] = outs[same];
					} else if (!news[k]->Run(in, outs[k])) {
						skip("P run: " + news[k]->error);
						continue;
					}
					if (watch.count != 0 && f.model != 0) {
						// Per watched result: invocations that got there on both sides / on one, and with other values.
						const uint32_t ns = uint32_t(watch.ids.size());
						std::printf("%s %s s%u f%x: %u candidates, %u watched\n", name.c_str(), prof, seed, flag_sets[k], watch.candidates, ns);
						for (size_t o = 0; o < ra.size(); o++) {
							if (ra[o].name != "site" || o >= outs[k].size()) continue;
							for (uint32_t s = 0; s < ns; s++) {
								uint32_t both = 0, one = 0, differ = 0, er = 0, ep = 0;
								for (size_t q = s; q * 8 + 7 < ra[o].words.size(); q += ns) {
									const bool x = ra[o].words[q * 8] == 1, y = outs[k][o].words[q * 8] == 1;
									both += x && y, one += x != y;
									const uint32_t rv = ra[o].words[q * 8 + 4], pv = outs[k][o].words[q * 8 + 4];
									if (x && y && rv != pv) {
										if (differ++ == 0) er = rv, ep = pv;
									}
								}
								if (differ != 0 || one != 0 || std::getenv("WATCH_ALL") != nullptr) std::printf("   #%u %%%u: both %u one-sided %u differ %u  R %08x %g  P %08x %g\n", watch.index[s], watch.ids[s], both, one, differ, er, double(std::bit_cast<float>(er)), ep, double(std::bit_cast<float>(ep)));
							}
						}
					}
					Cmp      c, ign;
					uint64_t unstable = 0, cleared = 0, changed = 0;
					for (size_t o = 0; o < ra.size(); o++) {
						if (o >= outs[k].size() || ra[o].name != outs[k][o].name || ra[o].words.size() != outs[k][o].words.size()) {
							c.Note("output list " + ra[o].name, 0, 0);
							break;
						}
						for (size_t i = 0; i < ra[o].words.size(); i++) {
							const uint32_t r = ra[o].words[i], p = outs[k][o].words[i];
							if (!rb.empty() && rb[o].words[i] != r) {
								unstable++;
								continue;
							}
							if (ra[o].floats && r == ClearBits) cleared++;
							if (ra[o].before != nullptr ? i < ra[o].before->size() && (*ra[o].before)[i] != r
							                            : r != ClearBits && r != 0xeeeeeeeeu && !(ra[o].name[0] == 'i' && r == ((i & 3u) == 0 ? 0x3e000000u : (i & 3u) == 1 ? 0x3e800000u : (i & 3u) == 2 ? 0x3f000000u : 0x3f800000u))) {
								if (!ra[o].ignore) changed++;
							}
							const auto idx = uint32_t(i);
							if (ra[o].ignore) CompareWord(ign, r, p, ra[o].name.c_str(), idx);
							else if (ra[o].floats) CompareFloat(c, r, p, ra[o].name.c_str(), idx);
							else CompareWord(c, r, p, ra[o].name.c_str(), idx);
							if (dump != 0 && !ra[o].ignore && r != p) {
								dump--;
								std::printf("  %s %s s%u f%x %s[%zu]%s R %08x %g  P %08x %g\n", name.c_str(), prof, seed, flag_sets[k], ra[o].name.c_str(), i,
								            stride != 0 && ra[o].name == "vertex" ? names[i % stride].c_str() : "", r, double(std::bit_cast<float>(r)), p, double(std::bit_cast<float>(p)));
							}
						}
					}
					std::fprintf(jf,
					             "{\"f\":\"%s\",\"m\":%u,\"prof\":\"%s\",\"seed\":%u,\"flags\":\"%x\",\"v\":\"%s\",\"n\":%llu,\"same\":%llu,\"nan2\":%llu,\"half1\":%llu,\"near\":%llu,\"diff\":%llu,"
					             "\"nan1\":%llu,\"inf1\":%llu,\"hulp\":%u,\"live\":%zu,\"clear\":%llu,\"changed\":%llu,\"unstable\":%llu,\"ign\":%llu,\"where\":\"%s\",\"r\":\"%s\",\"p\":\"%s\"}\n",
					             name.c_str(), f.model, prof, seed, flag_sets[k], changed == 0 && c.diff == 0 ? "VACUOUS" : Verdict(c), c.words, c.same, c.nan_both, c.half1, c.near, c.diff, c.nan_one, c.inf_one,
					             c.max_half_ulp, c.seen.size(), cleared, changed, unstable, ign.diff, c.where.c_str(), Hex(c.r).c_str(), Hex(c.p).c_str());
				}
			}
		}
		auto drawn = MakeInputs(f, profiles.empty() ? Profile::Signed : profiles.front(), 1);
		if (overdraw != 0 && f.model == 4 && (inputs_dir.empty() || OverlayCaptured(ReadWords(inputs_dir + "/" + name + ".inp"), drawn))) {
			// One layer / <overdraw> layers nearest first / nearest last: how the text is (tested late), without its
			// discards, tested early, and the first one again.
			if (!inflight.empty()) std::ofstream(inflight) << name << "\noverdraw\n";
			Outputs     none;
			std::string line = "{\"f\":\"" + name + "\",\"v\":\"OD\"";
			std::vector<std::unique_ptr<NewProgram>> programs;
			bool                                     fine = true;
			for (int k = 0; fine && k < 5; k++) {
				auto p        = std::make_unique<NewProgram>(mt, f);
				p->timed      = true;
				p->no_discard = k == 1;
				p->early      = k == 2;
				p->never      = k == 3;
				fine          = p->Convert(original, flag_sets.front()) && p->Build(pass, 0);
				if (!fine) skip("overdraw: " + p->error);
				programs.push_back(std::move(p));
			}
			double low[5][3] = {{1e9, 1e9, 1e9}, {1e9, 1e9, 1e9}, {1e9, 1e9, 1e9}, {1e9, 1e9, 1e9}, {1e9, 1e9, 1e9}};
			for (int round = 0; fine && round < 7; round++) {
				for (int q = 0; fine && q < 15; q++) {
					const int k = (q + round) % 5, how = q / 5;
					programs[k]->layers = how == 0 ? 1 : overdraw;
					programs[k]->order  = how == 2 ? 1 : 0;
					fine                = programs[k]->Run(drawn, none);
					low[k][how]         = std::min(low[k][how], programs[k]->ms);
				}
			}
			const char* tags[5] = {"late", "nodiscard", "early", "never", "again"};
			for (int k = 0; fine && k < 5; k++) line += ",\"" + std::string(tags[k]) + "\":[" + std::to_string(low[k][0]) + "," + std::to_string(low[k][1]) + "," + std::to_string(low[k][2]) + "]";
			if (fine) std::fprintf(jf, "%s}\n", line.c_str());
		}
		auto timed = MakeInputs(f, profiles.empty() ? Profile::Signed : profiles.front(), 1);
		if (vtime != 0 && f.model == 0 && (inputs_dir.empty() || OverlayCaptured(ReadWords(inputs_dir + "/" + name + ".inp"), timed))) {
			// ns a vertex: many instances less one, the smallest of nine. The reference by the wall clock.
			Outputs none;
			if (!inflight.empty()) std::ofstream(inflight) << name << "\ntiming\n";
			bool built = true;
			news.clear();
			for (const auto flags: flag_sets) {
				auto p   = std::make_unique<NewProgram>(mt, f);
				p->timed = true;
				built &= p->Convert(original, flags) && p->Build(pass, 0);
				if (!built) skip("timed: " + p->error);
				news.push_back(std::move(p));
			}
			if (!built) continue;
			// Program 0: the reference; the last: the first of the others once more (A/A).
			const size_t        programs = news.size() + 2;
			std::vector<double> low(programs, 1e9), one(programs, 1e9);
			bool                fine = true;
			for (int round = 0; fine && round < 9; round++) {
				for (size_t q = 0; fine && q < programs; q++) {
					const size_t k = (q + size_t(round)) % programs;
					if (k == 0 && round > 2) continue;
					NewProgram* p = k == 0 ? nullptr : news[k == programs - 1 ? 0 : k - 1].get();
					if (p != nullptr && p->rpso == nil) continue; // (the same text as an earlier one)
					for (int many = round == 0 ? 0 : 1; fine && many < 2; many++) {
						g_instances    = many != 0 ? vtime : 1;
						fine           = p == nullptr ? ref.Run(timed, none) : p->Run(timed, none);
						const double t = p == nullptr ? ref.ms : p->ms;
						auto&        x = many != 0 ? low[k] : one[k];
						x              = std::min(x, t);
					}
				}
			}
			g_instances      = 1;
			std::string line = "{\"f\":\"" + name + "\",\"v\":\"VTIME\"";
			for (size_t k = 0; fine && k < programs; k++) {
				if (low[k] > 1e8) continue;
				line += ",\"" + (k == 0 ? "r" : k == programs - 1 ? "again" : "p" + Hex(flag_sets[k - 1], 1)) +
				        "\":" + std::to_string((low[k] - std::min(one[k], low[k])) * 1e6 / (double(vtime - 1) * VertexCount));
			}
			std::fprintf(jf, "%s}\n", line.c_str());
		}
		// --pairs: the program with each pixel program of its line, as it is and linked: the same picture? ms for
		// 2 M small triangles on the screen.
		const auto pair = pairs.find(name);
		if (pair != pairs.end() && f.model == 0 && (inputs_dir.empty() || OverlayCaptured(ReadWords(inputs_dir + "/" + name + ".inp"), timed))) {
			for (const auto& file_ps: pair->second) {
				if (!inflight.empty()) std::ofstream(inflight) << name << "\npair\n";
				const auto  ps     = ReadWords(file_ps);
				auto        second = Psm::SpirvToMsl(ps, ShaderType::Pixel, flag_sets.front());
				NewProgram  plain(mt, f), linked(mt, f);
				NewProgram* both[2] = {&plain, &linked};
				std::string why     = second.ok ? "" : second.error;
				Outputs     pictures[2];
				double      low[3] = {1e9, 1e9, 1e9};
				for (int k = 0; why.empty() && k < 2; k++) {
					auto& p        = *both[k];
					p.grid         = true;
					p.keep_picture = true;
					if (!p.Convert(original, flag_sets.front())) { why = p.error; break; }
					if (const auto missing = second.refl.input_locations & ~p.refl.output_locations; missing != 0 && k == 0) second = Psm::SpirvToMsl(ps, ShaderType::Pixel, flag_sets.front(), missing);
					p.sink = NewProgram::SinkOf(second.msl);
					p.link = k == 1;
					if (p.sink.empty()) why = "the pixel program reads nothing";
					else if (!p.Build(pass, 0) || !p.Run(timed, pictures[k])) why = p.error;
					p.keep_picture = false;
				}
				Outputs none;
				for (int round = 0; why.empty() && round < 7; round++) {
					for (int q = 0; q < 3; q++) {
						const int k = (q + round) % 3;
						if (!both[k % 2]->Run(timed, none)) why = both[k % 2]->error;
						low[k] = std::min(low[k], both[k % 2]->ms);
					}
				}
				const auto ps_name = file_ps.substr(file_ps.find_last_of('/') + 1);
				if (!why.empty()) {
					std::fprintf(jf, "{\"f\":\"%s\",\"ps\":\"%s\",\"v\":\"NOPAIR\",\"why\":\"%s\"}\n", name.c_str(), ps_name.c_str(), Esc(why).c_str());
					continue;
				}
				size_t words = 0, same = 0, drawn = 0;
				for (size_t o = 0; o < pictures[0].size() && o < pictures[1].size(); o++) {
					if (pictures[0][o].name != "mrt0") continue;
					for (size_t i = 0; i < pictures[0][o].words.size(); i++) {
						words++;
						same += pictures[0][o].words[i] == pictures[1][o].words[i];
						drawn += pictures[0][o].words[i] != 0;
					}
				}
				std::fprintf(jf, "{\"f\":\"%s\",\"ps\":\"%s\",\"v\":\"PAIR\",\"words\":%zu,\"same\":%zu,\"drawn\":%zu,\"slots\":[%u,%u],\"components\":[%u,%u],\"plain\":%.4f,\"linked\":%.4f,\"again\":%.4f}\n",
				             name.c_str(), ps_name.c_str(), words, same, drawn, linked.linked.slots_before, linked.linked.slots_after, linked.linked.components_before,
				             linked.linked.components_after, low[0], low[1], low[2]);
			}
		}
		std::fflush(jf);
		// (Vulkan objects are left to the process's end: one process per few modules.)
	}
	return 0;
}
