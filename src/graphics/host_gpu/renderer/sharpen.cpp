#include "graphics/host_gpu/renderer/sharpen.h"

#include "gpu_blit_shaders/gpu_cas_sharpen_r11_spv.h"
#include "gpu_blit_shaders/gpu_cas_sharpen_spv.h"
#include "graphics/compileProgress.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/image/image.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace Libs::Graphics::Sharpen {

namespace {

struct Push {
	uint32_t width    = 0;
	uint32_t height   = 0;
	float    strength = 0.0f;
	uint32_t pad      = 0;
};
static_assert(sizeof(Push) == 16);

// A copy of the pass output (the kernel's source), one per output size, kept until exit: a frame
// in flight may still read it (the MetalFX input copies are kept the same way).
struct Scratch {
	Format        format = Format::None;
	VulkanImage   image;
	vk::ImageView view = nullptr;
};

struct State {
	std::mutex                                             mutex;
	bool                                                   prepared        = false;
	vk::DescriptorSetLayout                                set_layout      = nullptr;
	vk::PipelineLayout                                     pipeline_layout = nullptr;
	// one pipeline per output format (Format::Rgba16f, Format::R11G11B10), same layout
	std::array<vk::Pipeline, static_cast<size_t>(Format::Count)> pipeline {};
	std::vector<std::unique_ptr<Scratch>>                  scratch;
	bool                                                   logged_first = false;
	uint64_t                                               pass_draws   = 0;
	uint64_t                                               sharpened    = 0;
	std::array<uint64_t, static_cast<size_t>(Skip::Count)> skips {};
	int64_t                                                print_ns = 0;
};

State& Get() {
	static State s;
	return s;
}

int64_t NowNs() {
	return std::chrono::duration_cast<std::chrono::nanoseconds>(
	           std::chrono::steady_clock::now().time_since_epoch())
	    .count();
}

// Caller holds the mutex.
void SummaryLocked(State& s) {
	const auto now = NowNs();
	if (s.print_ns == 0) {
		s.print_ns = now;
	}
	if (now - s.print_ns < 10'000'000'000LL) {
		return;
	}
	s.print_ns = now;
	std::string text;
	for (size_t i = 1; i < s.skips.size(); i++) {
		if (s.skips[i] != 0) {
			text += " " + std::string(SKIP_NAMES[i]) + "=" + std::to_string(s.skips[i]);
		}
	}
	std::printf(
	    "Sharpen 10s: cas %.2f, %llu of %llu pass draws sharpened | skipped:%s\n",
	    static_cast<double>(Setting().strength), static_cast<unsigned long long>(s.sharpened),
	    static_cast<unsigned long long>(s.pass_draws), text.empty() ? " none" : text.c_str());
	std::fflush(stdout);
	s.pass_draws = 0;
	s.sharpened  = 0;
	s.skips      = {};
}

void Barrier(vk::CommandBuffer cmd, VulkanImage& img, vk::ImageLayout layout,
             vk::PipelineStageFlags2 stage, vk::AccessFlags2 access) {
	vk::ImageMemoryBarrier2 barrier {};
	barrier.srcStageMask                    = img.state.pl_stage;
	barrier.srcAccessMask                   = img.state.access_mask;
	barrier.dstStageMask                    = stage;
	barrier.dstAccessMask                   = access;
	barrier.oldLayout                       = img.state.layout;
	barrier.newLayout                       = layout;
	barrier.srcQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
	barrier.image                           = img.image;
	barrier.subresourceRange.aspectMask     = vk::ImageAspectFlagBits::eColor;
	barrier.subresourceRange.baseMipLevel   = 0;
	barrier.subresourceRange.levelCount     = 1;
	barrier.subresourceRange.baseArrayLayer = 0;
	barrier.subresourceRange.layerCount     = 1;
	vk::DependencyInfo dependency {};
	dependency.imageMemoryBarrierCount = 1;
	dependency.pImageMemoryBarriers    = &barrier;
	cmd.pipelineBarrier2(dependency);
	img.state = {stage, access, layout};
}

// Caller holds the mutex. Null when the device refuses the image or its view.
Scratch* ScratchFor(State& s, GraphicContext& graphics, Format format, vk::Format vk_format,
                    uint32_t width, uint32_t height) {
	for (auto& entry: s.scratch) {
		if (entry->format == format && entry->image.extent.width == width &&
		    entry->image.extent.height == height) {
			return entry.get();
		}
	}
	auto                entry = std::make_unique<Scratch>();
	entry->format             = format;
	vk::ImageCreateInfo create {};
	create.sType         = vk::StructureType::eImageCreateInfo;
	create.imageType     = vk::ImageType::e2D;
	create.extent        = vk::Extent3D {width, height, 1};
	create.mipLevels     = 1;
	create.arrayLayers   = 1;
	create.format        = vk_format;
	create.tiling        = vk::ImageTiling::eOptimal;
	create.initialLayout = vk::ImageLayout::eUndefined;
	create.usage         = vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst;
	create.sharingMode   = vk::SharingMode::eExclusive;
	create.samples       = vk::SampleCountFlagBits::e1;
	if (!graphics.CreateImage(create, entry->image)) {
		return nullptr;
	}
	vk::ImageViewCreateInfo view_info {};
	view_info.image    = entry->image.image;
	view_info.viewType = vk::ImageViewType::e2D;
	view_info.format   = vk_format;
	view_info.subresourceRange =
	    vk::ImageSubresourceRange {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
	if (graphics.device.createImageView(&view_info, nullptr, &entry->view) !=
	    vk::Result::eSuccess) {
		graphics.DeleteImage(entry->image);
		return nullptr;
	}
	std::printf("Sharpen: scratch copy %ux%u %s (%.1f MiB, kept until exit)\n", width, height,
	            FORMAT_NAMES[static_cast<size_t>(format)],
	            static_cast<double>(width) * height * (format == Format::Rgba16f ? 8.0 : 4.0) /
	                (1024.0 * 1024.0));
	std::fflush(stdout);
	s.scratch.push_back(std::move(entry));
	return s.scratch.back().get();
}

} // namespace

const Config& Setting() {
	static const Config config = ParseConfig(std::getenv("KYTY_SHARPEN"));
	return config;
}

void Prepare(GraphicContext& graphics) {
	const bool prepare_run = PrepareRun(std::getenv("KYTY_PIPELINE_LIST_PREPARE"));
	if (!BuildAtStartup(Enabled(), prepare_run)) {
		return;
	}
	auto&            s = Get();
	std::scoped_lock lock(s.mutex);
	if (s.prepared) {
		return;
	}
	s.prepared       = true;
	const auto begin = std::chrono::steady_clock::now();
	// One build on the opening card's progress unit (a compile only on a cache that lacks it).
	CompileProgress::PrewarmRequested();
	const std::array<vk::DescriptorSetLayoutBinding, 2> bindings {
	    vk::DescriptorSetLayoutBinding {0, vk::DescriptorType::eSampledImage, 1,
	                                    vk::ShaderStageFlagBits::eCompute, nullptr},
	    vk::DescriptorSetLayoutBinding {1, vk::DescriptorType::eStorageImage, 1,
	                                    vk::ShaderStageFlagBits::eCompute, nullptr}};
	vk::DescriptorSetLayoutCreateInfo layout_info {};
	layout_info.flags        = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
	layout_info.bindingCount = static_cast<uint32_t>(bindings.size());
	layout_info.pBindings    = bindings.data();
	const char* failed       = nullptr;
	if (graphics.device.createDescriptorSetLayout(&layout_info, nullptr, &s.set_layout) !=
	    vk::Result::eSuccess) {
		s.set_layout = nullptr;
		failed       = "descriptor set layout";
	}
	if (failed == nullptr) {
		const vk::PushConstantRange  range {vk::ShaderStageFlagBits::eCompute, 0, sizeof(Push)};
		vk::PipelineLayoutCreateInfo info {};
		info.setLayoutCount         = 1;
		info.pSetLayouts            = &s.set_layout;
		info.pushConstantRangeCount = 1;
		info.pPushConstantRanges    = &range;
		if (graphics.device.createPipelineLayout(&info, nullptr, &s.pipeline_layout) !=
		    vk::Result::eSuccess) {
			s.pipeline_layout = nullptr;
			failed            = "pipeline layout";
		}
	}
	// RGBA16F (the 01.019 pass output) and B10G11R11 (the FSR 3.0 upscaled output): two SPIR-V
	// variants of one kernel, built together on the same progress unit.
	const std::array<std::span<const uint32_t>, static_cast<size_t>(Format::Count)> spvs {
	    std::span<const uint32_t> {},
	    std::span<const uint32_t> {GPU_CAS_SHARPEN_SPV, std::size(GPU_CAS_SHARPEN_SPV)},
	    std::span<const uint32_t> {GPU_CAS_SHARPEN_R11_SPV, std::size(GPU_CAS_SHARPEN_R11_SPV)}};
	for (size_t f = 1; f < spvs.size() && failed == nullptr; f++) {
		const auto                        module = CompileSPV(spvs[f], graphics.device);
		vk::PipelineShaderStageCreateInfo stage {};
		stage.stage  = vk::ShaderStageFlagBits::eCompute;
		stage.module = module;
		stage.pName  = "main";
		vk::ComputePipelineCreateInfo create {};
		create.stage  = stage;
		create.layout = s.pipeline_layout;
		if (module == nullptr ||
		    graphics.device.createComputePipelines(nullptr, 1, &create, nullptr, &s.pipeline[f]) !=
		        vk::Result::eSuccess) {
			s.pipeline[f] = nullptr;
			failed        = "compute pipeline";
		}
		if (module != nullptr) {
			graphics.device.destroyShaderModule(module, nullptr);
		}
	}
	CompileProgress::PrewarmFinished();
	const double ms =
	    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
	if (failed != nullptr) {
		std::printf("Sharpen: the %s could not be created: sharpen off\n", failed);
	} else if (!Enabled()) {
		std::printf(
		    "Sharpen: pipeline built for the cache (prepare run, KYTY_SHARPEN off; %.1f ms)\n", ms);
	} else {
		std::printf("Sharpen: CAS %.2f on the game's temporal upscale output, pipeline built at "
		            "start-up (%.1f ms)\n",
		            static_cast<double>(Setting().strength), ms);
	}
	std::fflush(stdout);
}

void NotePassDraw() {
	auto&            s = Get();
	std::scoped_lock lock(s.mutex);
	s.pass_draws++;
}

void NoteSkip(Skip reason) {
	auto&            s = Get();
	std::scoped_lock lock(s.mutex);
	s.skips[static_cast<size_t>(reason)]++;
	SummaryLocked(s);
}

Skip Record(GraphicContext& graphics, vk::CommandBuffer cmd, Image& output, uint64_t shader_hash) {
	auto&            s = Get();
	std::scoped_lock lock(s.mutex);
	const auto       skip = [&](Skip reason) {
		s.skips[static_cast<size_t>(reason)]++;
		SummaryLocked(s);
		return reason;
	};
	const auto&  b      = output.backing;
	const Format format = FormatOf(static_cast<uint32_t>(static_cast<VkFormat>(b.format)));
	if (format != Format::None && s.pipeline[static_cast<size_t>(format)] == nullptr) {
		return skip(Skip::Pipeline);
	}
	const uint32_t width   = b.extent.width;
	const uint32_t height  = b.extent.height;
	const Skip     verdict = OutputEligible(
	    format != Format::None,
	    b.image != nullptr && b.image_type == vk::ImageType::e2D && b.samples == 1 &&
	        b.extent.depth == 1 && b.layers == 1 && b.mip_levels >= 1,
	    static_cast<bool>(b.usage & vk::ImageUsageFlagBits::eStorage), width, height);
	if (verdict != Skip::None) {
		return skip(verdict);
	}
	Scratch* scratch = ScratchFor(s, graphics, format, b.format, width, height);
	if (scratch == nullptr) {
		return skip(Skip::Pipeline);
	}

	// 1. the output -> the scratch copy
	output.Transit(vk::ImageLayout::eTransferSrcOptimal, vk::AccessFlagBits2::eTransferRead, {},
	               cmd);
	Barrier(cmd, scratch->image, vk::ImageLayout::eTransferDstOptimal,
	        vk::PipelineStageFlagBits2::eAllTransfer, vk::AccessFlagBits2::eTransferWrite);
	vk::ImageCopy region {};
	region.srcSubresource = vk::ImageSubresourceLayers {vk::ImageAspectFlagBits::eColor, 0, 0, 1};
	region.dstSubresource = region.srcSubresource;
	region.extent         = vk::Extent3D {width, height, 1};
	cmd.copyImage(b.image, vk::ImageLayout::eTransferSrcOptimal, scratch->image.image,
	              vk::ImageLayout::eTransferDstOptimal, 1, &region);

	// 2. the kernel: the copy -> the output
	Barrier(cmd, scratch->image, vk::ImageLayout::eShaderReadOnlyOptimal,
	        vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderSampledRead);
	ImageViewInfo view_info {};
	view_info.format      = b.format;
	view_info.type        = vk::ImageViewType::e2D;
	view_info.aspect      = vk::ImageAspectFlagBits::eColor;
	view_info.level_count = 1;
	view_info.layer_count = 1;
	view_info.usage       = vk::ImageUsageFlagBits::eStorage;
	const auto storage    = output.FindView(view_info);
	if (storage == nullptr) {
		return skip(Skip::Usage);
	}
	output.Transit(vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderStorageWrite, {}, cmd);
	const vk::DescriptorImageInfo         source {nullptr, scratch->view,
	                                              vk::ImageLayout::eShaderReadOnlyOptimal};
	const vk::DescriptorImageInfo         destination {nullptr, storage, vk::ImageLayout::eGeneral};
	std::array<vk::WriteDescriptorSet, 2> writes {};
	writes[0].dstBinding      = 0;
	writes[0].descriptorCount = 1;
	writes[0].descriptorType  = vk::DescriptorType::eSampledImage;
	writes[0].pImageInfo      = &source;
	writes[1].dstBinding      = 1;
	writes[1].descriptorCount = 1;
	writes[1].descriptorType  = vk::DescriptorType::eStorageImage;
	writes[1].pImageInfo      = &destination;
	cmd.bindPipeline(vk::PipelineBindPoint::eCompute, s.pipeline[static_cast<size_t>(format)]);
	cmd.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, s.pipeline_layout, 0,
	                         static_cast<uint32_t>(writes.size()), writes.data());
	const Push push {width, height, Setting().strength, 0};
	cmd.pushConstants(s.pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
	cmd.dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1);
	output.NoteContentWrite();

	s.sharpened++;
	if (!s.logged_first) {
		s.logged_first = true;
		std::printf("Sharpen: first pass output sharpened (shader %016llx, %ux%u %s, cas "
		            "%.2f, copy + compute %ux%u groups)\n",
		            static_cast<unsigned long long>(shader_hash), width, height,
		            FORMAT_NAMES[static_cast<size_t>(format)],
		            static_cast<double>(Setting().strength), (width + 7u) / 8u, (height + 7u) / 8u);
		std::fflush(stdout);
	}
	SummaryLocked(s);
	return Skip::None;
}

} // namespace Libs::Graphics::Sharpen
