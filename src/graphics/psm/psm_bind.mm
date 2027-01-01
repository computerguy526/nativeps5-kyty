// psm: stage resource binder (psm_bind.h).

#include "graphics/psm/psm_bind.h"
#include "graphics/psm/psm_feedback_early.h"
#include "graphics/psm/psm_merge.h"
#include "graphics/psm/psm_bindplan.h"

#include "graphics/psm/psm.h"
#include "graphics/psm/psm_bindless.h"
#include "graphics/psm/psm_bindless_publish.h"
#include "graphics/psm/psm_bindless_keep.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_dispcap.h"
#include "graphics/psm/psm_fills.h"
#include "graphics/psm/psm_lodstats.h"
#include "graphics/psm/psm_maskcopy.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_records.h"
#include "graphics/psm/psm_settings.h"
#include "graphics/psm/psm_snapinputs.h"
#include "common/guestAddress.h"
#include "graphics/psm/psm_sync.h"
#include "graphics/psm/psm_target.h"
#include "graphics/psm/psm_texture.h"
#include "graphics/shader/recompiler/CodegenOptions.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/BindingLayout.h"
#include "graphics/shader/recompiler/ir/passes/WriteRangeAnalysis.h"
#include "graphics/shader/shaderBindings.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <span>
#include <xxhash.h>

namespace Libs::Graphics::Psm {

namespace {

namespace IR = ShaderRecompiler::IR;
using Kind   = IR::DescriptorBindingKind;

BindStats g_stats; // recording thread
ImageHook g_image_hook = nullptr;

// A read through an unbounded V# (NUM_RECORDS = ~0) binds at most this much.
constexpr uint64_t UnboundedLimit = uint64_t {256} << 20u;
constexpr uint64_t MetadataLimit  = uint64_t {8} << 20u;
// What an instrumented shader counts nothing for.
constexpr uint32_t NoMipCounter = LodStatsReport::NoCounterFlag;

uint64_t NowNs() {
	return ClockNs();
}

template <typename T>
T Decode(const IR::DescriptorValue& value) {
	T result {};
	std::memcpy(&result, value.dwords.data(),
	            std::min<size_t>(sizeof(result), value.dword_count * sizeof(uint32_t)));
	return result;
}

// LDS above Metal's 32 KiB of threadgroup memory lives in a device buffer, one region per workgroup
// of the dispatch (dispatches run one after the other, so they share it). 0 bytes: too large.
id<MTLBuffer> LdsBuffer(const DispatchBind& dispatch, uint64_t& bytes) {
	static id<MTLBuffer> buffer = nil;
	constexpr uint64_t   limit  = uint64_t {512} << 20u;
	const uint64_t region = uint64_t {ShaderRecompiler::LdsStorageRegionDwords(dispatch.lds_dwords)} * 4u;
	const uint64_t groups = uint64_t {dispatch.groups[0]} * dispatch.groups[1] * dispatch.groups[2];
	bytes                 = groups != 0 ? region * groups : uint64_t {64} << 20u;
	if (region == 0 || bytes > limit) {
		bytes = 0;
		return nil;
	}
	if (buffer == nil || buffer.length < bytes) {
		if (buffer != nil) {
			Memory::RemoveResident(buffer); // held until the tick that uses it completed
		}
		const auto size = std::min(std::max(bytes, buffer != nil ? buffer.length * 3 / 2 : bytes), limit);
		buffer = [Device() newBufferWithLength:size
		                               options:MTLResourceStorageModePrivate |
		                                       MTLResourceHazardTrackingModeUntracked];
		buffer.label = @"psm lds";
		Memory::AddResident(buffer);
		PSM_LOG("LDS device buffer: %.1f MiB", static_cast<double>(size) / 1048576.0);
	}
	return buffer;
}

// The stride/swizzle/ADD_TID bits as the resource specialization normalizes them.
uint32_t SpecializedPackedStride(const ShaderBufferResource& descriptor) {
	auto       packed  = descriptor.PackedStride();
	const auto stride  = packed & 0x3fffu;
	const bool swizzle = stride != 0u && ((packed >> 14u) & 1u) != 0u;
	if (stride == 0u) {
		packed &= ~((1u << 14u) | (3u << 16u));
	} else if (!swizzle) {
		packed &= ~(3u << 16u);
	}
	return packed;
}

// The argument slots of a stage's images and samplers, kept for the next draw that binds the same
// ones (draws of one material differ in their buffers). Only stages of which no image is written by
// the GPU, and only while no texture object changes. NPS5_PSM_BIND_MEMO: 0 off, 1 on, 2 everything
// is resolved all the same and compared.
struct ImageMemo {
	const ShaderModule*                         module = nullptr;
	uint64_t                                    stamp = 0;
	std::vector<IR::DescriptorValue>            images, samplers;
	std::vector<void*>                          surfaces; // TouchTexture
	std::vector<std::pair<uint32_t, uint64_t>>  slots;
};
constexpr size_t ImageMemos = 4096;

int64_t ImageMemoMode() {
	static const int64_t mode = EnvInt("NPS5_PSM_BIND_MEMO", 0);
	return mode;
}

// NPS5_PSM_BIND_PLAN (psm_bindplan.h): 0 off, 1 on, 2 shadow (everything is resolved all the same and
// compared with what the plan holds; nothing of the plan is used). Read once; with it on, BIND_MEMO is
// not asked.
int64_t BindPlanMode() {
	static const int64_t mode = [] {
		const auto m = EnvInt("NPS5_PSM_BIND_PLAN", 0);
		if (m < 0 || m > 2) {
			PSM_LOG("bind plan: NPS5_PSM_BIND_PLAN=%lld unknown, off", static_cast<long long>(m));
			return int64_t {0};
		}
		if (m != 0) {
			PSM_LOG("bind plan: mode %lld%s", static_cast<long long>(m), m == 2 ? " (shadow)" : "");
		}
		return m;
	}();
	return mode;
}

// The texture registry as a plan sees it.
struct RegistryWorld {
	uint64_t Global() { return TexturePlanGlobal(); }
	uint64_t SurfaceGen(const void* s) { return TexturePlanSurfaceGen(s); }
	uint64_t AddressGen(uint64_t a) { return TexturePlanAddressGen(a); }
	uint64_t Touch(void* s) { return TexturePlanTouch(s); }
};

BindPlan::Table& PlanTable() {
	static auto* table = new BindPlan::Table(2048); // recording thread; 8,192 plans
	return *table;
}

// The key: the image count, then the image and the sampler descriptor values.
void PlanKey(const IR::ResourceSnapshot& snapshot, std::vector<uint32_t>& key) {
	static_assert(sizeof(IR::DescriptorValue) % 4 == 0);
	constexpr size_t words = sizeof(IR::DescriptorValue) / 4;
	key.resize(1 + (snapshot.images.size() + snapshot.samplers.size()) * words);
	key[0] = static_cast<uint32_t>(snapshot.images.size());
	std::memcpy(key.data() + 1, snapshot.images.data(), snapshot.images.size() * sizeof(IR::DescriptorValue));
	std::memcpy(key.data() + 1 + snapshot.images.size() * words, snapshot.samplers.data(),
	            snapshot.samplers.size() * sizeof(IR::DescriptorValue));
}

// The surfaces of the images of the stage being resolved.
std::vector<void*>& BoundSurfaces() {
	static auto* list = new std::vector<void*>;
	return *list;
}

ImageMemo& ImageMemoOf(const ShaderModule& module, const IR::ResourceSnapshot& snapshot) {
	static_assert(sizeof(IR::DescriptorValue) == 36); // no padding in the hash
	static auto* memos = new std::vector<ImageMemo>(ImageMemos);
	auto hash = XXH3_64bits_withSeed(snapshot.images.data(),
	                                 snapshot.images.size() * sizeof(IR::DescriptorValue),
	                                 reinterpret_cast<uintptr_t>(&module));
	hash      = XXH3_64bits_withSeed(snapshot.samplers.data(),
	                                 snapshot.samplers.size() * sizeof(IR::DescriptorValue), hash);
	return (*memos)[hash % ImageMemos];
}

// The argument slots that BIND_MEMO and a bind plan keep: images and samplers (everything but buffers,
// shader data and the fixed blocks).
bool IsPlanSlot(Kind kind) {
	return !(kind == Kind::Buffers || kind == Kind::UniformBuffers || kind == Kind::Gds ||
	         kind == Kind::BdaPagetable || kind == Kind::FaultBuffer || kind == Kind::FlattenedSrt ||
	         kind == Kind::ShaderData || kind == Kind::MipStats || kind == Kind::SharedMemory);
}

struct Resolver {
	const IR::CompiledShaderInfo& info;
	const IR::ResourceSnapshot&   snapshot;
	StageBindings&                out;
	ArgWriter&                    args;
	const DispatchBind*           dispatch; // null: a draw
	bool                          evaluated = false; // the write ranges, for this stage
	bool                          stable    = true;  // every image so far may be kept (ImageMemo)
	bool                          counts    = false; // the stage counts what it samples (LodStats)
	// NPS5_PSM_BIND_PLAN: what the images resolved to, for a plan (null: no plan is made); plan_ok:
	// every one may be kept.
	std::vector<BindPlan::SurfaceUse>* plan_uses   = nullptr;
	std::vector<BindPlan::Field>*      plan_fields = nullptr;
	bool                               plan_ok     = true;
	bool                          marks     = false; // a vertex stage whose reads are ordered (StageBindings::memory_mark)

	// Guest buffer `index` at argument slot `slot`.
	void Buffer(uint32_t slot, uint32_t index) {
		g_stats.buffers++;
		const auto& resource   = info.info.buffers[index];
		const auto  descriptor = Decode<ShaderBufferResource>(snapshot.buffers[index]);
		const auto  address    = descriptor.Base48();
		auto        size       = descriptor.GetSize();
		if (descriptor.NumRecords() == UINT32_MAX || size > (uint64_t {1} << 32u)) {
			size = std::min(size, UnboundedLimit);
		}
		const auto base       = address & ~uint64_t {3};
		const auto adjustment = static_cast<uint32_t>(address - base);
		// Ordered: it may commit and wait; ResolveStage then resolves the stage again.
		static const bool laps    = Memory::ResolveLaps(); // NPS5_PSM_RESOLVE_LAPS (off)
		const uint64_t    lookup0 = laps ? NowNs() : 0;
		const auto ref = address != 0 && size != 0 ? Memory::ResolveOrdered(base, size + adjustment)
		                                           : Memory::BufferRef {};
		if (laps) Memory::CountResolve(Memory::ResolveCount::LookupNs, NowNs() - lookup0);
		if (!ref || ref.size <= adjustment) {
			Null(slot, index);
			return;
		}
		// Whole dwords: the shader bounds-checks in dwords. A read-only binding keeps its last
		// partial dword.
		const auto bytes = resource.written ? ref.size & ~uint64_t {3} : (ref.size + 3u) & ~uint64_t {3};
		// NPS5_PSM_SNAP_INPUTS (psm_snapinputs.h, off): a copy of the bytes as they are now.
		static const SnapInputs snap = SnapInputs::Parse(std::getenv("NPS5_PSM_SNAP_INPUTS"), std::getenv("NPS5_PSM_SNAP_BYTES"));
		if (snap.On() && dispatch == nullptr && !resource.written && snap.Wants(info.shader_hash, ref.size)) [[unlikely]] {
			std::vector<uint8_t> copy(std::max<uint64_t>(bytes, 4u), 0);
			std::memcpy(copy.data(), Guest::Ptr<const void>(base), ref.size);
			const auto up = Memory::Upload(copy.data(), copy.size(), 16);
			if (up.buffer != nil) {
				static uint64_t snapped = 0;
				if ((snapped++ & 0xffffu) == 0) {
					PSM_LOG("snap inputs: %llu buffers copied (last: shader %016llx, %llu bytes)", static_cast<unsigned long long>(snapped),
					        static_cast<unsigned long long>(info.shader_hash), static_cast<unsigned long long>(ref.size));
				}
				args.Buffer(slot, up.gpu_address, copy.size());
				PackOffset(index, adjustment);
				Sync::NoteGpuRead(base, ref.size);
				return;
			}
		}
		args.Buffer(slot, ref.gpu_address, std::max<uint64_t>(bytes, 4u));
		if (DispCap::Noting()) [[unlikely]] { // NPS5_PSM_DISPCAP (psm_dispcap.h)
			DispCap::NoteBuffer(slot, base, std::max<uint64_t>(bytes, 4u), resource.written, snapshot.buffers[index].dwords.data());
		}
		if (Merge::Noting()) [[unlikely]] { // KYTY_DISPATCH_MERGE (psm_merge.h)
			Merge::NoteBuffer(base, std::max<uint64_t>(bytes, 4u), resource.written);
		}
		PackOffset(index, adjustment);
		if (marks) {
			out.memory_mark.Take(Sync::WriteMark(base, ref.size));
		}
		// (The foliage lever leaves a vertex program's stores out, psm_foliage.h: its binding still
		// says written, the function writes nothing.)
		if (resource.written && (out.writes_memory || info.stage != ShaderType::Vertex)) {
			const uint64_t notes0 = laps ? NowNs() : 0;
			NoteWrites(index, descriptor, address, ref.size - adjustment);
			if (dispatch != nullptr) {
				Records::NoteBuffer(index, address, ref.size - adjustment);
			}
			if (laps) Memory::CountResolve(Memory::ResolveCount::NotesNs, NowNs() - notes0);
			// Kyty's rule for metadata fills: no read-modify-write, no XOR (a hash, not a fill).
			if (dispatch != nullptr && !resource.read && !info.info.has_bitwise_xor &&
			    IsMetadataRange(base, ref.size)) {
				const bool uniform = snapshot.uniform_fill.kind == IR::UniformFillKind::Buffer &&
				                     snapshot.uniform_fill.resource == index;
				// Metadata is small. A larger binding that is not known to be filled whole (a heap, a
				// queue of a whole scene) says nothing about metadata that lies in it too.
				// NPS5_PSM_META_MASKCOPY (off): a masked-copy kernel says itself what it writes (psm_maskcopy.h).
				if (!dispatch->fill && !uniform && MaskCopyWrite(index, base, ref.size)) {
					return;
				}
				if (!dispatch->fill && !uniform && ref.size > MetadataLimit) {
					return;
				}
				if (static int logged = 0; !dispatch->fill && !uniform && logged < 24) {
					logged++;
					PSM_LOG("metadata writer: cs %016llx, %ux%ux%u groups, buffer %u, stride %u x %u",
					        static_cast<unsigned long long>(info.shader_hash), dispatch->groups[0],
					        dispatch->groups[1], dispatch->groups[2], index, descriptor.Stride(),
					        descriptor.NumRecords());
				}
				static const bool copies = EnvBool("NPS5_PSM_META_COPY", true);
				if (copies && !dispatch->fill && !uniform && ReadsMetadata(ref.size)) {
					NoteMetadataWrite(base, ref.size, true, 0xffffffffu); // a copy: no clear, and none pending
				} else {
					NoteMetadataWrite(base, ref.size, dispatch->fill || uniform,
					                  dispatch->fill ? dispatch->fill_word : snapshot.uniform_fill.value);
				}
			}
		} else {
			Sync::NoteGpuRead(base, ref.size);
			if (dispatch != nullptr && Fills::PrefillActive()) [[unlikely]] {
				if (const auto scratch = Fills::Prefill(info, index, bytes); scratch != 0) {
					args.Buffer(slot, scratch, std::max<uint64_t>(bytes, 4u));
				}
			}
		}
	}

	// True: the kernel is one of NPS5_PSM_META_MASKCOPY's and its write was noted - count elements, each piece of metadata
	// with the word that the source holds for it - instead of a write of an unknown word to the whole binding.
	[[nodiscard]] bool MaskCopyWrite(uint32_t index, uint64_t base, uint64_t size) const {
		const auto& rules = MaskCopy::EnvRules();
		static const bool said = [&rules] {
			uint32_t rejected = 0;
			(void)MaskCopy::EnvRules(&rejected);
			if (rejected != 0 || !rules.empty()) {
				PSM_LOG("metadata: masked-copy rules %zu, left out %u", rules.size(), rejected);
			}
			return true;
		}();
		(void)said;
		if (rules.empty()) {
			return false;
		}
		const auto* rule = MaskCopy::Find(rules, info.shader_hash, index);
		if (rule == nullptr || rule->src >= info.info.buffers.size() || info.info.buffers[rule->src].written) {
			return false;
		}
		const auto w = MaskCopy::Decide(*rule, snapshot.flattened_srt, size / 4u, 0);
		if (!w.known) {
			return false;
		}
		const auto source = Decode<ShaderBufferResource>(snapshot.buffers[rule->src]);
		uint32_t   word   = 0;
		const bool read   = w.fill && source.Base48() != 0 && Memory::Read(source.Base48(), &word, sizeof(word));
		uint32_t   noted  = 0;
		if (w.fill && read && w.bytes != 0) {
			NoteMetadataWrite(base, w.bytes, true, word);
		} else if (!w.fill && w.bytes != 0) {
			noted = NoteMetadataCopy(base, w.bytes, source.Base48(), w.mask);
		}
		// (A fill whose word could not be read, a piece that wraps in the source: the ranges keep their state.)
		static const int64_t lines = EnvInt("NPS5_PSM_META_MASKCOPY_LOG", 0);
		if (static int64_t logged = 0; logged < lines) {
			logged++;
			PSM_LOG("metadata maskcopy f%llu: cs %016llx 0x%llx+0x%llx of 0x%llx %s word %08x%s mask %08x src 0x%llx pieces %u",
			        static_cast<unsigned long long>(GetCounters().presents.load(std::memory_order_relaxed)),
			        static_cast<unsigned long long>(info.shader_hash), static_cast<unsigned long long>(base),
			        static_cast<unsigned long long>(w.bytes), static_cast<unsigned long long>(size), w.fill ? "fill" : "copy", word,
			        w.fill && !read ? " (not read)" : "", w.mask, static_cast<unsigned long long>(source.Base48()), noted);
		}
		return true;
	}

	// Whether the stage reads metadata of about `size` bytes: what it writes to other metadata is a
	// copy or a conversion of that, not a clear (Kyty's rule: UpdateComputeMetaClears).
	// NPS5_PSM_META_COPY=0: it counts as one.
	[[nodiscard]] bool ReadsMetadata(uint64_t size) const {
		for (size_t i = 0; i < info.info.buffers.size(); i++) {
			if (info.info.buffers[i].written) {
				continue;
			}
			const auto source = Decode<ShaderBufferResource>(snapshot.buffers[i]);
			if (source.Base48() != 0 && source.GetSize() <= 2u * size &&
			    IsMetadataRange(source.Base48(), source.GetSize())) {
				return true;
			}
		}
		return false;
	}

	// The guest bytes the stage can write through buffer `index` (the recompiler's write-range
	// proof), or the whole binding: what a version bump, a readback wait and a hazard cover.
	void NoteWrites(uint32_t index, const ShaderBufferResource& descriptor, uint64_t address,
	                uint64_t size) {
		static IR::WriteRangeEvaluator         evaluator;
		static std::vector<IR::WriteRangeSpan> spans;
		const auto*                            entry = info.write_ranges.Find(index);
		if (entry != nullptr && entry->bounded &&
		    SpecializedPackedStride(descriptor) == entry->packed_stride) {
			if (!evaluated) {
				evaluated = true;
				IR::WriteRangeInputs inputs {.user_data     = snapshot.user_data,
				                             .flattened_srt = snapshot.flattened_srt};
				if (dispatch != nullptr && dispatch->groups[0] != 0) {
					inputs.groups     = {dispatch->groups[0], dispatch->groups[1], dispatch->groups[2]};
					inputs.has_groups = true;
				}
				evaluator.Evaluate(info.write_ranges, inputs);
			}
			if (evaluator.Spans(info.write_ranges, index, size, spans)) {
				for (const auto& span: spans) {
					Sync::NoteGpuWrite(address + span.begin, span.end - span.begin);
				}
				g_stats.narrowed++;
				return;
			}
		}
		g_stats.whole_writes++;
		g_stats.whole_write_bytes += size;
		Sync::NoteGpuWrite(address, size);
	}

	void Null(uint32_t slot, uint32_t index) {
		const auto null = Memory::Null();
		out.null_buffers++;
		g_stats.null_buffers++;
		args.Buffer(slot, null.gpu_address, 16);
		if (DispCap::Noting()) [[unlikely]] {
			DispCap::NoteNull(slot);
		}
		if (ShaderRecompiler::GetCodegenOptions().null_buffer_share) {
			PackOffset(index, ShaderRecompiler::NullBufferMarkerOffset);
		}
	}

	void PackOffset(uint32_t index, uint32_t offset) {
		const auto dword = info.bindings.memory_offset_dword + index / 4u;
		if (dword < out.shader_data.size()) {
			out.shader_data[dword] |= offset << ((index % 4u) * 8u);
		}
	}

	void Images(const SlotBinding& binding, std::span<const uint32_t> resources) {
		uint32_t previous = UINT32_MAX, mip = 0;
		for (uint32_t i = 0; i < binding.count && i < resources.size(); i++) {
			const auto index = resources[i];
			mip              = index == previous ? mip + 1 : 0;
			previous         = index;
			g_stats.images++;
			const auto& resource = info.info.images[index];
			auto        words    = snapshot.images[index].dwords;
			auto        use      = ViewUseOf(resource);
			if (resource.mip_mode == IR::ImageMipMode::Dynamic) {
				// One view per level: BASE_LEVEL = LAST_LEVEL = base + mip.
				const auto base  = (words[3] >> 12u) & 0xfu;
				const auto last  = (words[3] >> 16u) & 0xfu;
				const auto level = std::min(base + mip, std::max(base, last));
				words[3]         = (words[3] & ~0xff000u) | (level << 12u) | (level << 16u);
				use.mip_dynamic  = false;
			}
			TextureRef ref;
			if (g_image_hook != nullptr && dispatch == nullptr && g_image_hook(info, index, ref)) [[unlikely]] {
				// (the hook's texture)
				plan_ok = false;
			} else if (dispatch != nullptr || !Fills::StandInActive() ||
			    !Fills::StandIn(info, index, words.data(), use, ref)) {
				ref = GetTexture(words.data(), use);
			}
			std::memcpy(&args.slots[binding.slot + i], &ref.resource_id, sizeof(uint64_t));
			if (DispCap::Noting()) [[unlikely]] {
				DispCap::NoteImage(binding.slot + i, ref.texture, resource.written, words.data());
			}
			if (counts && index < info.bindings.mip_stats_count) {
				const auto dword = info.bindings.MipStatsOffsetDword() + index;
				out.shader_data[dword] = LodStats::Field(
				    snapshot.images[index].dwords.data(), ref.first_level, LodStats::CountClamped());
				if (plan_fields != nullptr) {
					plan_fields->push_back({dword, out.shader_data[dword]});
				}
			}
			if (plan_uses != nullptr) {
				plan_ok &= ref.plannable;
				BindPlan::SurfaceUse use;
				use.surface = ref.surface;
				if (ref.surface != nullptr) {
					use.gen    = TexturePlanSurfaceGen(ref.surface);
					use.serial = ref.version;
				} else {
					use.address = TextureAddressOf(words.data());
					use.gen     = TexturePlanAddressGen(use.address);
				}
				plan_uses->push_back(use);
			}
			stable &= ref.stable;
			if (ref.surface != nullptr && ImageMemoMode() != 0) {
				BoundSurfaces().push_back(ref.surface);
			}
			out.writes_images |= resource.written;
			if (ref.target) {
				out.reads_images = true; // only images the GPU writes order passes
				if (resource.written) {
					Sync::NoteImage((__bridge const void*)ref.base, true); // (read: NoteSampled says so)
				}
				const auto encoder = Sync::EncoderSerial();
				NoteSampled(ref.base); // ends a feedback loop's pass, makes a pending clear
				out.images_mark = std::max(out.images_mark, Sync::EncoderSerial() == encoder ? ref.mark
				                                                                            : Sync::ImageWriteMark());
			}
			if (Sync::TrackImages() && ref.target && ref.base != nil) {
				out.gpu_images.emplace_back(ref.base,
				                            resource.written ? MTLResourceUsageRead | MTLResourceUsageWrite
				                                             : MTLResourceUsageRead);
			}
			if (Sync::ConcurrentCompute() && dispatch != nullptr && ref.base != nil) {
				Sync::NoteImageAccess(reinterpret_cast<uint64_t>((__bridge const void*)ref.base), resource.written);
			}
		}
	}

	void Samplers(const SlotBinding& binding, std::span<const uint32_t> resources) {
		for (uint32_t i = 0; i < binding.count && i < resources.size(); i++) {
			g_stats.samplers++;
			const auto& resource = info.info.samplers[resources[i]];
			auto        words    = resource.snapshot_index < snapshot.samplers.size()
			                           ? snapshot.samplers[resource.snapshot_index].dwords
			                           : std::array<uint32_t, 8> {};
			if (!resource.depth_compare) {
				words[0] &= ~(0x7u << 12u);
			}
			args.Resource(binding.slot + i, GetSamplerId(words.data(), resource.force_point_filtering));
			if (DispCap::Noting()) [[unlikely]] {
				DispCap::NoteSampler(binding.slot + i, SamplerDescriptor(words.data(), resource.force_point_filtering));
			}
		}
	}

	void Upload(uint32_t slot, std::span<const uint32_t> words) {
		if (DispCap::Noting()) [[unlikely]] {
			DispCap::NoteUpload(slot, words);
		}
		if (words.empty()) {
			const auto null = Memory::Null();
			args.Buffer(slot, null.gpu_address, 16);
			return;
		}
		const auto ref = Memory::Upload(words.data(), words.size_bytes(), 16);
		args.Buffer(slot, ref.gpu_address, words.size_bytes());
	}

	void Plain(uint32_t slot, id<MTLBuffer> buffer) {
		args.Buffer(slot, buffer.gpuAddress, buffer.length);
		if (DispCap::Noting()) [[unlikely]] {
			DispCap::NotePlain(slot, buffer);
		}
	}
};

} // namespace

bool BindlessEnabled() noexcept {
	static const bool enabled =
	    Settings::Bindless(std::getenv("NPS5_PSM_BINDLESS"), std::getenv("KYTY_BINDLESS"));
	return enabled;
}

// Set 1 of a stage that samples bindless images: its flattened SRT, with the heaps' words patched.
static std::span<const uint32_t> PrepareBindless(const IR::CompiledShaderInfo& info,
                                                 const IR::ResourceSnapshot&   snapshot,
                                                 StageBindings&                out) {
	static auto* table = [] {
		const BindlessTable::Host host {
		    .tick      = Sync::CurrentTick,
		    .completed = Sync::KnownGpuTick,
		    .read      = Memory::Read,
		    .texture   = [](const uint32_t* words, const ViewUse& use) { return GetTexture(words, use); },
		    .numeric   = Prospero::SampledTextureNumericClass,
		    .view      = ViewUseOf,
		    .resident  = [](id<MTLAllocation> a) { Memory::AddResident(a, Memory::ResidencyClass::Static); },
		    .residency_dirty  = Memory::ResidencyDirty,
		    .commit_residency = Memory::CommitNewResidents,
		    .plan_global      = [] { return TexturePlanGlobal(); },
		    .surface_gen      = [](const void* s) { return TexturePlanSurfaceGen(s); },
		    .touch            = [](void* s) { return TexturePlanTouch(s); },
		    .version          = BindlessSameTick::ParseMode(std::getenv("NPS5_PSM_BINDLESS_SAME_TICK")) == 1
		                            ? +[](uint64_t a, uint64_t size) { return Memory::Version(a, size); }
		                            : nullptr,
		    .bytes            = BindlessSameTick::ParseMode(std::getenv("NPS5_PSM_BINDLESS_SAME_TICK")) == 2
		                            ? +[](uint64_t a, uint64_t size) -> const void* {
			                              return Memory::IsMapped(a, size) ? LibKernel::Memory::GuestReadPtr(a, size) : nullptr;
		                              }
		                            : nullptr};
		BindlessTable::Options options;
		options.eager  = static_cast<uint32_t>(std::clamp<int64_t>(EnvInt("NPS5_PSM_BINDLESS_EAGER", 256), 0, 65536));
		// NPS5_PSM_FEEDBACK_DROP=1: pixel programs raise no feedback, so a key only a pixel program samples is found by resolving
		// its heap whole (psm_feedback_early.h DropFeedback).
		if (FeedbackEarly::ParseOn(std::getenv("NPS5_PSM_FEEDBACK_DROP"))) options.eager = UINT32_MAX;
		options.budget = static_cast<uint32_t>(std::clamp<int64_t>(EnvInt("NPS5_PSM_BINDLESS_BUDGET", 256), 1, 65536));
		const auto publish     = BindlessPublish::ParseMode(std::getenv("NPS5_PSM_BINDLESS_RESIDENT_FIRST")); // (default 1)
		options.resident_first = publish != BindlessPublish::Mode::Count;
		options.publish_batch  = BindlessPublish::Batched(publish);
		options.copy_first     = publish == BindlessPublish::Mode::CopyFirst; // =3 (off: in place)
		if (options.copy_first) {
			PSM_LOG("bindless: NPS5_PSM_BINDLESS_RESIDENT_FIRST=3: a word that waits for the residency commit goes into a new copy "
			        "of its region while an older tick may still run");
		}
		options.bulk = BindlessBulk::Enabled(std::getenv("NPS5_PSM_BINDLESS_BULK")); // (psm_bindless_bulk.h, off)
		options.keep = BindlessKeep::ParseMode(std::getenv("NPS5_PSM_BINDLESS_KEEP")); // (psm_bindless_keep.h, off)
		options.same_tick = host.version != nullptr ? 1 : host.bytes != nullptr ? 2 : 0; // NPS5_PSM_BINDLESS_SAME_TICK (off)
		if (options.same_tick != 0) {
			PSM_LOG("bindless: NPS5_PSM_BINDLESS_SAME_TICK=%d: a heap checked again in a tick with the same span %s is not read again",
			        options.same_tick, options.same_tick == 1 ? "version" : "bytes");
		}
		options.volumes_as_arrays = ShaderRecompiler::GetCodegenOptions().bindless_3d_as_array;
		options.runtime_int       = ShaderRecompiler::GetCodegenOptions().runtime_int_images;
		PSM_LOG("bindless images: table made");
		return new BindlessTable(Device(), host, options); // never destroyed
	}();
	static std::vector<uint32_t>       srt;
	static std::vector<id<MTLTexture>> targets;
	const auto start = NowNs();
	srt = snapshot.flattened_srt;
	targets.clear();
	table->Prepare(snapshot.bindless_heaps, info.info.images, srt, targets);
	g_stats.bindless_ns += NowNs() - start;
	g_stats.bindless_stages++;
	out.bindless = table;
	for (id<MTLTexture> base: targets) {
		out.reads_images = true;
		out.images_mark  = UINT64_MAX; // not known
		NoteSampled(base);
		if (Sync::TrackImages()) {
			out.gpu_images.emplace_back(base, MTLResourceUsageRead);
		}
	}
	static uint64_t logged = 0;
	if (const auto tick = Sync::CurrentTick(); tick >= logged) {
		logged       = tick + 1000;
		const auto s = table->GetStats();
		PSM_LOG("bindless: %llu stages, %u heaps, %u keys, %u slots, %u words; lookups %llu flagged %llu "
		        "requests %llu changed %llu versions %llu idle %llu full %llu evicted %llu | publish in flight: hazards %llu "
		        "commits %llu batched %llu copies %llu | keep %d: kept %llu checked %llu wrong %llu | T# reads: alone %llu clusters %llu "
		        "(%llu keys) bulk %d | same tick %d: skipped %llu of %llu updates",
		        static_cast<unsigned long long>(s.stages), s.heaps, s.keys, s.slots, s.used,
		        static_cast<unsigned long long>(s.lookups), static_cast<unsigned long long>(s.flagged),
		        static_cast<unsigned long long>(s.requests), static_cast<unsigned long long>(s.changed),
		        static_cast<unsigned long long>(s.versions), static_cast<unsigned long long>(s.idle),
		        static_cast<unsigned long long>(s.full),
		        static_cast<unsigned long long>(s.evicted), static_cast<unsigned long long>(s.publish_hazards),
		        static_cast<unsigned long long>(s.publish_commits), static_cast<unsigned long long>(s.publish_batched),
		        static_cast<unsigned long long>(s.publish_copies),
		        table->GetOptions().keep,
		        static_cast<unsigned long long>(s.kept), static_cast<unsigned long long>(s.keep_checked),
		        static_cast<unsigned long long>(s.keep_wrong), static_cast<unsigned long long>(s.read_keys),
		        static_cast<unsigned long long>(s.read_clusters), static_cast<unsigned long long>(s.read_clustered),
		        table->GetOptions().bulk ? 1 : 0, table->GetOptions().same_tick,
		        static_cast<unsigned long long>(s.same_tick_skips), static_cast<unsigned long long>(s.updates));
	}
	return srt;
}

static bool ResolveOnce(const ShaderStageRuntime& stage, const ShaderModule& module,
                        StageBindings& out, const DispatchBind* dispatch) {
	const auto start = NowNs();
	g_stats.stages++;
	out.module         = &module;
	out.push_start     = UINT32_MAX;
	out.args           = nil;
	out.args_offset    = 0;
	out.reads_images   = false;
	out.images_mark    = 0;
	out.has_images     = module.refl.uses_bindless;
	out.memory_mark    = {};
	out.reads_pointers = module.refl.uses_bda;
	out.writes_images  = false;
	out.shares_memory  = false;
	out.null_buffers   = 0;
	out.unsupported    = 0;
	out.unknown_access = false;
	out.counts_levels  = false;
	out.writes_memory  = module.refl.writes_memory;
	out.shader_data.clear();
	out.gpu_images.clear();
	out.bindless = nullptr;
	if (!stage) {
		return false;
	}
	const auto& info     = *stage.program;
	const auto& snapshot = *stage.resources;
	const auto& layout   = info.bindings;
	out.unknown_access   = info.info.bda_writes || info.has_address_writes;
	std::span<const uint32_t> flattened_srt = snapshot.flattened_srt;
	if (module.refl.uses_bindless) {
		if (!BindlessEnabled()) {
			Unsupported("bindless images");
			return false;
		}
		flattened_srt = PrepareBindless(info, snapshot, out);
	}

	// Shader data: user SGPRs, dispatch extents, buffer base adjustments, mip statistics fields.
	out.shader_data.reserve(layout.ShaderDataDwords());
	for (const auto reg: layout.user_data_registers) {
		const auto index = reg - info.user_data_base;
		out.shader_data.push_back(index < snapshot.user_data.size() ? snapshot.user_data[index] : 0u);
	}
	out.shader_data.resize(layout.ShaderDataDwords());
	if (dispatch != nullptr && layout.dispatch_thread_dword != IR::PushData::NoStart &&
	    layout.dispatch_thread_dword + 3u <= out.shader_data.size()) {
		std::copy_n(dispatch->threads, 3, out.shader_data.begin() + layout.dispatch_thread_dword);
	}
	// KYTY_CALL_TARGET_SLOTS: this dispatch's callee addresses (a slot without one stays 0: no
	// target pair is 0, so its compare never matches).
	if (dispatch != nullptr && layout.call_target_dword != IR::PushData::NoStart &&
	    layout.call_target_dword + layout.call_target_dwords <= out.shader_data.size()) {
		const auto n = std::min<size_t>(layout.call_target_dwords, dispatch->call_targets.size());
		std::copy_n(dispatch->call_targets.begin(), n, out.shader_data.begin() + layout.call_target_dword);
	}
	for (uint32_t i = 0; i < layout.mip_stats_count; i++) {
		out.shader_data[layout.MipStatsOffsetDword() + i] = NoMipCounter;
	}
	if (layout.UsesPushData()) {
		out.push_start = layout.push_data_start_dword;
	}

	const auto& refl = module.refl;
	if (refl.slot_count != 0) {
		const auto bytes = std::max<uint64_t>(refl.ArgBytes(), 16);
		const auto block = Memory::Alloc(bytes, 16);
		if (block.buffer == nil) {
			Unsupported("argument buffer allocation");
			return false;
		}
		g_stats.arg_bytes += bytes;
		out.args        = block.buffer;
		out.args_offset = block.offset;
		ArgWriter args(refl, block.cpu, block.gpu_address);
		Resolver  resolver {info, snapshot, out, args, dispatch};
		resolver.marks = dispatch == nullptr && info.stage != ShaderType::Pixel && Sync::TracksWrites();
		out.has_images |= !snapshot.images.empty();
		resolver.counts = out.counts_levels = LodStats::Enabled() && layout.mip_stats_count != 0 &&
		                                      std::any_of(refl.bindings.begin(), refl.bindings.end(),
		                                                  [](const auto& b) { return b.kind == Kind::MipStats; });
		// Images and samplers as an earlier draw of this tick bound them.
		ImageMemo* memo  = nullptr;
		bool       known = false;
		uint64_t   stamp = 0;
		if (ImageMemoMode() != 0 && BindPlanMode() == 0 && dispatch == nullptr && !module.refl.uses_bindless &&
		    !resolver.counts &&
		    !snapshot.images.empty()) {
			memo  = &ImageMemoOf(module, snapshot);
			stamp = TextureStamp();
			known = stamp != 0 && memo->module == &module && memo->stamp == stamp &&
			        memo->images == snapshot.images && memo->samplers == snapshot.samplers;
			if (known) {
				for (auto* surface: memo->surfaces) {
					TouchTexture(surface);
				}
				known = TextureStamp() == stamp; // else one of them has another texture now
				stamp = TextureStamp();
			}
			BoundSurfaces().clear();
			g_stats.memo_asked++;
			if (known) {
				g_stats.memo_hits++;
				for (const auto& [slot, value]: memo->slots) {
					args.slots[slot] = value;
				}
			}
		}
		// NPS5_PSM_BIND_PLAN: images and samplers as a plan holds them.
		const auto plan_mode = BindPlanMode();
		const bool lap       = plan_mode != 0 && dispatch == nullptr && !module.refl.uses_bindless &&
		                       !snapshot.images.empty() && !Fills::StandInActive();
		uint64_t   image_ns  = 0;
		BindPlan::Entry* plan      = nullptr;
		bool             plan_held = false;
		uint64_t         plan_hash = 0, plan_global = 0;
		static auto*     plan_key    = new std::vector<uint32_t>;
		static auto*     plan_uses   = new std::vector<BindPlan::SurfaceUse>;
		static auto*     plan_fields = new std::vector<BindPlan::Field>;
		if (lap) {
			const auto t0 = NowNs();
			g_stats.plan_asked++;
			g_stats.plan_counting += resolver.counts ? 1 : 0;
			PlanKey(snapshot, *plan_key);
			plan_hash   = XXH3_64bits_withSeed(plan_key->data(), plan_key->size() * 4u,
			                                   reinterpret_cast<uintptr_t>(&module));
			plan_global = TexturePlanGlobal();
			plan        = PlanTable().Find(plan_hash, &module, *plan_key);
			if (plan != nullptr) {
				g_stats.plan_found++;
				if (plan->aux != 0 && plan->aux == TextureStamp()) {
					g_stats.plan_memo_rule++;
				}
				RegistryWorld world;
				plan_held = BindPlan::Holds(*plan, world);
				if (plan_held && g_image_hook != nullptr) { // the hook may take an image now
					for (uint32_t i = 0; i < info.info.images.size() && plan_held; i++) {
						TextureRef ignored;
						plan_held = !g_image_hook(info, i, ignored);
					}
				}
			}
			if (plan_held) {
				g_stats.plan_held++;
				if (plan_mode == 1) {
					for (const auto& [slot, value]: plan->slots) {
						args.slots[slot] = value;
					}
					for (const auto& field: plan->fields) {
						out.shader_data[field.dword] = field.value;
					}
				}
			} else {
				plan = nullptr;
			}
			plan_uses->clear();
			plan_fields->clear();
			resolver.plan_uses   = plan_uses;
			resolver.plan_fields = plan_fields;
			g_stats.plan_cost_ns += NowNs() - t0;
		}
		const bool reuse  = (known && ImageMemoMode() != 2) || (plan_held && plan_mode == 1);
		bool       differ = false;
		// Shader data last: the buffers pack their base adjustments into it.
		const SlotBinding* shader_data = nullptr;
		for (const auto& binding: refl.bindings) {
			if (DispCap::Noting()) [[unlikely]] {
				DispCap::NoteBinding(static_cast<uint32_t>(binding.kind), binding.slot);
			}
			const auto* source    = IR::FindBinding(layout, binding.kind);
			const auto  resources = source != nullptr ? std::span<const uint32_t>(source->resources)
			                                          : std::span<const uint32_t> {};
			switch (binding.kind) {
				case Kind::Buffers:
				case Kind::UniformBuffers:
					for (uint32_t i = 0; i < binding.count && i < resources.size(); i++) {
						resolver.Buffer(binding.slot + i, resources[i]);
					}
					break;
				case Kind::Samplers:
					if (!reuse) {
						const auto t0 = lap ? NowNs() : 0;
						resolver.Samplers(binding, resources);
						image_ns += lap ? NowNs() - t0 : 0;
					}
					break;
				case Kind::Gds:
					resolver.Plain(binding.slot, Sync::GdsBuffer());
					Sync::NoteGdsUse();
					out.memory_mark.Take(Sync::MemoryMark());
					out.shares_memory = true;
					break;
				case Kind::BdaPagetable: resolver.Plain(binding.slot, Memory::BdaPageTable()); break;
				case Kind::FaultBuffer: resolver.Plain(binding.slot, Memory::BdaFaultBuffer()); break;
				case Kind::FlattenedSrt: resolver.Upload(binding.slot, flattened_srt); break;
				case Kind::ShaderData: shader_data = &binding; break;
				case Kind::MipStats: {
					if (resolver.counts) {
						args.Buffer(binding.slot, LodStats::CounterAddress(), LodStats::CounterBytes);
						break;
					}
					const auto null = Memory::Null();
					args.Buffer(binding.slot, null.gpu_address, null.size);
					if (DispCap::Noting()) [[unlikely]] {
						DispCap::NoteNull(binding.slot);
					}
					break;
				}
				case Kind::SharedMemory: {
					uint64_t   lds_bytes = 0;
					const auto lds       = dispatch != nullptr ? LdsBuffer(*dispatch, lds_bytes) : nil;
					if (lds == nil) {
						Unsupported("LDS device buffer too large");
						return false;
					}
					args.Buffer(binding.slot, lds.gpuAddress, lds_bytes);
					if (DispCap::Noting()) [[unlikely]] {
						DispCap::NoteLds(binding.slot, lds_bytes);
					}
					out.shares_memory = true;
					break;
				}
				default:
					if (!reuse) {
						const auto t0 = lap ? NowNs() : 0;
						resolver.Images(binding, resources);
						image_ns += lap ? NowNs() - t0 : 0;
					}
					break;
			}
		}
		if (lap && !reuse) {
			g_stats.plan_image_ns += image_ns;
			if (plan != nullptr) { // =2: what the plan holds against what was resolved
				g_stats.plan_compared++;
				bool same = true;
				for (const auto& [slot, value]: plan->slots) {
					same &= args.slots[slot] == value;
				}
				for (const auto& field: plan->fields) {
					same &= out.shader_data[field.dword] == field.value;
				}
				if (same) {
					g_stats.plan_held_image_ns += image_ns;
				} else {
					RegistryWorld world;
					if (!BindPlan::GensHold(*plan, world)) {
						g_stats.plan_raced++; // the resolve itself moved the registry
					} else if (g_stats.plan_wrong++ < 16) {
						PSM_LOG("bind plan: WRONG: shader %016llx plan %llu binds other images or fields than it holds",
						        static_cast<unsigned long long>(module.key), static_cast<unsigned long long>(plan->uid));
					}
				}
			}
			// A new plan: every image may be kept, and nothing moved while they were resolved.
			bool moved = plan_global == 0 || TexturePlanGlobal() != plan_global;
			for (size_t i = 0; i < plan_uses->size() && !moved; i++) {
				const auto& use = (*plan_uses)[i];
				moved = (use.surface != nullptr ? TexturePlanSurfaceGen(use.surface)
				                                : TexturePlanAddressGen(use.address)) != use.gen;
			}
			if (!resolver.plan_ok) {
				g_stats.plan_unstable++;
			} else if (moved) {
				g_stats.plan_moved++;
			} else {
				g_stats.plan_recorded++;
				auto& entry  = PlanTable().Insert(plan_hash, &module, *plan_key);
				entry.global = plan_global;
				entry.aux    = TextureStamp();
				entry.surfaces.assign(plan_uses->begin(), plan_uses->end());
				entry.fields.assign(plan_fields->begin(), plan_fields->end());
				for (const auto& binding: refl.bindings) {
					if (IsPlanSlot(binding.kind)) {
						for (uint32_t i = 0; i < binding.count; i++) {
							entry.slots.emplace_back(binding.slot + i, args.slots[binding.slot + i]);
						}
					}
				}
			}
		}
		if (known && !reuse) { // NPS5_PSM_BIND_MEMO=2
			for (const auto& [slot, value]: memo->slots) {
				differ |= args.slots[slot] != value;
			}
			if (differ && g_stats.memo_wrong++ < 16) {
				PSM_LOG("bind memo: shader %016llx binds other images than it did before",
				        static_cast<unsigned long long>(module.key));
			}
		}
		if (memo != nullptr && !reuse) {
			memo->module = nullptr;
			// Nothing moved while they were resolved: they hold until something does.
			if (resolver.stable && stamp != 0 && stamp == TextureStamp()) {
				memo->module   = &module;
				memo->stamp    = stamp;
				memo->surfaces = BoundSurfaces();
				memo->images   = snapshot.images;
				memo->samplers = snapshot.samplers;
				memo->slots.clear();
				for (const auto& binding: refl.bindings) {
					if (!IsPlanSlot(binding.kind)) {
						continue;
					}
					for (uint32_t i = 0; i < binding.count; i++) {
						memo->slots.emplace_back(binding.slot + i, args.slots[binding.slot + i]);
					}
				}
			}
		}
		if (shader_data != nullptr) {
			if (DispCap::Noting()) [[unlikely]] {
				DispCap::NoteBinding(static_cast<uint32_t>(shader_data->kind), shader_data->slot);
			}
			resolver.Upload(shader_data->slot, out.shader_data);
		}
	}
	g_stats.resolve_ns += NowNs() - start;
	return true;
}

// Guest memory the stage reads through pointers that the profile's words name: in the page table
// before it runs (Settings::Pointers).
static void BackPointers(const ShaderStageRuntime& stage, bool compute) {
	static const auto words = Settings::Pointers(std::getenv("KYTY_BACK_ADDRESS_BASES"),
	                                             std::getenv("KYTY_BACK_ADDRESS_BASES_GFX"),
	                                             std::getenv("KYTY_DMA_PREFAULT_EXTENT_KB"),
	                                             std::getenv("KYTY_DMA_PREFAULT_BASES_KB"),
	                                             std::getenv("KYTY_BDA_FAULT_NEIGHBOURS_KB"));
	if (!words.Any() || !stage) {
		return;
	}
	const auto& resources = *stage.resources;
	// The heaps of a compute program (psm_heaps.h): a base in any pair of its user data or flattened SRT, whole behind it; what is
	// mapped inside one later comes before the next program reads.
	if (words.heaps != 0 && compute) {
		auto& heaps = Memory::HeapWalker();
		heaps.SetBytes(words.heaps);
		(void)heaps.Pending([](uint64_t start, uint64_t size) { (void)Memory::BackPointer(start, size); });
		(void)heaps.Stage(
		    resources.user_data, stage.program->user_data_base, resources.flattened_srt, Memory::MapGeneration(),
		    Memory::FlipCount(), [](uint64_t base) { return Memory::MappedSpan(base, 1) != 0; },
		    [](uint64_t base, uint64_t bytes) { (void)Memory::BackPointer(base, bytes); }); // (a heap has holes)
	}
	if (const auto bytes = compute ? words.bases : words.draws; bytes != 0) {
		for (const auto base:
		     AddressBases::Bases(resources.flattened_srt, stage.program->info.address_bases)) {
			(void)Memory::BackPointer(base, AddressBases::SpanAfter(base, bytes));
		}
	}
	if (words.tables != 0) {
		Settings::ForEachTableBase(
		    resources.user_data, stage.program->user_data_base, [&](uint64_t base) {
			    (void)Memory::BackPointer(base, Memory::MappedSpan(base, words.tables));
		    });
	}
}

bool ResolveStage(const ShaderStageRuntime& stage, const ShaderModule& module, StageBindings& out,
                  const DispatchBind* dispatch) {
	Memory::NoteWriterForLog(stage.program != nullptr ? stage.program->shader_hash : 0);
	if (module.refl.uses_bda) {
		BackPointers(stage, dispatch != nullptr);
	}
	// A texture upload or a readback may commit in the middle: the argument block then belongs to
	// the committed tick, so the stage is resolved again.
	for (uint32_t attempt = 0; attempt < 3; attempt++) {
		out.tick = Sync::CurrentTick();
		if (dispatch != nullptr) {
			Sync::BeginDispatchRanges();
		}
		if (!ResolveOnce(stage, module, out, dispatch)) {
			return false;
		}
		if (out.tick == Sync::CurrentTick()) {
			break;
		}
	}
	if (out.unknown_access) { // stores through guest pointers: any range
		Memory::MarkGpuWrittenAnywhere();
		Sync::NotePointerWrites();
	}
	return true;
}

void PackPush(const StageBindings& bindings, uint32_t push[32]) {
	if (bindings.push_start >= IR::PushData::DwordCount) {
		return;
	}
	const auto count = std::min<size_t>(bindings.shader_data.size(),
	                                    IR::PushData::DwordCount - bindings.push_start);
	std::copy_n(bindings.shader_data.begin(), count, push + bindings.push_start);
}

void SetImageHook(ImageHook hook) {
	g_image_hook = hook;
}

BindStats GetBindStats() noexcept {
	return g_stats;
}

int FormatBindPlanStats(char* out, int size, uint32_t frames) {
	static BindStats prev;
	const auto       now = g_stats;
	if (BindPlanMode() == 0 || frames == 0) {
		prev = now;
		return 0;
	}
	const double f      = frames;
	const auto   d      = [&](uint64_t BindStats::*m) { return double(now.*m - prev.*m) / f; };
	const auto   counts = GetTexturePlanCounts();
	static TexturePlanCounts prev_counts;
	const double asked  = d(&BindStats::plan_asked);
	const int    n      = std::snprintf(
        out, static_cast<size_t>(size),
        "mode %lld asked %.0f/f (counting %.0f) found %.0f held %.0f (%.1f %%; BIND_MEMO's rule %.0f) | images ns "
        "%.3f ms/f, plan lookups %.3f ms/f, held-for %.3f ms/f | recorded %.1f/f, not kept: unstable %.1f moved "
        "%.1f | compared %llu wrong %llu raced %llu | registry moves %.1f/f drops %.2f/f",
        static_cast<long long>(BindPlanMode()), asked, d(&BindStats::plan_counting), d(&BindStats::plan_found),
        d(&BindStats::plan_held), asked > 0 ? 100.0 * d(&BindStats::plan_held) / asked : 0.0,
        d(&BindStats::plan_memo_rule), d(&BindStats::plan_image_ns) / 1e6, d(&BindStats::plan_cost_ns) / 1e6,
        d(&BindStats::plan_held_image_ns) / 1e6, d(&BindStats::plan_recorded), d(&BindStats::plan_unstable),
        d(&BindStats::plan_moved), (unsigned long long)now.plan_compared, (unsigned long long)now.plan_wrong,
        (unsigned long long)now.plan_raced, double(counts.moves - prev_counts.moves) / f,
        double(counts.drops - prev_counts.drops) / f);
	prev        = now;
	prev_counts = counts;
	return n;
}

// Declares the GPU-written images of the stage to the encoder, once per encoder and usage.
static void DeclareImages(id<MTLCommandEncoder> encoder, EncoderStage stage,
                          const StageBindings& bindings) {
	static uint64_t                                         serial = 0;
	static std::vector<std::pair<const void*, NSUInteger>> declared;
	if (serial != Sync::EncoderSerial()) {
		serial = Sync::EncoderSerial();
		declared.clear();
	}
	for (const auto& [texture, usage]: bindings.gpu_images) {
		const auto key = std::pair<const void*, NSUInteger> {
		    (__bridge const void*)texture,
		    static_cast<NSUInteger>(usage) | static_cast<NSUInteger>(stage) << 8u};
		if (std::find(declared.begin(), declared.end(), key) != declared.end()) {
			continue;
		}
		declared.push_back(key);
		if (stage == EncoderStage::Compute) {
			[static_cast<id<MTLComputeCommandEncoder>>(encoder) useResource:texture usage:usage];
		} else {
			const auto stages = stage == EncoderStage::Fragment ? MTLRenderStageFragment
			                    : stage == EncoderStage::Vertex ? MTLRenderStageVertex
			                    : stage == EncoderStage::Object ? MTLRenderStageObject
			                                                    : MTLRenderStageMesh;
			[static_cast<id<MTLRenderCommandEncoder>>(encoder) useResource:texture
			                                                         usage:usage
			                                                        stages:stages];
		}
	}
}

void ApplyStage(id<MTLCommandEncoder> encoder, EncoderStage stage, const StageBindings& bindings) {
	if (!bindings.gpu_images.empty()) {
		DeclareImages(encoder, stage, bindings);
	}
	if (bindings.bindless != nullptr) {
		bindings.bindless->Bind(encoder, stage);
	}
	if (bindings.args == nil) {
		return;
	}
	id<MTLBuffer> const buffer = bindings.args;
	const NSUInteger    offset = bindings.args_offset;
	const auto          render = static_cast<id<MTLRenderCommandEncoder>>(encoder);
	switch (stage) {
		case EncoderStage::Compute:
			[static_cast<id<MTLComputeCommandEncoder>>(encoder) setBuffer:buffer
			                                                       offset:offset
			                                                      atIndex:ArgsBufferIndex];
			break;
		case EncoderStage::Vertex:
			[render setVertexBuffer:buffer offset:offset atIndex:ArgsBufferIndex];
			break;
		case EncoderStage::Fragment:
			[render setFragmentBuffer:buffer offset:offset atIndex:ArgsBufferIndex];
			break;
		case EncoderStage::Object:
			[render setObjectBuffer:buffer offset:offset atIndex:ArgsBufferIndex];
			break;
		case EncoderStage::Mesh:
			[render setMeshBuffer:buffer offset:offset atIndex:ArgsBufferIndex];
			break;
	}
}

} // namespace Libs::Graphics::Psm
