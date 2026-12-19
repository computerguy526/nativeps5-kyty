// psmetal: guest shader -> SPIR-V program and a draw's resources (psm_program.h). The Vulkan-free
// core of PipelineCache::ProgramCache: one source per (stage, hash, static key) with its sealed
// resource plan, one program per (specialization, push-data start). CP thread; everything compiles
// in place (the persistent program cache makes later boots quick).

#include "graphics/psm/psm_program.h"

#include "common/logging/log.h"
#include "graphics/host_gpu/renderer/pipeline/cacheIdentity.h"
#include "graphics/host_gpu/renderer/pipeline/killExitSplit.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineList.h"
#include "graphics/host_gpu/renderer/pipeline/programDiskCache.h"
#include "graphics/host_gpu/renderer/windSteps.h"
#include "graphics/psm/psm_cache.h"
#include "graphics/psm/psm_jobs.h"
#include "graphics/psm/psm_lodstats.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_ngg.h"
#include "graphics/psm/psm_plants.h"
#include "graphics/psm/psm_settings.h"
#include "graphics/psm/psm_sync.h"
#include "graphics/shader/recompiler/CodegenFingerprint.h"
#include "graphics/shader/recompiler/CodegenOptions.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/ir/ProgramCodec.h"
#include "graphics/shader/shaderVertexAliases.h"
#include "kernel/memory.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics::Psm {

namespace {

namespace IR = ShaderRecompiler::IR;

struct Source {
	IR::ResourcePlan                                  plan;
	bool                                              skip = false;
	std::vector<std::unique_ptr<Program>>             programs;
	std::optional<ShaderRecompiler::TranslateResult>  kept; // the first translation, unconsumed copy
	std::vector<uint64_t>                             refused; // specializations that cannot compile
	uint32_t                                          failures = 0; // failed materializations logged
};

struct Key {
	ShaderType            stage = ShaderType::Unknown;
	uint64_t              hash  = 0;
	uint32_t              user_data_count = 0;
	uint32_t              code_size       = 0;
	bool                  counting        = false; // a pixel program with its mip statistics
	std::vector<uint32_t> static_state;

	bool operator==(const Key&) const = default;
};
struct KeyHash {
	size_t operator()(const Key& key) const noexcept {
		return XXH3_64bits_withSeed(key.static_state.data(),
		                            key.static_state.size() * sizeof(uint32_t),
		                            key.hash ^ (static_cast<uint64_t>(key.stage) << 56u) ^
		                                (static_cast<uint64_t>(key.user_data_count) << 40u) ^
		                                key.code_size ^ (key.counting ? 1ull << 63u : 0));
	}
};

struct State {
	std::mutex                                                  mutex;
	std::unordered_map<Key, std::unique_ptr<Source>, KeyHash>   sources;
	std::unique_ptr<ProgramDiskCache>                           disk;
	bool                                                        disk_tried = false;
	ProgramCounters                                             counters;
};

State& TheState() {
	static auto* state = new State; // never destroyed: programs are referenced until exit
	return *state;
}

uint64_t NowNs() {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                 std::chrono::steady_clock::now().time_since_epoch())
	                                 .count());
}

thread_local bool t_quiet = false, t_blocked = false; // SetQuietReads

// Guest reads of the resource walk: 0 outside the GPU-mapped ranges, as the GPU reads an unmapped
// page; bytes an unfinished GPU job writes are waited for.
bool ReadGuest(void* /*userdata*/, uint64_t address, std::span<uint32_t> values) {
	const auto size = values.size_bytes();
	if (size == 0) {
		return true;
	}
	if (IR::NeverMappedAddress(address, size) || !Memory::IsMapped(address, size)) {
		std::memset(values.data(), 0, size);
		return true;
	}
	if (t_quiet) {
		if (t_blocked || Sync::GpuWritePending(address, size)) {
			t_blocked = true;
			std::memset(values.data(), 0, size);
			return true;
		}
	} else {
		(void)Sync::OnCpuRead(address, size);
	}
	std::memcpy(values.data(), LibKernel::Memory::GuestReadPtr(address, size), size);
	return true;
}

// The same bytes, for several words at once, or false where ReadGuest would not simply read them.
// With it the walk reads a run of neighbouring words (a descriptor, a constant block: up to 16) in
// one go; without it each word is a read of its own, with every check of one.
bool TryReadGuest(void* /*userdata*/, uint64_t address, std::span<uint32_t> values) {
	const auto size = values.size_bytes();
	if (size == 0 || IR::NeverMappedAddress(address, size) || !Memory::IsMapped(address, size) ||
	    Sync::GpuWritePending(address, size)) {
		return false;
	}
	std::memcpy(values.data(), LibKernel::Memory::GuestReadPtr(address, size), size);
	return true;
}

// NPS5_PSM_SRT_BATCH: 0 (default) word by word, 1 TryReadGuest, 2 and every 16th walk is made again
// word by word and compared.
int64_t SrtBatch() {
	static const int64_t mode = [] {
		const char* value = std::getenv("NPS5_PSM_SRT_BATCH");
		return value != nullptr ? std::strtoll(value, nullptr, 0) : 0;
	}();
	return mode;
}

void VerifySrtBatch(const IR::ResourcePlan& plan, IR::SrtRuntime runtime, const StagePrep& prep,
                    uint64_t hash) {
	static uint64_t                                 walks = 0, checked = 0, wrong = 0;
	static thread_local IR::ResourceSnapshot        resources;
	static thread_local IR::ResourceSpecialization  specialization;
	if (walks++ % 16u != 0) {
		return;
	}
	runtime.try_read_clean_backing = nullptr;
	const bool ok = IR::MaterializeResources(plan, runtime, IR::ThreadEvaluationScratch(), resources,
	                                         specialization);
	checked++;
	const auto& a = prep.resources;
	if (!ok || a.flattened_srt != resources.flattened_srt || a.buffers != resources.buffers ||
	    a.images != resources.images || a.samplers != resources.samplers ||
	    a.user_data != resources.user_data || !(prep.specialization == specialization)) {
		if (wrong++ < 16) {
			std::fprintf(stderr, "[psm] srt batch: 0x%016" PRIx64 " differs\n", hash);
		}
	}
	if (checked % 20000u == 0) {
		std::fprintf(stderr, "[psm] srt batch: %" PRIu64 " walks compared, %" PRIu64 " wrong\n",
		             checked, wrong);
	}
}

// The guest's own code size, for the program's identity (Cache::GuestShader): a pixel program that
// KYTY_KILL_EXITS_SHADERS rewrote is known by its original code, as in the pipeline lists.
uint32_t GuestCodeSize(ShaderType stage, uint64_t hash, std::span<const uint32_t> code) {
	return static_cast<uint32_t>(stage == ShaderType::Pixel ? KillExits::OriginalSize(hash, code)
	                                                        : code.size());
}

template <typename InputInfo>
ShaderType StageOf(const InputInfo& input) {
	if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
		return input.logical_stage;
	} else if constexpr (std::is_same_v<InputInfo, ShaderPixelInputInfo>) {
		return ShaderType::Pixel;
	} else {
		return ShaderType::Compute;
	}
}

const char* StageName(ShaderType stage) {
	switch (stage) {
		case ShaderType::Vertex: return "vs";
		case ShaderType::Pixel: return "ps";
		case ShaderType::Compute: return "cs";
		case ShaderType::Mesh: return "ms";
		case ShaderType::Local: return "ls";
		case ShaderType::TessellationControl: return "hs";
		case ShaderType::TessellationEvaluation: return "ds";
		default: return "??";
	}
}

std::mutex& CsLaneMutex();

// The codegen fingerprint with the switches that change no translation (logs, dumps, statistics,
// run-mode words: cacheIdentity.h) recorded as unset, as the Vulkan renderer's program cache keys
// it: a prepare run's programs.bin is the next run's, whatever diagnostic words either set. With
// none of them set it is CodegenFingerprint() byte for byte. Said once: the identity's hash and the
// switches that count.
std::vector<uint8_t> CodegenIdentity() {
	auto fingerprint = ShaderRecompiler::CodegenFingerprint();
	if (const auto* off = std::getenv("KYTY_CACHE_IDENTITY_DIAG_NEUTRAL");
	    off != nullptr && std::strcmp(off, "0") == 0) {
		return fingerprint;
	}
	CacheIdentity::Result result;
	auto                  identity = CacheIdentity::Neutralize(
	    fingerprint, ShaderRecompiler::CodegenSwitches(),
	    [](const char* name) { return static_cast<const char*>(std::getenv(name)); },
	    [](std::string_view name, std::string_view value) {
		    return ShaderRecompiler::FingerprintSwitchValue(name, value);
	    },
	    &result);
	std::string left_out, counted;
	for (const auto& name: result.neutralized)
		left_out += (left_out.empty() ? "" : ",") + name;
	for (const char* name: ShaderRecompiler::CodegenSwitches()) {
		if (std::getenv(name) != nullptr &&
		    std::find(result.neutralized.begin(), result.neutralized.end(), name) ==
		        result.neutralized.end()) {
			counted += (counted.empty() ? "" : ",") + std::string(name);
		}
	}
	std::printf(
	    "[psm] program cache identity %016llx (%zu bytes; switches counted: %s; left out: %s%s)\n",
	    static_cast<unsigned long long>(XXH3_64bits(identity.data(), identity.size())),
	    identity.size(), counted.empty() ? "none" : counted.c_str(),
	    left_out.empty() ? "none" : left_out.c_str(),
	    result.section_found ? "" : "; switch section not found");
	return identity;
}

void InitDisk(State& state) {
	if (state.disk_tried) {
		return;
	}
	state.disk_tried = true;
	const char* dir  = std::getenv("NPS5_PSM_CACHE_DIR");
	if (dir == nullptr || *dir == '\0') {
		return;
	}
	ProgramDiskCache::Settings settings;
	settings.path           = std::filesystem::path(dir) / "psm.programs.bin";
	{
		std::scoped_lock lock(CsLaneMutex());
		settings.identity = CodegenIdentity();
	}
	settings.periodic_saves = true;
	std::error_code error;
	std::filesystem::create_directories(dir, error);
	state.disk = std::make_unique<ProgramDiskCache>(std::move(settings));
	std::printf("[psm] program cache: %s\n", dir);
}

template <typename InputInfo>
ShaderRecompiler::CompileOptions MakeOptions(const ShaderParams& params, const InputInfo& input,
                                             ShaderType stage, bool counting = false) {
	ShaderRecompiler::CompileOptions options;
	options.stage       = stage;
	options.shader_hash = params.hash;
	options.user_data   = std::span(params.user_data).first(params.user_data_count);
	options.back_code   = params.back_code;
	options.dump_ir     = false;
	options.early_dump  = false;
	options.dump_label  = StageName(stage);
	if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
		options.input_info.vertex = &input;
		options.user_data_base    = 8;
		options.wave_size         = input.wave_size;
		if (stage == ShaderType::Mesh || stage == ShaderType::TessellationControl) {
			options.user_data_base = 0;
		}
		if (stage == ShaderType::Mesh) {
			options.wave_size = input.mesh.wave_size;
		}
	} else if constexpr (std::is_same_v<InputInfo, ShaderPixelInputInfo>) {
		options.input_info.pixel = &input;
		options.wave_size        = input.wave_size;
		// Without GET_LOD_STATS feedback (atomics in the pixel shader turn hidden-surface removal
		// off), but for the draws that have something to count (psm_lodstats.h).
		options.plain_mip_stats_variant = !counting;
	} else {
		options.input_info.compute = &input;
		options.wave_size          = input.wave_size;
	}
	return options;
}

// NPS5_PSM_CS_ONE_LANE (psm_settings.h): which compute programs ask the recompiler for one guest lane per
// thread. The recompiler's own switch is global, so compute translations take turns and each sets it for
// its own program; it is put back before the next one (and before anything fingerprints the code
// generation: InitDisk takes the same lock), so the fingerprint and every other program stay as they are.
std::mutex& CsLaneMutex() {
	static std::mutex mutex;
	return mutex;
}
bool CsOneLane(ShaderType stage, uint64_t hash) {
	static const char* word = std::getenv("NPS5_PSM_CS_ONE_LANE");
	return stage == ShaderType::Compute &&
	       Settings::CsOneLane(word, ShaderRecompiler::GetCodegenOptions().lane_local, hash);
}

// ShaderRecompiler::TranslateProgram. A vertex program with a wind detail (KYTY_WIND_STEPS, its
// count in a pin of the input info): with the guest words of that variant.
ShaderRecompiler::TranslateResult Translate(std::span<const uint32_t>               code,
                                            const ShaderRecompiler::CompileOptions& options) {
	std::vector<uint32_t> patched;
	if (options.stage == ShaderType::Vertex) {
		code = WindSteps::CodeFor(code, options.input_info.vertex, patched);
	}
	if (options.stage == ShaderType::Compute && std::getenv("NPS5_PSM_CS_ONE_LANE") != nullptr) {
		std::scoped_lock lock(CsLaneMutex());
		auto             codegen = ShaderRecompiler::GetCodegenOptions();
		const bool       before  = codegen.lane_local;
		codegen.lane_local       = CsOneLane(options.stage, options.shader_hash);
		ShaderRecompiler::SetCodegenOptions(codegen);
		auto result = ShaderRecompiler::TranslateProgram(code, options);
		codegen.lane_local = before;
		ShaderRecompiler::SetCodegenOptions(codegen);
		return result;
	}
	return ShaderRecompiler::TranslateProgram(code, options);
}

bool CopyTranslation(const ShaderRecompiler::TranslateResult& from,
                     ShaderRecompiler::TranslateResult&       to) {
	if (!IR::CloneProgram(from.program, to.program)) {
		return false;
	}
	to.skip_dispatch = from.skip_dispatch;
	return true;
}

template <typename InputInfo>
const Program* Get(const ShaderParams& params, InputInfo& input, StagePrep& prep,
                   uint32_t& push_cursor, bool counting = false) {
	prep.program = nullptr;
	if (params.code.empty()) {
		return nullptr;
	}
	auto&            state = TheState();
	std::scoped_lock lock(state.mutex);
	InitDisk(state);

	const auto              stage = StageOf(input);
	static thread_local Key key;
	key.stage           = stage;
	key.hash            = params.hash;
	key.user_data_count = params.user_data_count;
	key.code_size       = static_cast<uint32_t>(params.code.size());
	key.counting        = counting;
	key.static_state.clear();
	BuildStageStaticKey(input, key.static_state);

	const auto options = MakeOptions(params, input, stage, counting);

	// The disk key is only needed when something has to be compiled.
	std::optional<ProgramDiskCache::SourceKey> disk_key;
	const auto get_disk_key = [&]() -> ProgramDiskCache::SourceKey& {
		if (!disk_key.has_value()) {
			disk_key.emplace();
			ProgramDiskCache::BuildSourceKey({.stage           = static_cast<uint32_t>(stage),
			                                  .hash            = key.hash,
			                                  .user_data_count = key.user_data_count,
			                                  .code_size       = key.code_size,
			                                  .static_state    = key.static_state,
			                                  .wave_size       = options.wave_size,
			                                  .user_data_base  = options.user_data_base,
			                                  .plain_mip_stats_variant = options.plain_mip_stats_variant,
			                                  .variant         = CsOneLane(stage, key.hash) ? 1u : 0u,
			                                  .code            = params.code,
			                                  .back_code       = params.back_code},
			                                 *disk_key);
		}
		return *disk_key;
	};

	std::optional<ShaderRecompiler::TranslateResult> translated;
	const auto                                       translate = [&] {
		const auto begin = NowNs();
		translated       = Translate(params.code, options);
		if (stage == ShaderType::Vertex) {
			Plants::NoteTranslated(params.hash, params.code);
		}
		state.counters.translated++;
		state.counters.compile_ns += NowNs() - begin;
	};

	auto& slot = state.sources[key];
	if (slot == nullptr) {
		slot = std::make_unique<Source>();
		bool loaded = false;
		if (state.disk != nullptr) {
			if (const auto record = state.disk->FindSource(get_disk_key()); record.has_value()) {
				if (record->skip_dispatch) {
					slot->skip = true;
					loaded     = true;
				} else if (IR::DecodeResourcePlan(record->plan, slot->plan)) {
					loaded = true;
				}
			}
		}
		if (!loaded) {
			translate();
			if (translated->skip_dispatch) {
				slot->skip = true;
				std::printf("[psm] unsupported: %s 0x%016" PRIx64 " refused by the recompiler: %s\n",
				            StageName(stage), params.hash, translated->skip_reason.c_str());
				if (state.disk != nullptr) {
					state.disk->AddSource(get_disk_key(), true, {});
				}
			} else {
				slot->plan = IR::ExtractResourcePlan(translated->program);
				if (state.disk != nullptr) {
					std::vector<uint8_t> encoded;
					if (IR::EncodeResourcePlan(slot->plan, encoded)) {
						state.disk->AddSource(get_disk_key(), false, encoded);
					}
				}
			}
		}
	}
	auto& source = *slot;
	if (source.skip) {
		state.counters.refused++;
		return nullptr;
	}

	IR::SrtRuntime runtime {
	    .user_data                  = options.user_data,
	    .shader_base                = params.Base(),
	    .read_memory                = ReadGuest,
	    .userdata                   = nullptr,
	    .read_specialization_memory = ReadGuest,
	    .try_read_clean_backing     = SrtBatch() != 0 ? TryReadGuest : nullptr,
	    .is_guest_mapped            = Memory::IsMapped,
	};
	if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
		runtime.workgroup_counts = std::span<const uint32_t>(input.workgroup_counts);
	}
	const bool walked = IR::MaterializeResources(source.plan, runtime, IR::ThreadEvaluationScratch(),
	                                             prep.resources, prep.specialization);
	if (t_blocked) [[unlikely]] {
		return nullptr; // what it read is not there yet
	}
	if (!walked) {
		state.counters.materialize_failed++;
		if (source.failures++ == 0) {
			std::printf("[psm] unsupported: %s 0x%016" PRIx64 " resources cannot be read\n",
			            StageName(stage), params.hash);
		}
		return nullptr;
	}
	if (SrtBatch() == 2) [[unlikely]] {
		VerifySrtBatch(source.plan, runtime, prep, params.hash);
	}

	const auto bind = [&](const Program& program) {
		prep.program = &program;
		input.stage  = {.program = &program.info, .resources = &prep.resources};
		program.info.bindings.AdvancePushData(push_cursor);
		return &program;
	};
	for (const auto& program: source.programs) {
		const auto& layout = program->info.bindings;
		if (layout.push_data_start_dword ==
		        IR::PushData::StartFor(push_cursor, layout.ShaderDataDwords()) &&
		    program->specialization == prep.specialization) {
			return bind(*program);
		}
	}

	// A new permutation.
	std::vector<uint8_t> specialization_bytes;
	IR::EncodeSpecialization(prep.specialization, specialization_bytes);
	const uint64_t specialization_id = XXH3_64bits_withSeed(
	    specialization_bytes.data(), specialization_bytes.size(), push_cursor);
	for (const auto refused: source.refused) {
		if (refused == specialization_id) {
			state.counters.refused++;
			return nullptr;
		}
	}
	auto program            = std::make_unique<Program>();
	program->stage          = stage;
	program->specialization = prep.specialization;
	bool loaded             = false;
	if (state.disk != nullptr) {
		const auto record = state.disk->FindPermutation(get_disk_key().digest, push_cursor,
		                                                specialization_bytes);
		if (record.has_value() && record->spirv.size() % 4u == 0 && !record->spirv.empty() &&
		    IR::DecodeCompiledShaderInfo(record->info, program->info)) {
			program->spirv.resize(record->spirv.size() / 4u);
			std::memcpy(program->spirv.data(), record->spirv.data(), record->spirv.size());
			loaded = true;
		}
	}
	if (!loaded) {
		const auto begin = NowNs();
		if (!translated.has_value() && source.kept.has_value()) {
			translated.emplace();
			if (!CopyTranslation(*source.kept, *translated)) {
				translated.reset();
			}
		}
		if (!translated.has_value()) {
			translate();
		}
		if (!source.kept.has_value() && !translated->skip_dispatch) {
			source.kept.emplace();
			if (!CopyTranslation(*translated, *source.kept)) {
				source.kept.reset();
			}
		}
		const char* why = translated->skip_dispatch
		                      ? "translation refused"
		                      : IR::UnsupportedResourceSpecialization(translated->program,
		                                                              prep.specialization);
		if (why != nullptr) {
			source.refused.push_back(specialization_id);
			state.counters.refused++;
			std::printf("[psm] unsupported: %s 0x%016" PRIx64 ": %s\n", StageName(stage),
			            params.hash, why);
			return nullptr;
		}
		auto result = ShaderRecompiler::CompileProgram(std::move(*translated), options,
		                                               prep.specialization, push_cursor);
		program->spirv = result.spirv_plain.empty() ? std::move(result.spirv)
		                                           : std::move(result.spirv_plain);
		program->info  = std::move(result.program).TakeCompiledInfo();
		state.counters.compile_ns += NowNs() - begin;
		if (program->spirv.empty()) {
			source.refused.push_back(specialization_id);
			state.counters.refused++;
			std::printf("[psm] unsupported: %s 0x%016" PRIx64 ": no SPIR-V\n", StageName(stage),
			            params.hash);
			return nullptr;
		}
		if (state.disk != nullptr) {
			std::vector<uint8_t> info;
			IR::EncodeCompiledShaderInfo(program->info, info);
			state.disk->AddPermutation(get_disk_key().digest, push_cursor, specialization_bytes,
			                           info, program->spirv, {});
		}
	}
	program->id =
	    XXH3_64bits(program->spirv.data(), program->spirv.size() * sizeof(uint32_t));
	program->guest_key = Cache::GuestShader(static_cast<uint32_t>(stage), key.hash, key.user_data_count,
	                                        GuestCodeSize(stage, key.hash, params.code), options.wave_size, options.user_data_base, push_cursor, key.static_state,
	                                        specialization_bytes);
	if (counting && program->guest_key != 0) {
		program->guest_key ^= Cache::CountingTwin;
	}
	state.counters.permutations++;
	source.programs.push_back(std::move(program));
	return bind(*source.programs.back());
}

// Get() for a list's program: from the stored stage inputs and specialization instead of a draw's
// registers and memory, the translation outside the lock. With the persistent cache it is kept there
// only (a draw that asks finds it); the caller's copy is the one in memory.
template <typename InputInfo>
std::shared_ptr<const Program> GetListed(const ShaderJournal::Source& stored, const ShaderJournal::Entry& entry,
                                         const IR::ResourceSpecialization& specialization, std::string& why,
                                         bool counting = false, uint32_t primitives = 0, // of a mesh threadgroup (0: its own)
                                         bool drawn = false) { // its code is a draw's already
	const auto kept = [](const Program* program) { return std::shared_ptr<const Program>(std::shared_ptr<void> {}, program); };
	constexpr auto stored_bytes = ShaderStoredInputInfoSize<InputInfo>();
	if (stored.input_info.size() != stored_bytes) {
		why = "stage inputs of " + std::to_string(stored.input_info.size()) + " bytes, " + std::to_string(stored_bytes) + " in this build";
		return nullptr;
	}
	auto input = std::make_unique<InputInfo>();
	std::memcpy(static_cast<void*>(input.get()), stored.input_info.data(), stored_bytes);
	input->stage = {};
	ShaderSanitizeStoredInputInfo(*input);
	if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
		if (!ShaderRestoreVertexAliases(*input, stored.static_state)) {
			input->param_alias_mask = 0;
		}
		(void)ShaderRestoreFoliageWords(*input, stored.static_state);
	} else if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
		input->host_subgroup_size = 32; // (psm_compute.mm)
	}
	ShaderParams params;
	if (stored.user_data_count > params.user_data.size()) {
		why = "too many user data words";
		return nullptr;
	}
	params.code            = stored.code;
	params.back_code       = stored.back_code;
	params.user_data_count = stored.user_data_count;
	params.hash            = stored.hash;
	if constexpr (std::is_same_v<InputInfo, ShaderPixelInputInfo>) {
		// As a draw (shader.cpp ApplyKillExits): a program KYTY_KILL_EXITS_SHADERS rewrites is
		// translated from its rewritten code.
		const auto* entry = params.back_code.empty() && !drawn
		                        ? KillExits::Registered(params.hash, params.code, true)
		                        : nullptr;
		if (entry != nullptr && !entry->rewritten.empty() && KillExits::UseRewritten(params.hash)) {
			params.code = entry->rewritten;
		}
	}
	const auto stage       = StageOf(*input);
	if (stage != static_cast<ShaderType>(stored.stage)) {
		why = "its stage inputs are another stage's";
		return nullptr;
	}
	if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
		// The host's words of a mesh stage, as a draw sets them.
		if (stage == ShaderType::Mesh) {
			(void)ShrinkMesh(input->mesh, primitives);
			if (!FinishMeshStage(*input)) {
				why = "a mesh stage over Metal's limits";
				return nullptr;
			}
		}
	}
	// The primitives a mesh threadgroup may have where it puts out more than Metal takes: a draw of it asks for
	// that program (psm_draw.mm). 0: it fits, or there is no smaller one.
	const auto smaller = [&](const IR::CompiledShaderInfo& compiled) -> uint32_t {
		if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
			const auto vectors = std::ranges::count_if(compiled.info.outputs,[](const auto& output) { return output.kind == IR::StageOutputKind::Parameter; });
			const auto bytes   = MeshOutputBytes(input->mesh, static_cast<uint32_t>(vectors));
			return stage == ShaderType::Mesh && bytes > MaxMeshOutput ? FitMesh(input->mesh, bytes) : 0u;
		}
		return 0;
	};
	Key key;
	key.stage           = stage;
	key.hash            = params.hash;
	key.user_data_count = params.user_data_count;
	key.code_size       = static_cast<uint32_t>(params.code.size());
	key.counting        = counting;
	BuildStageStaticKey(*input, key.static_state);
	const auto options     = MakeOptions(params, *input, stage, counting);
	const auto push_cursor = entry.push_data_cursor;
	auto&      state       = TheState();
	const auto find        = [&](const Source& source) -> const Program* {
		for (const auto& program: source.programs) {
			const auto& layout = program->info.bindings;
			if (layout.push_data_start_dword == IR::PushData::StartFor(push_cursor, layout.ShaderDataDwords()) &&
			    program->specialization == specialization) {
				return program.get();
			}
		}
		return nullptr;
	};
	std::vector<uint8_t> specialization_bytes, info, encoded;
	IR::EncodeSpecialization(specialization, specialization_bytes);
	const auto name = [&](Program& program) {
		program.id        = XXH3_64bits(program.spirv.data(), program.spirv.size() * sizeof(uint32_t));
		program.guest_key = Cache::GuestShader(static_cast<uint32_t>(stage), key.hash, key.user_data_count,
		                                       GuestCodeSize(stage, key.hash, params.code), options.wave_size, options.user_data_base, push_cursor, key.static_state,
		                                       specialization_bytes);
		if (counting) {
			program.guest_key ^= Cache::CountingTwin;
		}
	};
	ProgramDiskCache::SourceKey disk_key;
	{
		std::scoped_lock lock(state.mutex);
		InitDisk(state);
		if (const auto it = state.sources.find(key); it != state.sources.end()) {
			if (it->second->skip) {
				why = "refused by the recompiler";
				return nullptr;
			}
			if (const auto* program = find(*it->second); program != nullptr && smaller(program->info) == 0) {
				return kept(program);
			}
		}
		if (state.disk != nullptr) {
			ProgramDiskCache::BuildSourceKey({.stage           = static_cast<uint32_t>(stage),
			                                  .hash            = key.hash,
			                                  .user_data_count = key.user_data_count,
			                                  .code_size       = key.code_size,
			                                  .static_state    = key.static_state,
			                                  .wave_size       = options.wave_size,
			                                  .user_data_base  = options.user_data_base,
			                                  .plain_mip_stats_variant = options.plain_mip_stats_variant,
			                                  .variant         = CsOneLane(stage, key.hash) ? 1u : 0u,
			                                  .code            = params.code,
			                                  .back_code       = params.back_code},
			                                 disk_key);
		}
		if (drawn && state.disk != nullptr) { // an earlier session's, or a list's
			const auto record = state.disk->FindPermutation(disk_key.digest, push_cursor, specialization_bytes);
			auto       known  = std::make_shared<Program>();
			if (record.has_value() && record->spirv.size() % 4u == 0 && !record->spirv.empty() &&
			    IR::DecodeCompiledShaderInfo(record->info, known->info)) {
				known->stage          = stage;
				known->specialization = specialization;
				known->spirv.resize(record->spirv.size() / 4u);
				std::memcpy(known->spirv.data(), record->spirv.data(), record->spirv.size());
				name(*known);
				return known;
			}
		}
	}
	const auto begin      = NowNs();
	auto       translated = Translate(params.code, options);
	if (translated.skip_dispatch) {
		why = "refused by the recompiler: " + translated.skip_reason;
		return nullptr;
	}
	if (const char* unsupported = IR::UnsupportedResourceSpecialization(translated.program, specialization); unsupported != nullptr) {
		why = unsupported;
		return nullptr;
	}
	auto plan  = IR::ExtractResourcePlan(translated.program);
	auto result = ShaderRecompiler::CompileProgram(std::move(translated), options, specialization, push_cursor);
	auto program            = std::make_unique<Program>();
	program->stage          = stage;
	program->specialization = specialization;
	program->spirv          = result.spirv_plain.empty() ? std::move(result.spirv) : std::move(result.spirv_plain);
	program->info           = std::move(result.program).TakeCompiledInfo();
	if (program->spirv.empty()) {
		why = "no SPIR-V";
		return nullptr;
	}
	if (const auto fit = smaller(program->info); fit != 0) {
		return GetListed<InputInfo>(stored, entry, specialization, why, counting, fit);
	}
	IR::EncodeCompiledShaderInfo(program->info, info);
	name(*program);
	std::scoped_lock lock(state.mutex);
	state.counters.compile_ns += NowNs() - begin;
	state.counters.translated++;
	if (const auto it = state.sources.find(key); it != state.sources.end()) {
		if (const auto* present = find(*it->second); present != nullptr) {
			return kept(present); // a draw was quicker
		}
	}
	state.counters.permutations++;
	if (state.disk != nullptr) {
		if (IR::EncodeResourcePlan(plan, encoded)) {
			state.disk->AddSource(disk_key, false, encoded);
		}
		state.disk->AddPermutation(disk_key.digest, push_cursor, specialization_bytes, info, program->spirv, {});
		return program;
	}
	auto& slot = state.sources[key];
	if (slot == nullptr) {
		slot       = std::make_unique<Source>();
		slot->plan = std::move(plan);
	}
	slot->programs.push_back(std::move(program));
	return kept(slot->programs.back().get());
}

// The twin with the mip statistics of a draw's program, from what that one was made from. Any thread.
void MakeCounting(const Program& plain, const ShaderJournal::Source& source, uint32_t push_cursor) {
	std::string          why;
	ShaderJournal::Entry entry;
	entry.push_data_cursor = push_cursor;
	auto twin              = GetListed<ShaderPixelInputInfo>(source, entry, plain.specialization, why, true, 0, true);
	if (twin == nullptr) {
		std::printf("[psm] mip statistics: ps 0x%016" PRIx64 " is not counted: %s\n", source.hash, why.c_str());
		return;
	}
	static std::mutex mutex;
	static auto*      twins = new std::vector<std::shared_ptr<const Program>>; // never freed, as all that draws use
	const auto*       made  = twin.get();
	{
		std::scoped_lock lock(mutex);
		twins->push_back(std::move(twin));
	}
	plain.counting.store(made, std::memory_order_release);
}

} // namespace

std::shared_ptr<const Program> PrepareProgram(const ShaderJournal::Source& source, const ShaderJournal::Entry& entry,
                                              std::string& why, bool counting) {
	IR::ResourceSpecialization specialization;
	if (source.code.empty() || source.code.size() != source.code_size ||
	    MergedSourceHash(source.code, source.back_code) != source.hash) {
		why = "its code is not there";
		return nullptr;
	}
	if (!IR::DecodeSpecializationCompat(entry.specialization, specialization)) {
		why = "its specialization cannot be read";
		return nullptr;
	}
	switch (source.kind) {
		case ShaderJournal::Kind::Vertex: return GetListed<ShaderVertexInputInfo>(source, entry, specialization, why);
		case ShaderJournal::Kind::Pixel: return GetListed<ShaderPixelInputInfo>(source, entry, specialization, why, counting);
		case ShaderJournal::Kind::Compute: return GetListed<ShaderComputeInputInfo>(source, entry, specialization, why);
	}
	why = "an unknown stage";
	return nullptr;
}

void SetQuietReads(bool quiet) noexcept { t_quiet = quiet; }
bool TakeBlockedRead() noexcept { return std::exchange(t_blocked, false); }

const Program* GetProgram(const ShaderParams& params, ShaderVertexInputInfo& input, StagePrep& prep,
                          uint32_t& push_cursor) {
	return Get(params, input, prep, push_cursor);
}
const Program* GetProgram(const ShaderParams& params, ShaderPixelInputInfo& input, StagePrep& prep,
                          uint32_t& push_cursor, bool may_count, bool wait, const Program*& counting) {
	counting          = nullptr;
	const auto  start = push_cursor;
	const auto* plain = Get(params, input, prep, push_cursor);
	if (plain == nullptr || !may_count || !LodStats::Enabled() || plain->info.bindings.mip_stats_count == 0 ||
	    !LodStats::AnyCounter(prep.resources.images)) {
		return plain;
	}
	if (!LodStats::Counting()) { // not in this frame
		LodStats::NoteLeftOut();
		return plain;
	}
	counting = plain->counting.load(std::memory_order_acquire);
	if (counting == nullptr && !plain->counting_asked.exchange(true)) {
		// From copies of what the draw has (its code is the one it runs: ApplyKillExits has been there).
		auto source             = std::make_shared<ShaderJournal::Source>();
		source->stage           = static_cast<uint32_t>(StageOf(input));
		source->kind            = ShaderJournal::Kind::Pixel;
		source->hash            = params.hash;
		source->user_data_count = params.user_data_count;
		source->code_size       = static_cast<uint32_t>(params.code.size());
		source->code.assign(params.code.begin(), params.code.end());
		source->back_code.assign(params.back_code.begin(), params.back_code.end());
		const auto* bytes = reinterpret_cast<const uint8_t*>(&input);
		source->input_info.assign(bytes, bytes + ShaderStoredInputInfoSize<ShaderPixelInputInfo>());
		const auto make = [plain, source, start] { MakeCounting(*plain, *source, start); };
		if (wait) {
			make();
			counting = plain->counting.load(std::memory_order_acquire);
		} else {
			(void)Jobs::ThePool().Submit(Jobs::Need::Spare, make);
		}
	}
	return plain;
}
const Program* GetProgram(const ShaderParams& params, ShaderComputeInputInfo& input,
                          StagePrep& prep, uint32_t& push_cursor) {
	return Get(params, input, prep, push_cursor);
}

ProgramCounters GetProgramCounters() {
	auto&            state = TheState();
	std::scoped_lock lock(state.mutex);
	return state.counters;
}

void FlushProgramCache() {
	auto&            state = TheState();
	std::scoped_lock lock(state.mutex);
	if (state.disk != nullptr) {
		state.disk->Flush();
	}
}

} // namespace Libs::Graphics::Psm
