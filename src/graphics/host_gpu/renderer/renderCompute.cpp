#include "common/assert.h"
#include "common/common.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/hangTrace.h"
#include "common/liveSwitch.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/staticOnce.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "graphics/guest_gpu/command_processor/naniteShadeStats.h"
#include "graphics/guest_gpu/command_processor/passCensus.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/addressBases.h"
#include "graphics/host_gpu/renderer/cache/cmaskFillClear.h"
#include "graphics/host_gpu/renderer/cache/nanScan.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/computeImageCopy.h"
#include "graphics/host_gpu/renderer/dispatchGuard.h"
#include "graphics/host_gpu/renderer/drawPrep/cpGaps.h"
#include "graphics/host_gpu/renderer/drawPrep/drawPrep.h"
#include "graphics/host_gpu/renderer/flightRecDraw.h"
#include "graphics/host_gpu/renderer/gpuOpProfiler.h"
#include "graphics/host_gpu/renderer/image/image.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"
#include "graphics/host_gpu/renderer/image/tilerTrace.h"
#include "graphics/host_gpu/renderer/indirectGpuArgs.h"
#include "graphics/host_gpu/renderer/inputProfileDraw.h"
#include "graphics/host_gpu/renderer/metaReadState.h"
#include "graphics/host_gpu/renderer/metalfx.h"
#include "graphics/host_gpu/renderer/nanProbe.h"
#include "graphics/host_gpu/renderer/nativeRayTracing.h"
#include "graphics/host_gpu/renderer/passTrace.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/rtSession.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/pipeline/writeRangeGather.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/rtBvhDump.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/host_gpu/watchRange.h"
#include "graphics/shader/recompiler/CodegenOptions.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/BindingLayout.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"
#include "kernel/eventQueue.h"
#include "kernel/memory.h"
#include "kernel/pthread.h"
#include "libs/errno.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fmt/format.h>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#if defined(__APPLE__) || defined(__linux__)
#include <dlfcn.h>
#endif

namespace Libs::Graphics {

// A dispatch without a compute program: the pass census drop line names the shader and the reason
// (PipelineCache::TakeEmptyProgramReason); the console gets one line per shader and reason.
static void DropProgramless(PipelineCache& cache) {
	(void)cache;
	uint64_t   hash   = 0;
	const auto reason = PipelineCache::TakeEmptyProgramReason(&hash);
	const auto text   = reason.empty() ? std::string("dropped: no compute program")
	                                   : "dropped: no compute program: " + reason;
	PassCensus::Drop('c', hash, text.c_str());
	static std::mutex                      mutex;
	static std::unordered_set<std::string> logged;
	const auto                             key = fmt::format("{:016x} {}", hash, reason);
	{
		std::scoped_lock lock(mutex);
		if (logged.size() > 256 || !logged.insert(key).second) return;
	}
	std::printf("Dispatch dropped: CS 0x%016llx has no program: %s\n",
	            static_cast<unsigned long long>(hash),
	            reason.empty() ? "reason unknown" : reason.c_str());
	std::fflush(stdout);
}
// rtSession.h BudgetGuard: true when this dispatch of a software-RT kernel must be skipped because
// lanes of an earlier RT dispatch are exhausting the BVH node budget (invalid BVH). Command
// processor thread only. KYTY_RT_BUDGET_GUARD=0 turns it off; _LANES / _HOLD_MS tune it.
// rtSession.h ProbeGate, shared by the load hold (arms it when a hold ends), the budget guard
// (closes it on a trip) and the dispatch path. Command processor thread only. Default off;
// KYTY_RT_PROBE=1 turns it on.
static RtSession::ProbeGate& RtGate() {
	static RtSession::ProbeGate gate = [] {
		RtSession::ProbeGate g;
		const auto           env = [](const char* name, uint64_t fallback) {
			const char* v = std::getenv(name);
			return v != nullptr && v[0] != '\0' ? std::strtoull(v, nullptr, 0) : fallback;
		};
		g.trip_lanes = static_cast<uint32_t>(env("KYTY_RT_BUDGET_GUARD_LANES", g.trip_lanes));
		g.retry_ms   = env("KYTY_RT_PROBE_RETRY_MS", g.retry_ms);
		g.timeout_ms = env("KYTY_RT_PROBE_TIMEOUT_MS", g.timeout_ms);
		return g;
	}();
	return gate;
}
static bool RtProbeEnabled() {
	static const bool enabled = [] {
		// Default off: one probe dispatch is not a validity test (title run: 'BVH valid' after the
		// probe, then budget-guard trips). The load hold + budget guard govern; =1 opts in.
		const char* v = std::getenv("KYTY_RT_PROBE");
		return v != nullptr && v[0] != '\0' && std::strtoull(v, nullptr, 0) != 0;
	}();
	return enabled;
}
static uint64_t RtNowMs() {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
	                                 std::chrono::steady_clock::now().time_since_epoch())
	                                 .count());
}
// rtSession.h LoadHold: true while the game streams a level in (software-RT dispatches are skipped,
// the BVH they would traverse may not be valid yet). Command processor thread only.
// KYTY_RT_LOAD_HOLD=0 off; _PHASE_MS (5000, after a level phase change), _QUIET_MS (1500, after
// fast reads), _MAX_MS (60000, counted from the last level phase change), _VFS_MBS (48), _PHASE=0
// (phase changes do not count). Called for EVERY compute dispatch so the signs are sampled every
// frame; `rt` = this dispatch is a RT kernel.
static bool RtLoadHold(bool rt) {
	static const auto env = [](const char* name, uint64_t fallback) {
		const char* v = std::getenv(name);
		return v != nullptr && v[0] != '\0' ? std::strtoull(v, nullptr, 0) : fallback;
	};
	static const bool enabled = env("KYTY_RT_LOAD_HOLD", 1) != 0;
	if (!enabled) return false;
#if defined(__APPLE__) || defined(__linux__)
	static const auto* bytes = reinterpret_cast<const std::atomic<unsigned long long>*>(
	    dlsym(RTLD_DEFAULT, "nps5_vfs_bytes_read"));
	static const auto* phase =
	    reinterpret_cast<const std::atomic<int>*>(dlsym(RTLD_DEFAULT, "nps5_vfs_phase"));
#else
	static const std::atomic<unsigned long long>* bytes = nullptr;
	static const std::atomic<int>*                phase = nullptr;
#endif
	if (bytes == nullptr) return false;
	static RtSession::LoadHold hold = [] {
		RtSession::LoadHold h;
		h.quiet_ms       = env("KYTY_RT_LOAD_HOLD_QUIET_MS", h.quiet_ms);
		h.phase_quiet_ms = env("KYTY_RT_LOAD_HOLD_PHASE_MS", h.phase_quiet_ms);
		h.max_hold_ms    = env("KYTY_RT_LOAD_HOLD_MAX_MS", h.max_hold_ms);
		h.rate_bytes_s   = env("KYTY_RT_LOAD_HOLD_VFS_MBS", 48) << 20;
		h.use_phase      = env("KYTY_RT_LOAD_HOLD_PHASE", 1) != 0;
		return h;
	}();
	static uint64_t skipped = 0;
	static bool     was     = false;
	const auto      now_ms =
	    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
	                              std::chrono::steady_clock::now().time_since_epoch())
	                              .count());
	const bool held =
	    hold.Hold(bytes->load(std::memory_order_relaxed),
	              phase != nullptr ? phase->load(std::memory_order_relaxed) : 0, now_ms);
	if (held) {
		if (!was) {
			Log::WriteToConsoleAndLog(fmt::format("RT load hold: a level is loading; software-RT "
			                                      "dispatches are skipped until {} ms after "
			                                      "the level opened and {} ms after the reads calm "
			                                      "down (hold {}; KYTY_RT_LOAD_HOLD=0 "
			                                      "disables)\n",
			                                      hold.phase_quiet_ms, hold.quiet_ms,
			                                      hold.Holds()));
		}
		if (rt) skipped++;
	} else if (was) {
		if (RtProbeEnabled()) RtGate().Arm();
		Log::WriteToConsoleAndLog(
		    fmt::format("RT load hold: over, {} software-RT dispatches skipped so far\n", skipped));
	}
	was = held;
	return held;
}

// True when a software-RT dispatch whose pipeline is ready must still be skipped: validity of the
// BVH is being probed (one dispatch at a time) or the last probe found it invalid.
static bool RtProbeHold(RenderContext& context) {
	namespace Recompiler = Libs::Graphics::ShaderRecompiler;
	const auto& options  = Recompiler::GetCodegenOptions();
	if (!RtProbeEnabled() || !options.rt_software || options.rt_node_budget == 0) return false;
	const auto mapped = context.GetBufferCache().GetGdsBuffer()->Mapped();
	if (mapped.size() < Recompiler::RtNodeBudgetGdsFromEnd * sizeof(uint32_t)) return false;
	uint32_t exhausted = 0;
	std::memcpy(&exhausted,
	            mapped.data() + mapped.size() -
	                Recompiler::RtNodeBudgetGdsFromEnd * sizeof(uint32_t),
	            sizeof(exhausted));
	static uint64_t probe_tick = 0;
	static uint64_t skipped    = 0;
	auto&           gate       = RtGate();
	auto&           scheduler  = context.GetCommandScheduler();
	const auto      before     = gate.Current();
	const auto      failed     = gate.Failed();
	const bool      completed =
	    before == RtSession::ProbeGate::State::Waiting && scheduler.IsFree(probe_tick);
	bool       probe_sent = false;
	const bool allow      = gate.Allow(exhausted, completed, RtNowMs(), probe_sent);
	if (probe_sent) {
		// The dispatch is recorded into the current tick, or the next one if the binding work below
		// flushes first: the later of the two has to be complete.
		probe_tick = scheduler.CurrentTick() + 1;
		Log::WriteToConsoleAndLog(fmt::format("RT probe {}: one software-RT dispatch runs, the "
		                                      "others wait for its result (KYTY_RT_PROBE=0 "
		                                      "disables)\n",
		                                      gate.Probes()));
	} else if (gate.Failed() != failed) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "RT probe {}: BVH invalid ({}); software RT stays off for {} ms, then probes again ({} "
		    "dispatches skipped so far)\n",
		    gate.Probes(),
		    completed ? "lanes exhausted the node budget" : "the GPU did not finish it",
		    gate.RetryMs(), skipped));
	} else if (allow && before == RtSession::ProbeGate::State::Waiting) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "RT probe {}: BVH valid, software RT runs again ({} dispatches skipped so far)\n",
		    gate.Probes(), skipped));
	}
	if (!allow) skipped++;
	return !allow;
}

static bool RtBudgetHold(RenderContext& context) {
	namespace Recompiler = Libs::Graphics::ShaderRecompiler;
	const auto& options  = Recompiler::GetCodegenOptions();
	if (!options.rt_software || options.rt_node_budget == 0) return false;
	static const auto env = [](const char* name, uint64_t fallback) {
		const char* v = std::getenv(name);
		return v != nullptr && v[0] != '\0' ? std::strtoull(v, nullptr, 0) : fallback;
	};
	static const bool enabled = env("KYTY_RT_BUDGET_GUARD", 1) != 0;
	if (!enabled) return false;
	static RtSession::BudgetGuard guard = [] {
		RtSession::BudgetGuard g;
		g.trip_lanes = static_cast<uint32_t>(env("KYTY_RT_BUDGET_GUARD_LANES", g.trip_lanes));
		g.hold_ms    = env("KYTY_RT_BUDGET_GUARD_HOLD_MS", g.hold_ms);
		return g;
	}();
	const auto mapped = context.GetBufferCache().GetGdsBuffer()->Mapped();
	if (mapped.size() < Recompiler::RtNodeBudgetGdsFromEnd * sizeof(uint32_t)) return false;
	uint32_t exhausted = 0;
	std::memcpy(&exhausted,
	            mapped.data() + mapped.size() -
	                Recompiler::RtNodeBudgetGdsFromEnd * sizeof(uint32_t),
	            sizeof(exhausted));
	const auto now_ms =
	    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
	                              std::chrono::steady_clock::now().time_since_epoch())
	                              .count());
	const auto trips = guard.Trips();
	const bool allow = guard.Allow(exhausted, now_ms);
	if (guard.Trips() != trips) {
		if (RtProbeEnabled()) RtGate().Close(now_ms);
		Log::WriteToConsoleAndLog(fmt::format(
		    "RT budget guard: {} lanes have exhausted the BVH node budget (invalid BVH?); "
		    "software-RT "
		    "dispatches are skipped for {} ms (trip {}; KYTY_RT_BUDGET_GUARD=0 disables)\n",
		    exhausted, guard.CurrentHoldMs(), guard.Trips()));
	}
	return !allow;
}
} // namespace Libs::Graphics

namespace Libs::Graphics {
// KYTY_DISPATCH_OVERLAP accounting, printed every 10 s once a direct dispatch ran:
//   DispatchOverlap 10s (on|off): <direct> direct dispatches, <pairs> unordered pairs (<pct>%),
//   <overlapped> overlapped, <indirect> indirect (<empty> empty skipped, KYTY_SKIP_EMPTY_INDIRECT)
// An unordered pair is a direct dispatch that followed another with nothing in between (it would
// overlap with the switch on); counted with the switch off too, for sizing.
static std::atomic<uint64_t> g_overlap_direct {0}, g_overlap_pairs {0}, g_overlap_taken {0},
    g_overlap_indirect {0}, g_overlap_empty_indirect {0};
static Live::Switch g_skip_empty_indirect("KYTY_SKIP_EMPTY_INDIRECT", Live::ParseDefaultOn);
// KYTY_INDIRECT_THREADS_GPU=1 (default off, live; GT7 fork 633e00962): DISPATCH_INDIRECT with the
// thread-dimension initiator carries thread counts, not workgroup counts. The command processor
// reads them on the CPU and dispatches directly, but the previous dispatch usually writes them on
// the GPU, so each read drains the GPU. With the switch the dispatch stays indirect: the dispatch
// guard's pass (dispatchGuard.h) converts the counts to workgroup counts on the GPU and keeps a
// copy of the thread counts, which the shader reads through a device address to bound its lanes
// (ShaderComputeInputInfo::dispatch_dimensions_indirect).
static Live::Switch g_indirect_threads_gpu("KYTY_INDIRECT_THREADS_GPU", Live::ParseDefaultOff);

bool RenderExecutor::IndirectThreadsOnGpu() {
	return g_indirect_threads_gpu.On();
}
static std::atomic<int64_t> g_overlap_last_print_ns {0};
// nps5 rylight KYTY_CS_PREFILL (metaReadState.h): scratch bindings, their bytes, and listed
// bindings left alone, printed with the overlap line ("[rylight] 10s").
static std::atomic<uint64_t> g_prefill_fills {0}, g_prefill_bytes {0}, g_prefill_skips {0};

// KYTY_SKIP_EMPTY_LOG=1 (diagnostic, default off): which programs KYTY_SKIP_EMPTY_INDIRECT drops.
// Per program code address: the first 4 skips, then every 256th, with the time since start and how
// many dispatches of that code ran before; and once, the shader hash of that code when one of its
// dispatches runs.
namespace SkipEmptyLog {
static bool Enabled() {
	static const bool on = [] {
		const auto* value = std::getenv("KYTY_SKIP_EMPTY_LOG");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}
struct Entry {
	uint64_t skips  = 0;
	uint64_t runs   = 0;
	bool     mapped = false;
};
static std::mutex                          g_mutex;
static std::unordered_map<uint64_t, Entry> g_entries;
static double                              Seconds() {
	static const auto start = std::chrono::steady_clock::now();
	return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}
static void NoteSkip(uint64_t code, uint64_t args) {
	if (!Enabled()) return;
	std::scoped_lock lock(g_mutex);
	auto&            e = g_entries[code];
	const auto       n = e.skips++;
	if (n < 4 || n % 256 == 0) {
		std::printf("SkipEmpty: t=%.1f code 0x%llx args 0x%llx skip #%llu (runs before %llu)\n",
		            Seconds(), static_cast<unsigned long long>(code),
		            static_cast<unsigned long long>(args), static_cast<unsigned long long>(n + 1),
		            static_cast<unsigned long long>(e.runs));
		std::fflush(stdout);
	}
}
static void NoteRun(uint64_t code, uint64_t hash, uint64_t args) {
	if (!Enabled()) return;
	std::scoped_lock lock(g_mutex);
	auto&            e = g_entries[code];
	e.runs++;
	if (!e.mapped) {
		e.mapped = true;
		std::printf(
		    "SkipEmpty: t=%.1f code 0x%llx = CS 0x%016llx (args 0x%llx; %llu skips, run #%llu)\n",
		    Seconds(), static_cast<unsigned long long>(code), static_cast<unsigned long long>(hash),
		    static_cast<unsigned long long>(args), static_cast<unsigned long long>(e.skips),
		    static_cast<unsigned long long>(e.runs));
		std::fflush(stdout);
	}
}
} // namespace SkipEmptyLog

// KYTY_SKIP_EMPTY_STRICT (live, default on): the guest copy of an indirect dispatch's arguments is
// read (KYTY_SKIP_EMPTY_INDIRECT, KYTY_WORKGROUP_IMAGES) only when it is current. HasGpuDirtyBytes
// alone misses two GPU-owned states: a queued download or side readback removes the exact dirty
// range when it is queued, before its backing publication lands, and a GPU-modified image over the
// range. In both the backing can still hold older bytes (the indirect draw path,
// TryDrawIndirectNative, already treats a pending publication as GPU-owned). Off: the
// HasGpuDirtyBytes test only, as before.
static Live::Switch g_skip_empty_strict("KYTY_SKIP_EMPTY_STRICT", Live::ParseDefaultOn);
static bool         IndirectArgsCleanForBackingRead(RenderContext& context, uint64_t address,
                                                    uint64_t size) {
	auto& buffers = context.GetBufferCache();
	if (buffers.HasGpuDirtyBytes(address, size)) {
		return false;
	}
	if (g_skip_empty_strict.Get() == 0) {
		return true;
	}
	return !buffers.HasPendingBackingPublication(address, size) &&
	       !context.GetTextureCache().IsRegionGpuModified(address, size);
}

// nps5 ryindirect KYTY_INDIRECT_GPU_ARGS=1 (indirectGpuArgs.h, default off): counts that may
// decide on the CPU (skip-empty, workgroup images). With the switch, a record any GPU-side
// transition ever touched is never taken from the backing: the dispatch consumes the GPU's count.
static std::atomic<uint64_t>   g_gpu_args_kept {0}, g_gpu_args_breaks {0};
extern std::atomic<uint64_t>   g_indirect_args_kept_bytes; // bufferCache.cpp
static IndirectGpuArgs::Source IndirectArgsSource(RenderContext& context, uint64_t address,
                                                  uint64_t size) {
	const bool clean   = IndirectArgsCleanForBackingRead(context, address, size);
	const bool gate    = IndirectGpuArgs::Enabled();
	const bool touched = gate && IndirectGpuArgs::ArgsGpuTouched(address, size);
	const auto source  = IndirectGpuArgs::ChooseSource(gate, clean, touched);
	if (gate && clean && source == IndirectGpuArgs::Source::Gpu) {
		g_gpu_args_kept.fetch_add(1, std::memory_order_relaxed);
	}
	return source;
}

// KYTY_INDIRECT_GPU_ARGS_LOG (indirectGpuArgs.h): every dispatch's written and atomic buffer
// bindings (guest ranges), so a logged indirect dispatch names the GPU writers of its record.
static std::mutex                 g_gpu_args_writers_mutex;
static IndirectGpuArgs::WriterLog g_gpu_args_writers;
static uint64_t                   HostBits(vk::Buffer handle) {
	return std::bit_cast<uint64_t>(static_cast<VkBuffer>(handle));
}
static void NoteGpuArgsWriters(const ShaderStageRuntime& stage, const PreparedBindings& bindings,
                               uint32_t frame, uint64_t tick, bool async) {
	if (!IndirectGpuArgs::LogRequest().Active() || stage.program == nullptr) {
		return;
	}
	const auto&      info = stage.program->info;
	std::scoped_lock lock(g_gpu_args_writers_mutex);
	const auto       ordinal = g_gpu_args_writers.Next();
	const auto       count   = std::min(info.buffers.size(), bindings.buffer_sources.size());
	for (size_t i = 0; i < count; i++) {
		const auto& resource = info.buffers[i];
		const auto& source   = bindings.buffer_sources[i];
		if (!(resource.written || resource.atomic) || source.address == 0 || source.size == 0) {
			continue;
		}
		IndirectGpuArgs::Writer writer {stage.program->shader_hash,
		                                source.address,
		                                source.address + source.size,
		                                ordinal,
		                                frame,
		                                resource.atomic};
		if (i < bindings.buffers.size()) {
			writer.host        = HostBits(bindings.buffers[i].buffer);
			writer.host_offset = bindings.buffers[i].offset;
		}
		writer.tick  = tick;
		writer.async = async;
		g_gpu_args_writers.Note(writer);
	}
}

// KYTY_DISPATCH_TRACE=<hash>[,<hash>...] or all (hexadecimal guest shader hashes, diagnostic): logs
// the first KYTY_DISPATCH_TRACE_LIMIT (default 64) dispatches of each listed program: tick, groups
// or indirect argument address (with the argument bytes guest memory holds and whether a GPU write
// of them is pending), the first 16 user SGPRs, the bound buffers and the bound images.
// KYTY_DISPATCH_TRACE_IMAGE=<hex base>[,<hex base>...] (diagnostic): also traces every dispatch of
// any program that binds an image or buffer with one of those base addresses (who writes or reads a
// render target), within the same per-program limit.
struct DispatchTraceRequest {
	std::vector<uint64_t> hashes;
	std::vector<uint64_t> bases;
	uint32_t              limit = 64;
};
static const DispatchTraceRequest& DispatchTrace() {
	static const DispatchTraceRequest request = [] {
		DispatchTraceRequest parsed;
		if (const auto* value = std::getenv("KYTY_DISPATCH_TRACE"); value != nullptr) {
			std::string_view text(value);
			while (!text.empty()) {
				const auto comma = text.find(',');
				const auto item  = std::string(text.substr(0, comma));
				if (item == "all") {
					parsed.hashes.push_back(0);
				} else if (!item.empty()) {
					parsed.hashes.push_back(std::strtoull(item.c_str(), nullptr, 16));
				}
				if (comma == std::string_view::npos) break;
				text.remove_prefix(comma + 1);
			}
		}
		if (const auto* value = std::getenv("KYTY_DISPATCH_TRACE_IMAGE"); value != nullptr) {
			std::string_view text(value);
			while (!text.empty()) {
				const auto comma = text.find(',');
				const auto item  = std::string(text.substr(0, comma));
				if (!item.empty()) parsed.bases.push_back(std::strtoull(item.c_str(), nullptr, 16));
				if (comma == std::string_view::npos) break;
				text.remove_prefix(comma + 1);
			}
		}
		if (const auto* value = std::getenv("KYTY_DISPATCH_TRACE_LIMIT"); value != nullptr) {
			parsed.limit = static_cast<uint32_t>(std::strtoul(value, nullptr, 10));
		}
		return parsed;
	}();
	return request;
}

// KYTY_DUMP_CS_IMAGES=<hash>:<ordinal>[:<ordinal>...][,<hash>:...];<folder> (diagnostic): after the
// listed dispatches (0-based, counted per program) of a call-split kernel, every colour image it
// binds is copied out and written to <folder> as raw linear texels (TextureCache::DebugDumpImage),
// named cs<hash>_d<ordinal>_t<index>[w]_<address>_<w>x<h>_vk<format>_b<bytes>.raw. Local files
// only. Without ordinals (<hash>[,<hash>...];<folder>): trigger mode, see below (create
// <folder>/dump.now). KYTY_DUMP_IMAGE_EXTRA=<hex address>[,...]: also dumped with every
// KYTY_DUMP_CS_IMAGES dump.
struct CsImageDump {
	struct Item {
		std::string prefix;
		uint64_t    base = 0;
		std::string what;
		uint32_t    width  = 0;
		uint32_t    height = 0;
	};
	std::vector<Item> items;
};
// Collected before the dispatch (a call-split chain reuses the resource state), dumped after it.
static CsImageDump PlanCsImageDump(const ShaderComputeInputInfo& input_info) {
	struct Request {
		std::unordered_map<uint64_t, std::vector<uint32_t>> ordinals;
		std::string                                         folder;
	};
	static const Request request = [] {
		Request     parsed;
		const char* value = std::getenv("KYTY_DUMP_CS_IMAGES");
		if (value == nullptr) return parsed;
		const std::string text(value);
		const auto        split = text.find(';');
		if (split == std::string::npos) return parsed;
		parsed.folder = text.substr(split + 1);
		std::string_view list(text.data(), split);
		while (!list.empty()) {
			const auto  comma = list.find(',');
			std::string item(list.substr(0, comma));
			char*       rest = nullptr;
			const auto  hash = std::strtoull(item.c_str(), &rest, 16);
			auto&       out  = parsed.ordinals[hash];
			while (rest != nullptr && *rest == ':') {
				out.push_back(static_cast<uint32_t>(std::strtoul(rest + 1, &rest, 10)));
			}
			if (comma == std::string_view::npos) break;
			list.remove_prefix(comma + 1);
		}
		return parsed;
	}();
	if (request.ordinals.empty() || input_info.stage.program == nullptr ||
	    input_info.stage.resources == nullptr) {
		return {};
	}
	const auto& program = *input_info.stage.program;
	const auto  wanted  = request.ordinals.find(program.shader_hash);
	if (wanted == request.ordinals.end()) return {};
	static std::unordered_map<uint64_t, uint32_t> counts; // GPU thread only
	const uint32_t                                ordinal = counts[program.shader_hash]++;
	if (wanted->second.empty()) {
		// No ordinals: trigger mode. While <folder>/dump.now exists, the next dispatch of each
		// listed program is dumped once; the file is removed when every listed program has been
		// dumped. A number in dump.now (e.g. 6) dumps that many consecutive dispatches of each
		// listed program.
		static std::unordered_map<uint64_t, uint32_t> dumped;
		static uint32_t                               polls = 0;
		static uint32_t                               want  = 0;
		std::error_code                               error;
		const auto trigger = std::filesystem::path(request.folder) / "dump.now";
		if ((polls++ & 7u) != 0u && dumped.empty()) return {};
		if (!std::filesystem::exists(trigger, error)) {
			dumped.clear();
			want = 0;
			return {};
		}
		if (want == 0) {
			want = 1;
			if (std::FILE* file = std::fopen(trigger.string().c_str(), "rb"); file != nullptr) {
				unsigned value = 0;
				if (std::fscanf(file, "%u", &value) == 1 && value > 0) want = std::min(value, 64u);
				std::fclose(file);
			}
		}
		if (dumped[program.shader_hash] >= want) return {};
		dumped[program.shader_hash]++;
		if (std::ranges::all_of(request.ordinals,
		                        [&](const auto& item) { return dumped[item.first] >= want; })) {
			std::filesystem::remove(trigger, error);
		}
	} else if (std::ranges::find(wanted->second, ordinal) == wanted->second.end()) {
		return {};
	}
	CsImageDump dump;
	for (uint32_t i = 0; i < program.info.images.size(); i++) {
		const auto r =
		    DecodeNativeDescriptor<ShaderTextureResource>(input_info.stage.resources->images[i]);
		dump.items.push_back(
		    {fmt::format("{}/cs{:016x}_d{}_t{}{}", request.folder, program.shader_hash, ordinal, i,
		                 program.info.images[i].written ? "w" : ""),
		     r.Base40(),
		     fmt::format("CS 0x{:016x} dispatch {} image {}{} fmt {} {}x{}", program.shader_hash,
		                 ordinal, i, program.info.images[i].written ? " (written)" : "",
		                 static_cast<uint32_t>(r.Format()), static_cast<uint32_t>(r.Width5()) + 1u,
		                 static_cast<uint32_t>(r.Height5()) + 1u),
		     static_cast<uint32_t>(r.Width5()) + 1u, static_cast<uint32_t>(r.Height5()) + 1u});
	}
	if (const char* extra = std::getenv("KYTY_DUMP_IMAGE_EXTRA"); extra != nullptr) {
		for (const char* at = extra; *at != '\0';) {
			char*      rest = nullptr;
			const auto base = std::strtoull(at, &rest, 16);
			if (rest == at) break;
			// <address>@<w>x<h>: prefer the cached image of that extent (aliased targets).
			uint32_t want_w = 0;
			uint32_t want_h = 0;
			if (*rest == '@') {
				want_w = static_cast<uint32_t>(std::strtoul(rest + 1, &rest, 10));
				if (*rest == 'x') want_h = static_cast<uint32_t>(std::strtoul(rest + 1, &rest, 10));
			}
			dump.items.push_back(
			    {fmt::format("{}/cs{:016x}_d{}_x", request.folder, program.shader_hash, ordinal),
			     base, fmt::format("CS 0x{:016x} dispatch {} extra", program.shader_hash, ordinal),
			     want_w, want_h});
			at = *rest == ',' ? rest + 1 : rest;
		}
	}
	return dump;
}

static void RunCsImageDump(RenderContext& context, const CsImageDump& dump) {
	for (const auto& item: dump.items) {
		const bool ok = item.base != 0 && context.GetTextureCache().DebugDumpImage(
		                                      item.base, item.width, item.height, item.prefix);
		LOGF("KYTY_DUMP_CS_IMAGES: %s base 0x%" PRIx64 ": %s\n", item.what.c_str(), item.base,
		     ok ? "dumped" : "not cached");
	}
}

// nps5 rynan KYTY_CS_DUMP_FULL=<cs hash>[,<cs hash>...];<folder> (diagnostic, default off): the
// first KYTY_CS_DUMP_FULL_COUNT (default 4) dispatches of each listed compute program, no trigger
// (a program that runs once at a level load is caught): one "CsDumpFull" line with every image
// descriptor (base, guest format, type, tile mode, extent, levels, written) and every image dumped
// whole after the dispatch (TextureCache::DebugDumpImageFull: all slices, guest bytes too).
static const NanScan::DrawDumpSetup& CsDumpFullSetup() {
	static const auto setup = NanScan::ParseDrawDump(std::getenv("KYTY_CS_DUMP_FULL"));
	return setup;
}
// True when this dispatch's program is listed (the caller then orders the writes and calls
// CsDumpFull).
static bool CsDumpFullListed(const ShaderComputeInputInfo& input_info) {
	const auto& setup = CsDumpFullSetup();
	return !setup.hashes.empty() && input_info.stage.program != nullptr &&
	       input_info.stage.resources != nullptr &&
	       std::find(setup.hashes.begin(), setup.hashes.end(),
	                 input_info.stage.program->shader_hash) != setup.hashes.end();
}
static void CsDumpFull(RenderContext& context, const ShaderComputeInputInfo& input_info) {
	if (!CsDumpFullListed(input_info)) return;
	const auto& setup   = CsDumpFullSetup();
	const auto& program = *input_info.stage.program;
	// nps5 ryblack (ported by ryfog): KYTY_CS_DUMP_FULL_SKIP / _EVERY (NanScan::CsDumpTake;
	// defaults 0 / 1 = the first KYTY_CS_DUMP_FULL_COUNT dispatches as before)
	static const NanScan::CsDumpSchedule schedule {
	    NanScan::ParseCount(std::getenv("KYTY_CS_DUMP_FULL_SKIP"), 0, 0, 100000000),
	    NanScan::ParseCount(std::getenv("KYTY_CS_DUMP_FULL_EVERY"), 1, 1, 1000000),
	    NanScan::ParseCount(std::getenv("KYTY_CS_DUMP_FULL_COUNT"), 4, 1, 64)};
	static std::unordered_map<uint64_t, uint64_t> counts; // GPU thread only
	const auto                                    ordinal = ++counts[program.shader_hash];
	if (!NanScan::CsDumpTake(ordinal, schedule)) return;
	const auto& resources = *input_info.stage.resources;
	const auto prefix = fmt::format("{}/cs{:016x}_n{}", setup.folder, program.shader_hash, ordinal);
	std::string text  = fmt::format("CsDumpFull: cs=0x{:016x} n={} frame={}", program.shader_hash,
	                                ordinal, context.GetGpu().GetFrameNum());
	for (uint32_t i = 0; i < program.info.images.size() && i < resources.images.size(); i++) {
		const auto r = DecodeNativeDescriptor<ShaderTextureResource>(resources.images[i]);
		text +=
		    fmt::format(" | t{}{}=0x{:x}/f{}/type{}/tile{}/{}x{}x{}/lv{}-{}/sel{:03x}", i,
		                program.info.images[i].written ? "w" : "", r.Base40(),
		                static_cast<uint32_t>(r.Format()), static_cast<uint32_t>(r.Type()),
		                static_cast<uint32_t>(r.TileMode()), static_cast<uint32_t>(r.Width5()) + 1u,
		                static_cast<uint32_t>(r.Height5()) + 1u,
		                static_cast<uint32_t>(r.Depth()) + 1u, static_cast<uint32_t>(r.BaseLevel()),
		                static_cast<uint32_t>(r.LastLevel()), r.DstSelXYZW());
	}
	text += fmt::format(" | srt({}):", resources.flattened_srt.size());
	for (size_t i = 0; i < resources.flattened_srt.size() && i < 1024;
	     i++) // ryblack: 512 -> 1024 words
		text += fmt::format(" {:08x}", resources.flattened_srt[i]);
	std::printf("%s\n", text.c_str());
	// The guest tables the leading SRT pointers name (dword pairs 0-1 and 2-3 that look like 40-bit
	// guest addresses), as the CPU sees them now (the program reads them through device
	// addresses): 512 bytes each, printed as words and written to <prefix>_p<i>_<addr>.bin.
	for (size_t i = 0; i + 1 < resources.flattened_srt.size() && i < 4; i += 2) {
		const uint64_t lo = resources.flattened_srt[i];
		const uint64_t hi = resources.flattened_srt[i + 1];
		if (lo == 0 || hi == 0 || hi > 0xffu) continue;
		const uint64_t address = lo | (hi << 32u);
		uint32_t       words[128] {};
		const bool     ok   = LibKernel::Memory::TryReadBacking(address, words, sizeof(words));
		std::string    line = fmt::format(
		    "CsDumpFull table: cs=0x{:016x} n={} srt[{}] 0x{:x} {}:", program.shader_hash, ordinal,
		    i, address, ok ? "cpu" : "unreadable");
		for (const auto w: words)
			line += fmt::format(" {:08x}", w);
		std::printf("%s\n", line.c_str());
		if (ok) {
			if (std::FILE* f =
			        std::fopen(fmt::format("{}_p{}_{:x}.bin", prefix, i, address).c_str(), "wb");
			    f != nullptr) {
				std::fwrite(words, 1, sizeof(words), f);
				std::fclose(f);
			}
		}
	}
	std::fflush(stdout);
	// nps5 ryfog: KYTY_CS_DUMP_FULL_IMAGES=0 keeps the lines (descriptors, SRT, tables) and skips
	// the whole-image files (ryblack's ";text"); KYTY_CS_DUMP_FULL_IMAGES=<n> dumps images only for
	// the first n dumps of each program (default: every dump)
	static const uint32_t image_dumps =
	    NanScan::ParseCount(std::getenv("KYTY_CS_DUMP_FULL_IMAGES"), 64, 0, 64);
	static std::unordered_map<uint64_t, uint32_t> imaged; // GPU thread only
	if (imaged[program.shader_hash]++ >= image_dumps) return;
	for (uint32_t i = 0; i < program.info.images.size() && i < resources.images.size(); i++) {
		const auto r = DecodeNativeDescriptor<ShaderTextureResource>(resources.images[i]);
		if (r.Base40() == 0) continue;
		(void)context.GetTextureCache().DebugDumpImageFull(
		    r.Base40(), static_cast<uint32_t>(r.Width5()) + 1u,
		    static_cast<uint32_t>(r.Height5()) + 1u, fmt::format("{}_t{}", prefix, i));
	}
}

// KYTY_NAN_SCAN=<folder>[:<count>] (diagnostic): while <folder>/scan.now exists, the next <count>
// (default 8000) compute dispatches and draws have the images they read and write (dispatches) or
// their colour targets (draws) checked for NaN/Inf after they ran (TextureCache::DebugNanScan: a
// band of rows, float formats only); "NanScan:" lines in submission order name the op, the shader
// and the image. Then the file is removed. Returns the op's ordinal (0: not scanning).
// v2 (nps5 rynan; cache/nanScan.h): the scan starts at the first frame boundary after the trigger
// was seen, prints "NanScan: frame <n> begins at op <k>" at every frame boundary inside the scan,
// reads rows over the whole height (KYTY_NAN_SCAN_ROWS), slices / layers (KYTY_NAN_SCAN_SLICES)
// and, for draws, also the pixel shader's images; every line starts with f<frame> op <k>.
// KYTY_NAN_SCAN_VERBOSE=1 prints the clean images too.
uint32_t NanScanTake(uint64_t frame) {
	struct Request {
		std::filesystem::path trigger;
		uint32_t              count = 8000;
	};
	static constexpr auto request_init = [] {
		Request parsed;
		if (const char* value = std::getenv("KYTY_NAN_SCAN");
		    value != nullptr && value[0] != '\0') {
			std::string text(value);
			if (const auto colon = text.rfind(':'); colon != std::string::npos && colon > 1) {
				parsed.count =
				    static_cast<uint32_t>(std::strtoul(text.c_str() + colon + 1, nullptr, 10));
				text.resize(colon);
			}
			parsed.trigger = std::filesystem::path(text) / "scan.now";
			parsed.count   = std::max(parsed.count, 1u);
		}
		return parsed;
	};
	static constinit Common::StaticOnce<std::remove_cvref_t<decltype(request_init())>> request_once;
	const Request& request = request_once.Get(request_init);
	if (request.trigger.empty()) return 0;
	static uint32_t left       = 0; // GPU thread only
	static uint32_t polls      = 0;
	static uint32_t scan       = 0;
	static bool     armed      = false;
	static uint64_t arm_frame  = 0;
	static uint64_t last_frame = 0;
	if (left == 0) {
		if (!armed) {
			if ((polls++ & 255u) != 0u) return 0;
			std::error_code error;
			if (!std::filesystem::exists(request.trigger, error)) return 0;
			std::filesystem::remove(request.trigger, error);
			armed     = true;
			arm_frame = frame;
			std::printf("NanScan: armed at frame %llu (starts at the next frame)\n",
			            static_cast<unsigned long long>(frame));
			return 0;
		}
		if (frame == arm_frame) return 0;
		armed = false;
		scan++;
		std::printf("NanScan: start of scan %u at frame %llu, %u operations\n", scan,
		            static_cast<unsigned long long>(frame), request.count);
		left       = request.count;
		last_frame = frame;
	}
	if (frame != last_frame) {
		std::printf("NanScan: frame %llu begins at op %u\n", static_cast<unsigned long long>(frame),
		            request.count - left + 1);
		last_frame = frame;
	}
	left--;
	if (left == 0)
		std::printf("NanScan: end of scan %u (recorded; results follow as submissions complete)\n",
		            scan);
	return request.count - left;
}

// KYTY_PASS_DUMP=<folder>[:<step>] (diagnostic, default off; needs KYTY_TRACE_PASS_CENSUS=1 for the
// game's marker names, exact with KYTY_CP_SEQ=0 KYTY_CP_SEQ_PREFETCH=0). While <folder>/pass.now
// exists it is read ("<frames> [<thumb frames>]", default "30 1") and removed; from the next frame
// boundary on, for <frames> consecutive frames, every pass segment (a run of draws and dispatches
// under the same "outer>inner" marker) is followed by a readback of every image it wrote: colour
// targets, depth and stencil of the depth target, storage images written by dispatches. Each
// image gives one line in <folder>/passdump.txt (frame, segment, marker, the segment's draw and
// dispatch counts by shader hash, then TextureCache::DebugPassSample's record: format, per-channel
// mean/min/max, NaN/Inf, zero fraction, a hash and a 16x9 grid of region means). The first
// <thumb frames> frames also write the sampled texels (every <step>-th row and column, default 4)
// as float RGBA files <folder>/f<frame>_s<segment>_<address>_<aspect>_<w>x<h>.f32. Frames are slow
// while dumping (each segment boundary ends the rendering). Local files only.
namespace PassDump {
namespace {
struct Output {
	uint64_t address = 0;
	uint32_t width   = 0;
	uint32_t height  = 0;
	int      aspect  = 0;
};
struct State {
	std::string                                   folder;
	uint32_t                                      step        = 4;
	uint32_t                                      polls       = 0;
	uint32_t                                      want_frames = 0; // armed: frames to capture
	uint32_t                                      want_thumbs = 1;
	bool                                          capturing   = false;
	uint64_t                                      start_frame = 0;
	uint64_t                                      arm_frame   = 0;
	uint64_t                                      seg_frame   = 0;
	uint32_t                                      seg_index   = 0;
	std::string                                   seg_key;
	std::map<std::pair<char, uint64_t>, uint32_t> seg_ops;
	std::vector<Output>                           seg_outputs;
	std::FILE*                                    file = nullptr;
	std::mutex                                    file_mutex;
};
State& Get() {
	static State          s;
	static constexpr auto parsed_init = [] {
		State& st = s;
		if (const char* value = std::getenv("KYTY_PASS_DUMP");
		    value != nullptr && value[0] != '\0') {
			std::string text(value);
			if (const auto colon = text.rfind(':'); colon != std::string::npos && colon > 1) {
				st.step = std::max(
				    1u, static_cast<uint32_t>(std::strtoul(text.c_str() + colon + 1, nullptr, 10)));
				text.resize(colon);
			}
			st.folder = text;
			std::printf("KYTY_PASS_DUMP enabled (diagnostic): trigger %s/pass.now, step %u\n",
			            st.folder.c_str(), st.step);
		}
		return true;
	};
	static constinit Common::StaticOnce<std::remove_cvref_t<decltype(parsed_init())>> parsed_once;
	const bool& parsed = parsed_once.Get(parsed_init);
	(void)parsed;
	return s;
}
void Track(RenderContext& context);
} // namespace

// Before a draw or dispatch (GPU thread): true when the current segment ended and has outputs to
// read back; the caller then ends the rendering and calls Flush.
bool Before(RenderContext& context) {
	auto& s = Get();
	if (s.folder.empty()) return false;
	const uint64_t frame = context.GetGpu().GetFrameNum();
	if (!s.capturing && s.want_frames == 0) {
		if ((s.polls++ & 63u) != 0u) return false;
		std::error_code error;
		const auto      trigger = std::filesystem::path(s.folder) / "pass.now";
		if (!std::filesystem::exists(trigger, error)) return false;
		unsigned frames = 30, thumbs = 1;
		if (std::FILE* f = std::fopen(trigger.string().c_str(), "rb"); f != nullptr) {
			if (std::fscanf(f, "%u %u", &frames, &thumbs) < 1) frames = 30;
			std::fclose(f);
		}
		std::filesystem::remove(trigger, error);
		s.want_frames = std::max(1u, frames);
		s.want_thumbs = thumbs;
		s.arm_frame   = frame;
		std::printf("KYTY_PASS_DUMP: armed at frame %llu for %u frames (%u with texels)\n",
		            static_cast<unsigned long long>(frame), s.want_frames, s.want_thumbs);
		std::fflush(stdout);
		return false;
	}
	if (!s.capturing) {
		if (frame == s.arm_frame) return false;
		s.capturing   = true;
		s.start_frame = frame;
		s.seg_frame   = frame;
		s.seg_index   = 0;
		s.seg_key     = PassCensus::CurrentKey();
		s.seg_ops.clear();
		s.seg_outputs.clear();
		if (s.file == nullptr) {
			s.file = std::fopen((std::filesystem::path(s.folder) / "passdump.txt").string().c_str(),
			                    "a");
		}
		std::printf("KYTY_PASS_DUMP: capture starts at frame %llu\n",
		            static_cast<unsigned long long>(frame));
		std::fflush(stdout);
		return false;
	}
	const auto key = PassCensus::CurrentKey();
	if (frame == s.seg_frame && key == s.seg_key) return false;
	if (!s.seg_outputs.empty()) return true;
	Track(context);
	return false;
}

// Reads back the ended segment's outputs and starts the next segment (rendering ended).
void Flush(RenderContext& context) {
	auto& s = Get();
	if (!s.capturing) return;
	const uint64_t frame     = context.GetGpu().GetFrameNum();
	const uint32_t rel_frame = static_cast<uint32_t>(s.seg_frame - s.start_frame);
	std::string    ops;
	for (const auto& [k, n]: s.seg_ops) {
		ops += fmt::format("{}{}:{:016x}x{}", ops.empty() ? "" : ",", k.first, k.second, n);
	}
	const auto prefix =
	    fmt::format("PASSDUMP f={} gpu_frame={} seg={} key=\"{}\" ops={}", rel_frame, s.seg_frame,
	                s.seg_index, s.seg_key, ops.empty() ? "-" : ops);
	for (const auto& o: s.seg_outputs) {
		const auto thumb =
		    rel_frame < s.want_thumbs
		        ? fmt::format("{}/f{}_s{}_{:x}_{}", s.folder, rel_frame, s.seg_index, o.address,
		                      o.aspect == 0   ? "c"
		                      : o.aspect == 1 ? "d"
		                                      : "s")
		        : std::string();
		auto*      file_state = &s;
		const auto head =
		    fmt::format("{} addr={:x} want={}x{} ", prefix, o.address, o.width, o.height);
		const bool ok = context.GetTextureCache().DebugPassSample(
		    o.address, o.width, o.height, o.aspect, s.step, thumb,
		    [file_state, head](std::string line) {
			    std::scoped_lock lock(file_state->file_mutex);
			    if (file_state->file != nullptr) {
				    std::fprintf(file_state->file, "%s%s\n", head.c_str(), line.c_str());
				    std::fflush(file_state->file);
			    }
		    });
		if (!ok) {
			std::scoped_lock lock(s.file_mutex);
			if (s.file != nullptr)
				std::fprintf(s.file, "%snot cached (aspect %d)\n", head.c_str(), o.aspect);
		}
	}
	s.seg_outputs.clear();
	s.seg_ops.clear();
	s.seg_key = PassCensus::CurrentKey();
	if (frame != s.seg_frame) {
		s.seg_frame = frame;
		s.seg_index = 0;
		if (frame - s.start_frame >= s.want_frames) {
			s.capturing   = false;
			s.want_frames = 0;
			std::printf("KYTY_PASS_DUMP: capture ended at frame %llu\n",
			            static_cast<unsigned long long>(frame));
			std::fflush(stdout);
		}
	} else {
		s.seg_index++;
	}
}

namespace {
// A segment without outputs ends: the next one starts.
void Track(RenderContext& context) {
	auto& s = Get();
	if (!s.capturing) return;
	const uint64_t frame = context.GetGpu().GetFrameNum();
	const auto     key   = PassCensus::CurrentKey();
	if (frame == s.seg_frame && key == s.seg_key) return;
	s.seg_ops.clear();
	s.seg_key = key;
	if (frame != s.seg_frame) {
		s.seg_frame = frame;
		s.seg_index = 0;
		if (frame - s.start_frame >= s.want_frames) {
			s.capturing   = false;
			s.want_frames = 0;
			std::printf("KYTY_PASS_DUMP: capture ended at frame %llu\n",
			            static_cast<unsigned long long>(frame));
			std::fflush(stdout);
		}
	} else {
		s.seg_index++;
	}
}

} // namespace

bool Capturing() {
	return Get().capturing;
}

// After a draw ('d': hash = PS, or VS without PS) or dispatch ('c'): counts it and notes an image
// it wrote.
void NoteOp(char kind, uint64_t hash) {
	auto& s = Get();
	if (!s.capturing) return;
	s.seg_ops[{kind, hash}]++;
}

// KYTY_PASS_DUMP_ADDRS=<hex address>[,...] (diagnostic, live, default off: every image; at most 8):
// only images at these guest addresses are read back, so texels of one target can be kept for many
// consecutive frames.
namespace {
std::array<std::atomic<uint64_t>, 8> g_pass_dump_addrs {};
Live::Switch g_pass_dump_addr_count("KYTY_PASS_DUMP_ADDRS", [](const char* value) -> int64_t {
	uint32_t n = 0;
	while (value != nullptr && *value != '\0' && n < g_pass_dump_addrs.size()) {
		char*      end     = nullptr;
		const auto address = std::strtoull(value, &end, 16);
		if (end == value) break;
		if (address != 0) g_pass_dump_addrs[n++].store(address, std::memory_order_relaxed);
		if (*end != ',') break;
		value = end + 1;
	}
	return n;
}); // live, diagnostic
} // namespace

void NoteOutput(uint64_t address, uint32_t width, uint32_t height, int aspect) {
	auto& s = Get();
	if (!s.capturing || address == 0) return;
	if (const auto n = g_pass_dump_addr_count.Get(); n > 0) {
		bool listed = false;
		for (int64_t i = 0; i < n && !listed; i++) {
			listed = g_pass_dump_addrs[static_cast<size_t>(i)].load(std::memory_order_relaxed) ==
			         address;
		}
		if (!listed) return;
	}
	for (const auto& o: s.seg_outputs) {
		if (o.address == address && o.aspect == aspect) return;
	}
	s.seg_outputs.push_back({address, width, height, aspect});
}
} // namespace PassDump

// KYTY_PASS_DUMP: a dispatch and the images it wrote.
static void PassDumpNoteDispatch(const ShaderComputeInputInfo& input_info) {
	if (!PassDump::Capturing() || input_info.stage.program == nullptr ||
	    input_info.stage.resources == nullptr)
		return;
	const auto& program = *input_info.stage.program;
	PassDump::NoteOp('c', program.shader_hash);
	for (uint32_t i = 0; i < program.info.images.size(); i++) {
		if (!program.info.images[i].written) continue;
		const auto r =
		    DecodeNativeDescriptor<ShaderTextureResource>(input_info.stage.resources->images[i]);
		PassDump::NoteOutput(r.Base40(), static_cast<uint32_t>(r.Width5()) + 1u,
		                     static_cast<uint32_t>(r.Height5()) + 1u, 0);
	}
}

// KYTY_FRAME_TRACE=<folder>[:<count>] (diagnostic): while <folder>/trace.now exists, the next
// <count> (default 4000) compute dispatches and draws are logged as "FrameTrace" lines (programs,
// bound images and buffers, render targets; frameTrace.h), then the file is removed. One frame's
// producers and readers of any target, in submission order. Local logs only.
bool FrameTraceTake() {
	struct Request {
		std::filesystem::path trigger;
		uint32_t              count = 4000;
	};
	static constexpr auto request_init = [] {
		Request parsed;
		if (const char* value = std::getenv("KYTY_FRAME_TRACE");
		    value != nullptr && value[0] != '\0') {
			std::string text(value);
			// A ':' after the drive letter belongs to the path.
			if (const auto colon = text.rfind(':'); colon != std::string::npos && colon > 1) {
				parsed.count =
				    static_cast<uint32_t>(std::strtoul(text.c_str() + colon + 1, nullptr, 10));
				text.resize(colon);
			}
			parsed.trigger = std::filesystem::path(text) / "trace.now";
		}
		return parsed;
	};
	static constinit Common::StaticOnce<std::remove_cvref_t<decltype(request_init())>> request_once;
	const Request& request = request_once.Get(request_init);
	if (request.trigger.empty()) return false;
	static std::atomic<uint32_t> left {0};
	static std::atomic<uint32_t> polls {0};
	if (left.load(std::memory_order_relaxed) == 0) {
		if ((polls.fetch_add(1, std::memory_order_relaxed) & 255u) != 0u) return false;
		std::error_code error;
		if (!std::filesystem::exists(request.trigger, error)) return false;
		std::filesystem::remove(request.trigger, error);
		LOGF("FrameTrace: start, %u operations\n", request.count);
		left.store(request.count, std::memory_order_relaxed);
	}
	auto value = left.load(std::memory_order_relaxed);
	while (value != 0 && !left.compare_exchange_weak(value, value - 1, std::memory_order_relaxed)) {
	}
	if (value == 1) LOGF("FrameTrace: end\n");
	return value != 0;
}

static void TraceDispatch(RenderContext& context, const ShaderComputeInputInfo& input_info,
                          const uint32_t* groups, uint64_t args_addr) {
	const auto& request = DispatchTrace();
	const bool  frame   = FrameTraceTake();
	if (!frame && request.hashes.empty() && request.bases.empty()) return;
	const auto& program = *input_info.stage.program;
	// 0 in the list (KYTY_DISPATCH_TRACE=all) traces every program.
	const bool all   = std::ranges::find(request.hashes, uint64_t {0}) != request.hashes.end();
	const auto found = std::ranges::find(request.hashes, program.shader_hash);
	const auto binds = [&] {
		const auto listed = [&](uint64_t base) {
			return std::ranges::find(request.bases, base) != request.bases.end();
		};
		for (uint32_t i = 0; i < program.info.images.size(); i++) {
			if (listed(DecodeNativeDescriptor<ShaderTextureResource>(
			               input_info.stage.resources->images[i])
			               .Base40())) {
				return true;
			}
		}
		for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
			if (listed(DecodeNativeDescriptor<ShaderBufferResource>(
			               input_info.stage.resources->buffers[i])
			               .Base48())) {
				return true;
			}
		}
		return false;
	};
	if (!frame && !all && found == request.hashes.end() && (request.bases.empty() || !binds()))
		return;
	static std::mutex                             mutex;
	static std::unordered_map<uint64_t, uint32_t> counts;
	uint32_t                                      ordinal = 0;
	{
		std::scoped_lock lock(mutex);
		ordinal = counts[program.shader_hash]++;
	}
	if (!frame && ordinal >= request.limit) return;
	std::string text = fmt::format(
	    "{}: hash=0x{:016x} #{} frame={} q={} seq={} tick={} gpu_tick={}",
	    frame ? "FrameTrace CS" : "DispatchTrace", program.shader_hash, ordinal,
	    context.GetGpu().GetFrameNum(), static_cast<int32_t>(HangTrace::CpContextQueue()),
	    HangTrace::CpContextSequence(), context.GetCommandScheduler().CurrentTick(),
	    context.GetCommandScheduler().GetMasterSemaphore().KnownGpuTick());
	if (groups != nullptr) {
		text += fmt::format(" groups={}x{}x{}", groups[0], groups[1], groups[2]);
	} else {
		uint32_t   args[3] {};
		const bool read  = LibKernel::Memory::TryReadBacking(args_addr, args, sizeof(args));
		const bool dirty = context.GetBufferCache().HasGpuDirtyBytes(args_addr, sizeof(args));
		text += fmt::format(" indirect=0x{:x} guest_args={}{}x{}x{}{}", args_addr, read ? "" : "?",
		                    args[0], args[1], args[2], dirty ? " (gpu-dirty)" : "");
	}
	text += " ud:";
	const auto& user_data = input_info.stage.resources->user_data;
	for (size_t i = 0; i < std::min<size_t>(user_data.size(), 16); i++) {
		text += fmt::format(" {:08x}", user_data[i]);
	}
	for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
		const auto r =
		    DecodeNativeDescriptor<ShaderBufferResource>(input_info.stage.resources->buffers[i]);
		text += fmt::format(" | b{}{}=0x{:x}/s{}/n{}/f{}/d{:03x}", i,
		                    program.info.buffers[i].written ? "w" : "", r.Base48(), r.Stride(),
		                    r.NumRecords(), r.RawFormat(), r.DstSelXYZW());
	}
	// The images: t<i>[w][s] = written, sampled; base, format, extent, tile mode.
	for (uint32_t i = 0; i < program.info.images.size(); i++) {
		const auto& image = program.info.images[i];
		const auto  r =
		    DecodeNativeDescriptor<ShaderTextureResource>(input_info.stage.resources->images[i]);
		text += fmt::format(
		    " | t{}{}{}=0x{:x}/f{}/{}x{}x{}/tile{}", i, image.written ? "w" : "",
		    image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled ? "s" : "",
		    r.Base40(), static_cast<uint32_t>(r.Format()), static_cast<uint32_t>(r.Width5()) + 1u,
		    static_cast<uint32_t>(r.Height5()) + 1u, static_cast<uint32_t>(r.Depth()) + 1u,
		    static_cast<uint32_t>(r.TileMode()));
	}
	LOGF("%s\n", text.c_str());
}

// KYTY_DISPATCH_PEEK=<address>+<bytes>[,<address>+<bytes>...] (hexadecimal address, or s<N>[@<hex
// offset>] for the address in user SGPRs N and N + 1, at most 4
// ranges of at most 64 bytes, diagnostic, with KYTY_DISPATCH_TRACE): around every traced dispatch
// (within the trace limit), copies the GPU's bytes of each range before and after it into a
// download buffer and logs them once the tick completed ("DispatchPeek"). The copies wait for all
// earlier work and the dispatch, so the traced dispatch loses its overlap with its neighbours.
struct DispatchPeekRange {
	uint64_t address = 0;
	uint32_t bytes   = 0;
	// s<N>[@<offset>]: the 48-bit address in user SGPRs N and N + 1 (a V# base or a pointer),
	// plus offset; UINT32_MAX for a fixed address.
	uint32_t user_sgpr = UINT32_MAX;
	// b<N>[@<offset>]: the base of the program's buffer binding N (as DispatchTrace lists them),
	// plus offset; UINT32_MAX otherwise.
	uint32_t buffer_slot = UINT32_MAX;
};
static const std::vector<DispatchPeekRange>& DispatchPeekRanges() {
	static const std::vector<DispatchPeekRange> ranges = [] {
		std::vector<DispatchPeekRange> parsed;
		if (const auto* value = std::getenv("KYTY_DISPATCH_PEEK"); value != nullptr) {
			std::string_view text(value);
			while (!text.empty() && parsed.size() < 4) {
				const auto comma = text.find(',');
				const auto item  = std::string(text.substr(0, comma));
				const auto plus  = item.find('+');
				if (plus != std::string::npos) {
					DispatchPeekRange range;
					const auto        base = item.substr(0, plus);
					if (!base.empty() && (base[0] == 's' || base[0] == 'b')) {
						const auto slot =
						    static_cast<uint32_t>(std::strtoul(base.c_str() + 1, nullptr, 10));
						(base[0] == 's' ? range.user_sgpr : range.buffer_slot) = slot;
						const auto at                                          = base.find('@');
						range.address = at == std::string::npos
						                    ? 0
						                    : std::strtoull(base.c_str() + at + 1, nullptr, 16);
					} else {
						range.address = std::strtoull(base.c_str(), nullptr, 16);
					}
					range.bytes =
					    std::min<uint32_t>(static_cast<uint32_t>(std::strtoul(
					                           item.substr(plus + 1).c_str(), nullptr, 0)),
					                       64u) &
					    ~3u;
					if ((range.address != 0 || range.user_sgpr != UINT32_MAX ||
					     range.buffer_slot != UINT32_MAX) &&
					    range.bytes != 0) {
						parsed.push_back(range);
					}
				}
				if (comma == std::string_view::npos) break;
				text.remove_prefix(comma + 1);
			}
		}
		return parsed;
	}();
	return ranges;
}

// KYTY_DISPATCH_DUMP_DIR=<folder> (diagnostic, with KYTY_DISPATCH_TRACE): around every traced
// dispatch (within the trace limit) the GPU's bytes of each bound buffer (at most 256 KiB each) are
// written to <folder>/d<ordinal>_<before|after>_<hash>_b<binding>_<base>.bin once the tick
// completed.
static const std::string& DispatchDumpDir() {
	static const std::string dir = [] {
		const char* value = std::getenv("KYTY_DISPATCH_DUMP_DIR");
		return value != nullptr ? std::string(value) : std::string();
	}();
	return dir;
}

static bool DispatchPeekWanted(const ShaderComputeInputInfo& input_info) {
	const auto& request = DispatchTrace();
	if ((DispatchPeekRanges().empty() && DispatchDumpDir().empty()) || request.hashes.empty())
		return false;
	const auto hash = input_info.stage.program->shader_hash;
	const bool all  = std::ranges::find(request.hashes, uint64_t {0}) != request.hashes.end();
	return all || std::ranges::find(request.hashes, hash) != request.hashes.end();
}

static void DispatchDump(RenderContext& context, CommandBuffer& command,
                         const ShaderComputeInputInfo& input_info, uint32_t phase,
                         uint32_t ordinal) {
	const auto& program = *input_info.stage.program;
	auto&       cache   = context.GetBufferCache();
	struct Piece {
		uint32_t binding = 0;
		uint64_t base    = 0;
		uint64_t offset  = 0;
		uint64_t bytes   = 0;
	};
	std::vector<Piece> pieces;
	uint64_t           total = 0;
	for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
		const auto r =
		    DecodeNativeDescriptor<ShaderBufferResource>(input_info.stage.resources->buffers[i]);
		const auto bytes = std::min<uint64_t>(r.GetSize(), 256u * 1024u) & ~uint64_t {3};
		if (r.Base48() < 0x100000000ull || bytes == 0) continue;
		pieces.push_back({i, r.Base48(), total, bytes});
		total += (bytes + 255u) & ~uint64_t {255};
	}
	if (pieces.empty()) return;
	auto download = std::make_shared<Buffer>(context.GetGraphics(), context.GetCommandScheduler(),
	                                         MemoryUsage::Download, 0, AllFlags, total);
	command.EndRendering();
	for (const auto& piece: pieces) {
		const auto [source, offset] = cache.ObtainBuffer(piece.base, piece.bytes, false);
		if (source == nullptr) continue;
		download->CopyFrom(command, *source, offset, piece.offset, piece.bytes,
		                   vk::AccessFlagBits::eMemoryWrite, vk::AccessFlagBits::eHostRead,
		                   vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite,
		                   vk::AccessFlagBits::eHostRead);
	}
	const auto hash = program.shader_hash;
	context.GetCommandScheduler().DeferOperation([download, pieces, hash, phase, ordinal, total] {
		download->Invalidate(0, total);
		for (const auto& piece: pieces) {
			const auto name =
			    fmt::format("{}/d{:03}_{}_{:016x}_b{}_{:x}.bin", DispatchDumpDir(), ordinal,
			                phase == 0 ? "before" : "after", hash, piece.binding, piece.base);
			if (FILE* file = std::fopen(name.c_str(), "wb"); file != nullptr) {
				std::fwrite(download->Mapped().data() + piece.offset, 1, piece.bytes, file);
				std::fclose(file);
			}
		}
	});
}

// KYTY_CS_VERIFY=<cs hash> (hexadecimal, diagnostic, default off): for every dispatch of this
// compute program, right before the dispatch command, the GPU's bytes (the registered cache buffer,
// no synchronization) of the job table its user data 0/1 point at (256 bytes) and of the source
// records at the table's first qword (up to 64 KiB, at most to the buffer's end) are copied to a
// host-visible ring and, once the tick completed, compared with the guest's bytes read when the
// dispatch was recorded and with the guest's bytes then. "CsVerify" lines: per frame a summary, per
// dispatch whose GPU bytes differ from the recorded guest bytes the first differing offset and
// counts. Finds a CPU write the GPU copy missed (stale source data read through BDA). Local logs
// only.
static uint64_t CsVerifyHash() {
	static const uint64_t hash = [] {
		const auto* value = std::getenv("KYTY_CS_VERIFY");
		return value != nullptr ? std::strtoull(value, nullptr, 16) : uint64_t {0};
	}();
	return hash;
}
static void CsVerifyDispatch(RenderContext& context, CommandBuffer& command,
                             const ShaderComputeInputInfo& input_info, uint32_t groups) {
	constexpr uint64_t                            TableBytes = 256;
	constexpr uint64_t                            SrcBytes   = 64 * 1024;
	constexpr uint64_t                            SlotBytes  = TableBytes + SrcBytes;
	constexpr uint32_t                            Slots      = 1024;
	static std::unique_ptr<Buffer>                download;
	static uint32_t                               next_slot  = 0;
	static int64_t                                last_frame = -1;
	static uint32_t                               ordinal = 0, unregistered = 0, dispatches = 0;
	static std::shared_ptr<std::atomic<uint32_t>> mismatched =
	    std::make_shared<std::atomic<uint32_t>>(0);
	const auto& ud = input_info.stage.resources->user_data;
	if (ud.size() < 2) return;
	const auto frame = static_cast<int64_t>(context.GetGpu().GetFrameNum());
	if (frame != last_frame) {
		if (last_frame >= 0) {
			LOGF("CsVerify: frame=%" PRId64 " dispatches=%u unregistered=%u mismatched_so_far=%u\n",
			     last_frame, dispatches, unregistered, mismatched->load());
		}
		last_frame = frame;
		ordinal = dispatches = unregistered = 0;
	}
	const auto index = ordinal++;
	dispatches++;
	const uint64_t table = ud[0] | (static_cast<uint64_t>(ud[1] & 0xffffu) << 32u);
	if (table == 0) return;
	const auto* table_alias = LibKernel::Memory::GuestBackingAlias(table, TableBytes);
	if (table_alias == nullptr) return;
	uint64_t src = 0;
	std::memcpy(&src, table_alias, sizeof(src));
	src &= 0xffffffffffffull;
	auto& cache = context.GetBufferCache();
	struct Piece {
		uint64_t             address = 0, bytes = 0, slot_offset = 0;
		std::vector<uint8_t> guest;
		bool                 registered = false;
	};
	auto pieces          = std::make_shared<std::array<Piece, 2>>();
	(*pieces)[0].address = table;
	(*pieces)[0].bytes   = TableBytes;
	(*pieces)[1].address = src;
	(*pieces)[1].bytes   = 0;
	if (src != 0) {
		uint64_t bytes = SrcBytes;
		while (bytes > 256 && cache.DebugPeekBuffer(src, bytes).first == nullptr)
			bytes /= 2;
		(*pieces)[1].bytes = bytes;
	}
	if (download == nullptr) {
		download = std::make_unique<Buffer>(context.GetGraphics(), context.GetCommandScheduler(),
		                                    MemoryUsage::Download, 0, AllFlags, SlotBytes * Slots);
	}
	const auto slot = next_slot++ % Slots;
	for (uint32_t k = 0; k < 2; k++) {
		auto& piece = (*pieces)[k];
		if (piece.address == 0 || piece.bytes == 0) continue;
		piece.slot_offset = uint64_t {slot} * SlotBytes + (k == 0 ? 0 : TableBytes);
		const auto* alias = LibKernel::Memory::GuestBackingAlias(piece.address, piece.bytes);
		if (alias == nullptr) continue;
		piece.guest.assign(static_cast<const uint8_t*>(alias),
		                   static_cast<const uint8_t*>(alias) + piece.bytes);
		const auto [source, offset] = cache.DebugPeekBuffer(piece.address, piece.bytes);
		if (source == nullptr) {
			unregistered++;
			continue;
		}
		piece.registered = true;
		download->CopyFrom(command, *source, offset, piece.slot_offset, piece.bytes,
		                   vk::AccessFlagBits::eMemoryWrite, vk::AccessFlagBits::eHostRead,
		                   vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite,
		                   vk::AccessFlagBits::eHostRead);
	}
	const bool table_cpu_dirty = cache.DebugCpuDirty(table, TableBytes);
	const bool src_cpu_dirty =
	    src != 0 && (*pieces)[1].bytes != 0 && cache.DebugCpuDirty(src, (*pieces)[1].bytes);
	auto counter = mismatched;
	context.GetCommandScheduler().DeferOperation([pieces, frame, index, groups, table_cpu_dirty,
	                                              src_cpu_dirty, counter] {
		std::string text;
		for (uint32_t k = 0; k < 2; k++) {
			const auto& piece = (*pieces)[k];
			if (!piece.registered || piece.guest.empty()) continue;
			download->Invalidate(piece.slot_offset, piece.bytes);
			const auto* gpu   = download->Mapped().data() + piece.slot_offset;
			uint32_t    diff  = 0;
			uint64_t    first = UINT64_MAX;
			for (uint64_t w = 0; w + 4 <= piece.bytes; w += 4) {
				if (std::memcmp(gpu + w, piece.guest.data() + w, 4) != 0) {
					if (first == UINT64_MAX) first = w;
					diff++;
				}
			}
			if (diff == 0) continue;
			uint32_t    now_diff = 0;
			const auto* alias    = static_cast<const uint8_t*>(
			    LibKernel::Memory::GuestBackingAlias(piece.address, piece.bytes));
			if (alias != nullptr) {
				for (uint64_t w = 0; w + 4 <= piece.bytes; w += 4) {
					if (std::memcmp(gpu + w, alias + w, 4) != 0) now_diff++;
				}
			}
			uint32_t g = 0, h = 0;
			std::memcpy(&g, gpu + first, 4);
			std::memcpy(&h, piece.guest.data() + first, 4);
			text += fmt::format(" | {} 0x{:x}+0x{:x}: {} dwords differ (vs guest now {}), first "
			                    "+0x{:x} gpu {:08x} guest {:08x}",
			                    k == 0 ? "table" : "src", piece.address, piece.bytes, diff,
			                    now_diff, first, g, h);
		}
		if (!text.empty()) {
			counter->fetch_add(1);
			LOGF(
			    "CsVerify: frame=%" PRId64 " #%u groups=%u cpu_dirty_at_record table=%d src=%d%s\n",
			    frame, index, groups, table_cpu_dirty ? 1 : 0, src_cpu_dirty ? 1 : 0, text.c_str());
		}
	});
}

// phase 0 = before the dispatch, 1 = after it.
static void DispatchPeek(RenderContext& context, CommandBuffer& command,
                         const ShaderComputeInputInfo& input_info, uint32_t phase) {
	const auto hash = input_info.stage.program->shader_hash;
	if (!DispatchDumpDir().empty()) {
		static std::unordered_map<uint64_t, uint32_t> dumps;
		const auto                                    ordinal = dumps[hash]++;
		if (ordinal < DispatchTrace().limit * 2)
			DispatchDump(context, command, input_info, phase, ordinal / 2);
		if (DispatchPeekRanges().empty()) return;
	}
	constexpr uint32_t                            SlotBytes = 4 * 64;
	constexpr uint32_t                            Slots     = 512;
	static std::unique_ptr<Buffer>                download;
	static uint32_t                               next_slot = 0;
	static std::unordered_map<uint64_t, uint32_t> peeks;
	if (peeks[hash] >= DispatchTrace().limit * 2) return;
	const auto ordinal = peeks[hash]++;
	auto&      cache   = context.GetBufferCache();
	if (download == nullptr) {
		download = std::make_unique<Buffer>(context.GetGraphics(), context.GetCommandScheduler(),
		                                    MemoryUsage::Download, 0, AllFlags,
		                                    uint64_t {SlotBytes} * Slots);
	}
	const auto  slot      = next_slot++ % Slots;
	auto        ranges    = DispatchPeekRanges();
	const auto& user_data = input_info.stage.resources->user_data;
	const auto& program   = *input_info.stage.program;
	for (auto& range: ranges) {
		if (range.buffer_slot != UINT32_MAX) {
			range.address += range.buffer_slot < program.info.buffers.size()
			                     ? DecodeNativeDescriptor<ShaderBufferResource>(
			                           input_info.stage.resources->buffers[range.buffer_slot])
			                           .Base48()
			                     : 0;
			continue;
		}
		if (range.user_sgpr == UINT32_MAX) continue;
		const auto low = range.user_sgpr < user_data.size() ? user_data[range.user_sgpr] : 0u;
		const auto high =
		    range.user_sgpr + 1 < user_data.size() ? user_data[range.user_sgpr + 1] : 0u;
		range.address += low | (static_cast<uint64_t>(high & 0xffffu) << 32u);
	}
	command.EndRendering();
	for (uint32_t i = 0; i < ranges.size(); i++) {
		if (ranges[i].address < 0x100000000ull) continue; // a null binding
		const auto [source, offset] = cache.ObtainBuffer(ranges[i].address, ranges[i].bytes, false);
		if (source == nullptr) continue;
		download->CopyFrom(command, *source, offset, uint64_t {slot} * SlotBytes + i * 64u,
		                   ranges[i].bytes, vk::AccessFlagBits::eMemoryWrite,
		                   vk::AccessFlagBits::eHostRead,
		                   vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite,
		                   vk::AccessFlagBits::eHostRead);
	}
	const auto tick = context.GetCommandScheduler().CurrentTick();
	context.GetCommandScheduler().DeferOperation([slot, ranges, hash, phase, ordinal, tick] {
		download->Invalidate(uint64_t {slot} * SlotBytes, SlotBytes);
		const auto* bytes = download->Mapped().data() + uint64_t {slot} * SlotBytes;
		std::string text  = fmt::format("DispatchPeek: hash=0x{:016x} #{} {} tick={}", hash,
		                                ordinal / 2, phase == 0 ? "before" : "after", tick);
		for (uint32_t i = 0; i < ranges.size(); i++) {
			text += fmt::format(" | 0x{:x}:", ranges[i].address);
			for (uint32_t word = 0; word < ranges[i].bytes / 4; word++) {
				uint32_t value = 0;
				std::memcpy(&value, bytes + i * 64u + word * 4u, sizeof(value));
				text += fmt::format(" {:08x}", value);
			}
		}
		LOGF("%s\n", text.c_str());
	});
}

// KYTY_BDA_LIVE_PROBE_CS=<cs hash> (hexadecimal, diagnostic, default off; rtskip DESIGN.md 7): for
// every dispatch of this program, right before the dispatch command, the first 64 bytes of each
// bound buffer as the GPU holds them (the registered cache buffer, no synchronization) are copied
// to a host-visible ring. The guest's bytes and the pages' states (redirected / settled by
// KYTY_BDA_LIVE_PAGES, CPU-dirty, GPU-dirty) are taken when the dispatch is recorded. A device loss
// prints the newest records with the GPU bytes (copies ordered before the hung dispatch completed);
// the first records print at once.
namespace LiveProbe {
constexpr uint32_t Slots    = 64;
constexpr uint32_t Bindings = 8;
constexpr uint32_t Bytes    = 64;
struct Binding {
	uint64_t base = 0, size = 0;
	bool     written = false, copied = false;
	uint32_t pages = 0, live = 0, settled = 0, cpu = 0, gpu = 0;
	bool     sub_cpu = false, sub_gpu = false; // the 4 KiB tracker page of `base`
	uint32_t guest[Bytes / 4] {};
};
struct Record {
	uint64_t ordinal = 0, tick = 0, frame = 0;
	uint32_t count = 0;
	Binding  b[Bindings];
};
std::mutex              g_mutex;
std::unique_ptr<Buffer> g_download;
Record                  g_records[Slots];
uint64_t                g_next = 0;
uint64_t                Hash() {
	static const uint64_t hash = [] {
		const auto* value = std::getenv("KYTY_BDA_LIVE_PROBE_CS");
		return value != nullptr ? std::strtoull(value, nullptr, 16) : uint64_t {0};
	}();
	return hash;
}
std::string Words(const uint32_t* words) {
	std::string text;
	for (uint32_t k = 0; k < Bytes / 4; ++k)
		text += fmt::format(" {:08x}", words[k]);
	return text;
}
void Print(const Record& r, bool gpu) {
	std::printf("BdaLiveProbe #%" PRIu64 " frame %" PRIu64 " tick %" PRIu64 ":\n", r.ordinal,
	            r.frame, r.tick);
	const auto slot = r.ordinal % Slots;
	for (uint32_t i = 0; i < r.count; ++i) {
		const auto& b = r.b[i];
		std::printf("  b%u%s 0x%" PRIx64 "+0x%" PRIx64
		            ": caching pages %u, redirected %u (settled %u), tracker CPU-dirty %u, "
		            "GPU-dirty %u; 4 KiB page of the base: cpu %d gpu %d\n    guest:%s\n",
		            i, b.written ? "w" : "", b.base, b.size, b.pages, b.live, b.settled, b.cpu,
		            b.gpu, b.sub_cpu ? 1 : 0, b.sub_gpu ? 1 : 0, Words(b.guest).c_str());
		if (gpu && b.copied && g_download != nullptr) {
			uint32_t words[Bytes / 4] {};
			std::memcpy(words, g_download->Mapped().data() + (slot * Bindings + i) * Bytes, Bytes);
			std::printf("    gpu:  %s\n", Words(words).c_str());
		}
	}
}
void Note() {
	std::unique_lock lock(g_mutex, std::try_to_lock);
	if (!lock.owns_lock() || g_next == 0) return;
	if (g_download != nullptr) g_download->Invalidate(0, uint64_t {Slots} * Bindings * Bytes);
	std::printf("  BDA live probe at the loss: %" PRIu64
	            " dispatches recorded; the newest (GPU bytes: copies made "
	            "right before each dispatch):\n",
	            g_next);
	for (uint64_t k = g_next > 4 ? g_next - 4 : 0; k < g_next; ++k)
		Print(g_records[k % Slots], true);
}
void Dispatch(RenderContext& context, CommandBuffer& command,
              const ShaderComputeInputInfo& input_info) {
	auto&            cache   = context.GetBufferCache();
	const auto&      program = *input_info.stage.program;
	std::scoped_lock lock(g_mutex);
	if (g_download == nullptr) {
		g_download = std::make_unique<Buffer>(context.GetGraphics(), context.GetCommandScheduler(),
		                                      MemoryUsage::Download, 0, AllFlags,
		                                      uint64_t {Slots} * Bindings * Bytes);
		SetDeviceLossNote(&Note);
	}
	const auto slot = g_next % Slots;
	auto&      r    = g_records[slot];
	r               = {};
	r.ordinal       = g_next++;
	r.tick          = context.GetCommandScheduler().CurrentTick();
	r.frame         = context.GetGpu().GetFrameNum();
	for (uint32_t i = 0; i < program.info.buffers.size() && r.count < Bindings; ++i) {
		const auto d =
		    DecodeNativeDescriptor<ShaderBufferResource>(input_info.stage.resources->buffers[i]);
		auto& b   = r.b[r.count++];
		b.base    = d.Base48();
		b.size    = d.GetSize();
		b.written = program.info.buffers[i].written;
		if (b.base < 0x100000000ull || b.size == 0) continue;
		const auto peek = std::min<uint64_t>(Bytes, b.size) & ~uint64_t {3};
		(void)LibKernel::Memory::TryReadBacking(b.base, b.guest, peek);
		b.sub_cpu        = cache.DebugCpuDirty(b.base & ~uint64_t {4095}, 4096);
		b.sub_gpu        = cache.IsRegionGpuModified(b.base & ~uint64_t {4095}, 4096);
		const auto first = b.base >> BufferCache::CACHING_PAGEBITS;
		const auto last  = (b.base + b.size - 1) >> BufferCache::CACHING_PAGEBITS;
		for (auto page = first; page <= last && b.pages < 4096; ++page) {
			const auto address = page << BufferCache::CACHING_PAGEBITS;
			b.pages++;
			b.live += cache.IsBdaLivePage(address) ? 1u : 0u;
			b.settled += cache.IsBdaLivePageSettled(address) ? 1u : 0u;
			b.cpu += cache.DebugCpuDirty(address, BufferCache::CACHING_PAGESIZE) ? 1u : 0u;
			b.gpu += cache.IsRegionGpuModified(address, BufferCache::CACHING_PAGESIZE) ? 1u : 0u;
		}
		const auto [source, offset] = cache.DebugPeekBuffer(b.base, peek);
		if (source == nullptr) continue;
		g_download->CopyFrom(command, *source, offset, (slot * Bindings + (r.count - 1)) * Bytes,
		                     peek, vk::AccessFlagBits::eMemoryWrite, vk::AccessFlagBits::eHostRead,
		                     vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite,
		                     vk::AccessFlagBits::eHostRead);
		b.copied = true;
	}
	if (r.ordinal < 24) {
		Print(r, false);
		std::fflush(stdout);
	}
}
} // namespace LiveProbe

// nps5 ryindirect KYTY_INDIRECT_GPU_ARGS=1: a direct dispatch that writes a registered indirect
// record block (gpuTouchedPages.h ArgsBlocks) notes the write (the upload keep window) and, with
// KYTY_INDIRECT_GPU_ARGS_PRODUCER_BARRIER (default 1), gets a full barrier after it (compute
// writes before indirect reads, shader reads/writes and transfers), ending any overlap chain.
static std::atomic<uint64_t> g_gpu_args_producer_barriers {0};
static bool                  ProducerBarrierEnabled() {
	static const bool enabled = [] {
		const auto* value = std::getenv("KYTY_INDIRECT_GPU_ARGS_PRODUCER_BARRIER");
		return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
	}();
	return enabled;
}
static void ProducerBarrierAfter(RenderContext& context, CommandBuffer& command,
                                 const ShaderStageRuntime& stage,
                                 const PreparedBindings&   bindings) {
	if (!IndirectGpuArgs::Enabled() || !GpuTouched::g_args_blocks.Active() ||
	    stage.program == nullptr) {
		return;
	}
	const auto& info   = stage.program->info;
	const auto  count  = std::min(info.buffers.size(), bindings.buffer_sources.size());
	const auto  tick   = context.GetCommandScheduler().CurrentTick();
	uint32_t    marked = 0;
	for (size_t i = 0; i < count; i++) {
		const auto& source = bindings.buffer_sources[i];
		if ((info.buffers[i].written || info.buffers[i].atomic) && source.address != 0 &&
		    source.size != 0) {
			marked += GpuTouched::g_args_blocks.NoteWrite(source.address,
			                                              source.address + source.size, tick);
		}
	}
	if (marked == 0 || !ProducerBarrierEnabled()) {
		return;
	}
	g_gpu_args_producer_barriers.fetch_add(1, std::memory_order_relaxed);
	command.BreakDispatchOverlap();
	if (BarrierBatchEnabled()) {
		command.RequestMemoryBarrier(
		    vk::PipelineStageFlagBits2::eComputeShader,
		    vk::AccessFlagBits2::eShaderWrite | vk::AccessFlagBits2::eMemoryWrite,
		    vk::PipelineStageFlagBits2::eDrawIndirect | vk::PipelineStageFlagBits2::eComputeShader |
		        vk::PipelineStageFlagBits2::eTransfer | vk::PipelineStageFlagBits2::eAllGraphics,
		    vk::AccessFlagBits2::eIndirectCommandRead | vk::AccessFlagBits2::eShaderRead |
		        vk::AccessFlagBits2::eShaderWrite | vk::AccessFlagBits2::eTransferRead |
		        vk::AccessFlagBits2::eMemoryRead,
		    BarrierOrigin::IndirectArgs);
	} else {
		vk::MemoryBarrier barrier {};
		barrier.srcAccessMask = vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eMemoryWrite;
		barrier.dstAccessMask = vk::AccessFlagBits::eIndirectCommandRead |
		                        vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite |
		                        vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eMemoryRead;
		command.Handle().pipelineBarrier(
		    vk::PipelineStageFlagBits::eComputeShader,
		    vk::PipelineStageFlagBits::eDrawIndirect | vk::PipelineStageFlagBits::eComputeShader |
		        vk::PipelineStageFlagBits::eTransfer | vk::PipelineStageFlagBits::eAllGraphics,
		    {}, 1, &barrier, 0, nullptr, 0, nullptr);
	}
}

// nps5 ryindirect KYTY_INDIRECT_GPU_ARGS_LOG producer probe: after a direct dispatch whose written
// or atomic binding covers a watched record block (indirectGpuArgs.h), the 64-byte block as the
// GPU holds it in the buffer the cache maps it to now (copied right after the dispatch, full
// barriers, printed at completion), with the binding's own host buffer for comparison. Rate as
// the [ryind] lines (per shader and block).
namespace RyProbe {
constexpr uint32_t                     Slots = 256;
constexpr uint32_t                     Bytes = 64;
std::mutex                             g_mutex;
std::unique_ptr<Buffer>                g_download;
uint64_t                               g_next = 0;
std::unordered_map<uint64_t, uint64_t> g_counts;
// Whole lists (written bindings other than the block, up to 64 KiB): nonzero dwords and the last
// nonzero index, to compare with the counters (slots a classifier's atomics handed out).
constexpr uint32_t      ListSlots = 32;
constexpr uint64_t      ListBytes = 64 * 1024;
std::unique_ptr<Buffer> g_lists;
uint64_t                g_next_list = 0;
void After(RenderContext& context, CommandBuffer& command, const ShaderStageRuntime& stage,
           const PreparedBindings& bindings, bool async) {
	auto& probes = IndirectGpuArgs::g_probe_ranges;
	if (!probes.Active() || stage.program == nullptr) {
		return;
	}
	const auto& info    = stage.program->info;
	const auto  count   = std::min(info.buffers.size(), bindings.buffer_sources.size());
	const auto  written = [&](size_t i) {
		const auto& source = bindings.buffer_sources[i];
		return (info.buffers[i].written || info.buffers[i].atomic) && source.address != 0 &&
		       source.size != 0;
	};
	uint64_t block = 0;
	for (size_t i = 0; i < count && block == 0; i++) {
		if (written(i)) {
			const auto& source = bindings.buffer_sources[i];
			block              = probes.Find(source.address, source.address + source.size);
		}
	}
	if (block == 0) {
		return;
	}
	std::scoped_lock lock(g_mutex);
	const auto       n = g_counts[stage.program->shader_hash ^ block]++;
	if (!IndirectGpuArgs::LogRequest().ShouldPrint(n)) {
		return;
	}
	if (g_download == nullptr) {
		g_download =
		    std::make_unique<Buffer>(context.GetGraphics(), context.GetCommandScheduler(),
		                             MemoryUsage::Download, 0, AllFlags, uint64_t {Slots} * Bytes);
	}
	auto&      cache = context.GetBufferCache();
	const auto head  = fmt::format(
	    "[ryprobe] after CS 0x{:016x} #{} frame {} tick {} done {} q{} block 0x{:010x}",
	    stage.program->shader_hash, n, context.GetGpu().GetFrameNum(),
	    context.GetCommandScheduler().CurrentTick(),
	    context.GetCommandScheduler().GetMasterSemaphore().KnownGpuTick(), async ? 1 : 0, block);
	// Every written binding of the dispatch (up to 6): the one over the block from the block on,
	// the others from their start (a classifier's lists next to its counters).
	uint32_t taken = 0;
	for (size_t i = 0; i < count && taken < 6; i++) {
		if (!written(i)) {
			continue;
		}
		const auto& source = bindings.buffer_sources[i];
		const bool  over   = block >= source.address && block < source.address + source.size;
		const auto  at     = over ? block : source.address;
		const auto  bytes  = std::min<uint64_t>(Bytes, source.address + source.size - at) & ~3ull;
		const auto  bind_host =
		    i < bindings.buffers.size()
		        ? std::bit_cast<uint64_t>(static_cast<VkBuffer>(bindings.buffers[i].buffer))
		        : uint64_t {0};
		const auto bind_off = i < bindings.buffers.size() ? bindings.buffers[i].offset : 0;
		auto text = fmt::format("{} b{}{} guest 0x{:010x}+0x{:x} bind host 0x{:x}+0x{:x}", head, i,
		                        info.buffers[i].atomic ? " atomic" : "", source.address,
		                        source.size, bind_host, bind_off);
		const auto [peek, peek_off] = cache.DebugPeekBuffer(
		    at,
		    over ? bytes
		         : std::max<uint64_t>(bytes, std::min<uint64_t>(source.size, ListBytes) & ~3ull));
		if (peek == nullptr || bytes == 0 || peek_off + bytes > peek->Size()) {
			std::fprintf(stderr, "%s; cache: none\n", text.c_str());
			continue;
		}
		const auto cache_host = std::bit_cast<uint64_t>(static_cast<VkBuffer>(peek->Handle()));
		text += fmt::format("; cache host 0x{:x}+0x{:x}{} at 0x{:010x}", cache_host, peek_off,
		                    cache_host != bind_host ? " ALIAS" : "", at);
		const auto whole = over ? 0 : std::min<uint64_t>(source.size, ListBytes) & ~3ull;
		if (whole > Bytes && peek_off + whole <= peek->Size()) {
			if (g_lists == nullptr) {
				g_lists = std::make_unique<Buffer>(
				    context.GetGraphics(), context.GetCommandScheduler(), MemoryUsage::Download, 0,
				    AllFlags, uint64_t {ListSlots} * ListBytes);
			}
			const auto list_slot = g_next_list++ % ListSlots;
			g_lists->CopyFrom(command, *peek, peek_off, list_slot * ListBytes, whole);
			taken++;
			context.GetCommandScheduler().DeferPriorityOperation(
			    [list_slot, whole, text = std::move(text)] {
				    g_lists->Invalidate(list_slot * ListBytes, whole);
				    const auto* words = reinterpret_cast<const uint32_t*>(g_lists->Mapped().data() +
				                                                          list_slot * ListBytes);
				    uint64_t    nonzero = 0, last = 0;
				    for (uint64_t k = 0; k < whole / 4; k++) {
					    if (words[k] != 0) {
						    nonzero++;
						    last = k;
					    }
				    }
				    std::fprintf(stderr,
				                 "%s; gpu list %llu of %llu dwords nonzero, last nonzero "
				                 "index %llu, first %s\n",
				                 text.c_str(), static_cast<unsigned long long>(nonzero),
				                 static_cast<unsigned long long>(whole / 4),
				                 static_cast<unsigned long long>(last),
				                 IndirectGpuArgs::FormatWords(words, 8).c_str());
			    });
			continue;
		}
		const auto slot = g_next++ % Slots;
		g_download->CopyFrom(command, *peek, peek_off, slot * Bytes, bytes);
		taken++;
		context.GetCommandScheduler().DeferPriorityOperation([slot, bytes, text = std::move(text)] {
			// No lock: the op may run on this thread while After() holds g_mutex; the
			// download buffer is created once and never replaced.
			uint32_t words[Bytes / 4] {};
			g_download->Invalidate(slot * Bytes, Bytes);
			std::memcpy(words, g_download->Mapped().data() + slot * Bytes, bytes);
			std::fprintf(
			    stderr, "%s; gpu %s\n", text.c_str(),
			    IndirectGpuArgs::FormatWords(words, static_cast<uint32_t>(bytes / 4)).c_str());
		});
	}
}
} // namespace RyProbe

static void PrintDispatchOverlap(bool enabled) {
	const auto now = static_cast<int64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                          std::chrono::steady_clock::now().time_since_epoch())
	                                          .count());
	auto last = g_overlap_last_print_ns.load(std::memory_order_relaxed);
	if (last == 0) {
		g_overlap_last_print_ns.store(now, std::memory_order_relaxed);
		return;
	}
	if (now - last < 10'000'000'000ll ||
	    !g_overlap_last_print_ns.compare_exchange_strong(last, now, std::memory_order_relaxed)) {
		return;
	}
	const auto direct   = g_overlap_direct.exchange(0, std::memory_order_relaxed);
	const auto pairs    = g_overlap_pairs.exchange(0, std::memory_order_relaxed);
	const auto taken    = g_overlap_taken.exchange(0, std::memory_order_relaxed);
	const auto indirect = g_overlap_indirect.exchange(0, std::memory_order_relaxed);
	const auto empty    = g_overlap_empty_indirect.exchange(0, std::memory_order_relaxed);
	// Console and log (the launcher does not keep stdout).
	Log::WriteToConsoleAndLog(fmt::format(
	    "DispatchOverlap 10s ({}{}): {} direct dispatches, {} unordered pairs ({:.1f}%), {} "
	    "overlapped, "
	    "{} indirect ({} empty skipped)\n",
	    enabled ? "on" : "off", DispatchOverlapUploadsEnabled() ? ", uploads" : "", direct, pairs,
	    direct != 0 ? 100.0 * static_cast<double>(pairs) / static_cast<double>(direct) : 0.0, taken,
	    indirect, empty));
	if (IndirectGpuArgs::Enabled()) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "IndirectGpuArgs 10s: {} backing decisions refused (GPU-written record), {} overlap "
		    "hazard breaks, {} producer barriers, {} upload bytes kept on the GPU\n",
		    g_gpu_args_kept.exchange(0, std::memory_order_relaxed),
		    g_gpu_args_breaks.exchange(0, std::memory_order_relaxed),
		    g_gpu_args_producer_barriers.exchange(0, std::memory_order_relaxed),
		    g_indirect_args_kept_bytes.exchange(0, std::memory_order_relaxed)));
	}
	if (const auto& prefill = MetaReadState::PrefillRequest();
	    prefill.Active() || prefill.rejected != 0) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "[rylight] 10s: {} scratch bindings ({} bytes bound), {} listed bindings left alone; "
		    "KYTY_CS_PREFILL {} bindings, {} items rejected\n",
		    g_prefill_fills.exchange(0, std::memory_order_relaxed),
		    g_prefill_bytes.exchange(0, std::memory_order_relaxed),
		    g_prefill_skips.exchange(0, std::memory_order_relaxed), prefill.entries.size(),
		    prefill.rejected));
	}
}

static void CountDispatchOverlap(bool unordered, bool enabled) {
	g_overlap_direct.fetch_add(1, std::memory_order_relaxed);
	if (unordered) {
		g_overlap_pairs.fetch_add(1, std::memory_order_relaxed);
		if (enabled) {
			g_overlap_taken.fetch_add(1, std::memory_order_relaxed);
		}
	}
	PrintDispatchOverlap(enabled);
}

// KYTY_GPU_HAZARD (render.h): what a direct dispatch reads and writes, from its committed bindings.
// Guest ranges: each buffer binding's guest range (written if the program writes that buffer), each
// image binding's guest data, stencil and metadata ranges (written for storage writes). Host
// ranges: each buffer binding's host buffer byte range and each image's whole host image. Anything
// the program can reach outside its bindings makes the access imprecise.
static void CollectDispatchAccess(TextureCache& textures, const ShaderStageRuntime& stage,
                                  const PreparedBindings&        bindings,
                                  CommandBuffer::DispatchAccess& out) {
	out.Clear();
	const auto& program = *stage.program;
	const auto& info    = program.info;
	if (program.has_address_writes || info.uses_dma || info.bda_writes || info.uses_bvh ||
	    info.ray_query_sites != 0 || bindings.shared_memory.buffer != nullptr ||
	    bindings.gds.buffer != nullptr || !bindings.bindless_heaps.empty() ||
	    !bindings.bindless_patches.empty() ||
	    bindings.buffer_sources.size() != info.buffers.size() ||
	    bindings.buffers.size() != info.buffers.size() ||
	    bindings.images.size() != info.images.size() ||
	    ShaderRecompiler::IR::FindBinding(
	        program.bindings, ShaderRecompiler::IR::DescriptorBindingKind::Gds) != nullptr) {
		out.precise = false;
		return;
	}
	auto bits = [](auto handle) {
		return std::bit_cast<uint64_t>(static_cast<typename decltype(handle)::CType>(handle));
	};
	for (uint32_t i = 0; i < info.buffers.size(); i++) {
		const auto& resource = info.buffers[i];
		if (resource.indirect_root != ShaderRecompiler::IR::BufferResource::NoIndirectBuffer ||
		    !resource.indirect_resources.empty()) {
			out.precise = false;
			return;
		}
		const auto& source = bindings.buffer_sources[i];
		const auto& host   = bindings.buffers[i];
		if (source.address == 0 || source.size == 0 || host.buffer == nullptr) {
			continue;
		}
		const bool write = resource.written || resource.atomic;
		out.guest.push_back({0, source.address, source.address + source.size, write});
		const auto handle = bits(host.buffer);
		const auto end    = host.range == VK_WHOLE_SIZE ? UINT64_MAX : host.offset + host.range;
		out.host.push_back({handle, host.offset, end, write});
		out.handles.push_back(handle);
	}
	for (uint32_t i = 0; i < info.images.size(); i++) {
		const auto& resource = info.images[i];
		if (resource.bindless || resource.runtime || !resource.indirect_resources.empty() ||
		    resource.indirect_root != ShaderRecompiler::IR::ImageResource::NoIndirectImage) {
			out.precise = false;
			return;
		}
		const auto& binding = bindings.images[i];
		if (binding.image_view == nullptr) {
			continue;
		}
		auto* image = textures.TryGetImage(binding.image_id);
		if (image == nullptr || !image->backing.image) {
			// A null-image fallback (no guest memory) or an image the binding no longer names.
			if (resource.written) {
				out.precise = false;
				return;
			}
			continue;
		}
		const bool write =
		    (resource.written || resource.atomic) &&
		    resource.resource_class == ShaderRecompiler::IR::ImageResourceClass::Storage;
		const bool any_write = resource.written || resource.atomic;
		if (any_write && !write) {
			out.precise = false; // a write through a non-storage class: not modelled
			return;
		}
		auto add = [&](const GuestRange& range) {
			if (range.size != 0) {
				out.guest.push_back({0, range.address, range.address + range.size, write});
			}
		};
		add(image->info.data);
		if (image->info.HasStencil()) {
			add(image->info.stencil);
		}
		if (image->info.HasMetadata()) {
			add(image->info.metadata.range);
		}
		const auto handle = bits(image->backing.image);
		out.host.push_back({handle, 0, UINT64_MAX, write});
		out.handles.push_back(handle);
	}
}

static bool FillSourcesDisjoint(std::span<const ShaderRecompiler::IR::DescriptorValue> sources,
                                 GuestRange destination, uint32_t output_buffer = UINT32_MAX) {
	for (uint32_t i = 0; i < sources.size(); ++i) {
		if (i == output_buffer) continue;
		const auto source = DecodeNativeDescriptor<ShaderBufferResource>(sources[i]);
		const auto bytes  = source.GetSize();
		if (source.Base48() < destination.End() && destination.address < source.Base48() + bytes)
			return false;
	}
	return true;
}

// KYTY_COMPUTE_META_CLEAR_DISPATCH=1 (default off; upstream 01ce97388's behaviour): a dispatch
// whose buffer writes recorded a metadata clear (UpdateComputeMetaClears) still runs, so its guest
// writes to the metadata memory are kept for readers that reuse it as an ordinary buffer. Off, the
// recorded clear consumes the dispatch, as before.
static bool ComputeMetaClearDispatchEnabled() {
	static const bool enabled = [] {
		const auto* value = std::getenv("KYTY_COMPUTE_META_CLEAR_DISPATCH");
		return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
	}();
	return enabled;
}

// KYTY_HTILE_RMW_CLEAR=1 (default off, PPSA26344 preset; based on Erlou93/KytyPS5-Yotei, a port of
// peepostare dbeff606): a dispatch that reads and rewrites one depth surface's HTile in place still
// runs, and the clear is recorded for the next draw. Ghost of Yotei clears each shadow map's HTile
// this way (CS b25b01ff1361e795); UpdateComputeMetaClears never takes a read metadata buffer, so
// the shadow maps were never cleared and every caster failed the depth test (no moonlight).
static void RecordHtileRewriteClear(TextureCache& cache, const ShaderComputeInputInfo& input) {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_HTILE_RMW_CLEAR");
		return value != nullptr && value[0] == '1';
	}();
	if (!enabled) {
		return;
	}
	const auto& program   = *input.stage.program;
	const auto& resources = *input.stage.resources;
	if (program.info.has_bitwise_xor) {
		return;
	}
	const auto count = std::min(program.info.buffers.size(), resources.buffers.size());
	uint64_t   meta  = 0;
	for (size_t i = 0; i < count; i++) {
		if (!program.info.buffers[i].written) {
			continue;
		}
		const auto descriptor = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
		if (!cache.IsMeta(descriptor.Base48())) {
			continue;
		}
		// Several metadata surfaces, or a write-only clear (UpdateComputeMetaClears handles that
		// one).
		if (meta != 0 || !program.info.buffers[i].read) {
			return;
		}
		meta = descriptor.Base48();
	}
	if (meta != 0 && cache.ClearMeta(meta)) {
		static std::atomic<uint32_t> logged {0};
		if (logged.fetch_add(1, std::memory_order_relaxed) < 16u) {
			LOGF("HTILE_RMW_CLEAR: CS 0x%016" PRIx64 " meta 0x%" PRIx64 "\n", program.shader_hash,
			     meta);
		}
	}
}

// Whether a metadata clear was recorded.
bool RenderExecutor::UpdateComputeMetaClears(const ShaderComputeInputInfo& input,
                                             const CommandBuffer& buffer, bool* keep_dispatch) {
	const auto& program   = *input.stage.program;
	const auto& resources = *input.stage.resources;
	if (resources.buffers.size() != program.info.buffers.size()) {
		EXIT("compute runtime buffer count does not match shader metadata\n");
	}
	auto& cache = buffer.GetContext().GetTextureCache();
	// KYTY_META_TRACE: the buffers of this dispatch that hold the traced metadata address.
	if (const auto traced = MetaTraceAddress(); traced != 0) {
		for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
			const auto& resource = program.info.buffers[i];
			const auto  descriptor =
			    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
			const auto base = descriptor.Base48();
			const auto size = descriptor.GetSize();
			if (traced >= base && traced - base < std::max<uint64_t>(size, 1) && MetaTraceLine()) {
				LOGF("MetaTrace: frame %d CS 0x%016" PRIx64 " buffer %u base 0x%" PRIx64
				     " size 0x%" PRIx64 " written %d read %d xor %d base_is_meta %d exact %d\n",
				     static_cast<int>(m_context.GetGpu().GetFrameNum()), program.shader_hash, i,
				     base, size, resource.written ? 1 : 0, resource.read ? 1 : 0,
				     program.info.has_bitwise_xor ? 1 : 0, cache.IsMeta(base) ? 1 : 0,
				     base == traced ? 1 : 0);
			}
		}
	}
	for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
		const auto& resource   = program.info.buffers[i];
		const auto  descriptor = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
		// Reads and transforms of metadata do not establish a clear state.
		if ((!resource.written || resource.read) && cache.IsMeta(descriptor.Base48())) {
			return false;
		}
	}

	// memtrk: KYTY_META_EXPORT_NOT_CLEAR=1 (default off). A dispatch that writes metadata AND other
	// outputs (a storage image, or a buffer that is not metadata) is a surface export, not a clear:
	// UE5 Nanite writes scene depth and its HTILE from one compute pass. Recording it as a clear
	// skipped the dispatch and made the next depth-target use load with CLEAR, which wiped the
	// exported depth (SAROS: only the rasterised character keeps depth; the world is fogged out).
	// On, such a dispatch runs and its metadata stops being clear. KYTY_META_CLEAR_LOG=1 prints
	// each compute shader's classification once (clear / export / ignored-xor).
	static const bool export_not_clear = [] {
		const auto* value = std::getenv("KYTY_META_EXPORT_NOT_CLEAR");
		return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
	}();
	static const bool meta_log = [] {
		const auto* value = std::getenv("KYTY_META_CLEAR_LOG");
		return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
	}();
	uint32_t meta_writes = 0, other_buffer_writes = 0, image_writes = 0;
	for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
		if (!program.info.buffers[i].written) continue;
		const auto descriptor = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
		if (cache.IsMeta(descriptor.Base48())) {
			meta_writes++;
		} else {
			other_buffer_writes++;
		}
	}
	for (const auto& image: program.info.images) {
		image_writes += image.written ? 1u : 0u;
	}
	const bool is_export = meta_writes != 0 && (other_buffer_writes != 0 || image_writes != 0);
	if (meta_log && meta_writes != 0) {
		static std::mutex                   log_mutex;
		static std::unordered_set<uint64_t> logged;
		bool                                first = false;
		{
			std::scoped_lock lock(log_mutex);
			first = logged.insert(program.shader_hash).second;
		}
		if (first) {
			std::fprintf(stderr,
			             "[memtrk] meta-writing CS 0x%016" PRIx64
			             ": %u metadata buffers, %u other buffers, %u images "
			             "written, xor %d -> %s\n",
			             program.shader_hash, meta_writes, other_buffer_writes, image_writes,
			             program.info.has_bitwise_xor ? 1 : 0,
			             program.info.has_bitwise_xor ? "ignored (xor)"
			             : is_export ? (export_not_clear ? "export (runs, metadata expanded)"
			                                             : "export recorded as CLEAR (switch off)")
			                         : "clear");
		}
	}
	// memtrk: KYTY_HTILE_CS_EXPAND=1 (default off). A compute pass that writes only HTILE is not
	// necessarily a fast clear: it may initialise HTILE to "expanded" before a raw depth export
	// (UE5 Nanite writes scene depth from compute afterwards). Kyty does not decode the HTILE
	// values, so recording it as a clear made every following depth bind load CLEAR and wipe the
	// exported depth (SAROS r93mx2: the scene depth 0x3079090000 loads CLEAR at each bind). On,
	// such a dispatch runs and leaves the metadata expanded; draws that clear depth themselves
	// still do.
	static const bool cs_expand = [] {
		const auto* value = std::getenv("KYTY_HTILE_CS_EXPAND");
		return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
	}();
	if (cs_expand && meta_writes != 0 && !is_export && !program.info.has_bitwise_xor) {
		for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
			if (!program.info.buffers[i].written) continue;
			const auto descriptor =
			    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
			(void)cache.ExpandMeta(descriptor.Base48());
		}
		return false;
	}
	if (export_not_clear && is_export) {
		for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
			if (!program.info.buffers[i].written) continue;
			const auto descriptor =
			    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
			(void)cache.ExpandMeta(descriptor.Base48());
		}
		return false;
	}

	bool cleared = false;
	if (!program.info.has_bitwise_xor) {
		for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
			const auto& resource = program.info.buffers[i];
			if (resource.written) {
				const auto descriptor =
				    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
				// KYTY_HTILE_SIZE_RULE: a write-only fill larger than the HTILE at its base is no
				// clear.
				const bool oversized =
				    !resource.read && TextureCache::HtileSizeRuleEnabled() &&
				    cache.OversizedMetaWrite(descriptor.Base48(), descriptor.GetSize());
				const bool meta_cleared =
				    oversized ? false
				    : resource.read
				        ? cache.ClearMeta(descriptor.Base48())
				        : cache.ClearMetaRange(descriptor.Base48(), descriptor.GetSize());
				// KYTY_META_CLEAR_COVER: a write-only fill that starts below a metadata surface
				// and covers it clears it too; the dispatch still runs (only an exact clear is
				// consumed), so the bytes before the surface are written as before.
				if (!resource.read && MetaClearCoverEnabled()) {
					const auto covered =
					    cache.ClearMetaCovered(descriptor.Base48(), descriptor.GetSize());
					if (covered != 0 && MetaTraceAddress() != 0 && MetaTraceLine()) {
						LOGF("MetaTrace: CS 0x%016" PRIx64 " buffer %u base 0x%" PRIx64
						     " covered %u metadata surfaces\n",
						     program.shader_hash, i, descriptor.Base48(), covered);
					}
				}
				cleared |= meta_cleared;
				// KYTY_CMASK_MSAA (usa-ratt/KytyPS5-GT7 8a0b6058f): a colour target keeps its
				// CMASK at the same address as this HTile: the fill still runs for it.
				// nps5 layerclr: KYTY_CMASK_FILL_CLEAR registers colour CMASK bases too, so the
				// fill leaves its cleared word in memory and its known-fill record for the bind.
				if (keep_dispatch != nullptr && meta_cleared &&
				    (CmaskMsaaEnabled() || CmaskFillClearEnabled()) &&
				    CmaskFillClear::KeepsFillDispatch(CmaskMsaaEnabled(), CmaskFillClearEnabled(),
				                                      meta_cleared,
				                                      cache.IsColorMeta(descriptor.Base48()))) {
					*keep_dispatch = true;
					if (CmaskFillClearEnabled()) {
						static std::atomic<uint32_t> logged {0};
						if (logged.fetch_add(1, std::memory_order_relaxed) < 16u) {
							std::fprintf(
							    stderr,
							    "[layerclr] CS %016" PRIx64 " fill 0x%" PRIx64 "+0x%" PRIx64
							    " of a colour CMASK also matched an HTILE key: kept running\n",
							    program.shader_hash, descriptor.Base48(), descriptor.GetSize());
						}
					}
				}
			}
		}
	}
	return cleared;
}

bool ResolveComputeBufferFill(const ShaderComputeInputInfo& input, uint32_t group_x,
                              uint32_t group_y, uint32_t group_z, uint32_t mode,
                              ShaderBufferResource& resolved_descriptor, uint32_t& resolved_clear,
                              uint64_t& resolved_size) {
	const auto& resources = *input.stage.resources;
	const auto& fill      = resources.uniform_fill;
	if (fill.kind != ShaderRecompiler::IR::UniformFillKind::Buffer) {
		return false;
	}
	const auto element_size = fill.words * sizeof(uint32_t);
	const auto descriptor =
	    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[fill.resource]);
	constexpr std::array formats {
	    Prospero::BufferFormat::k32UInt, Prospero::BufferFormat::k32_32UInt,
	    Prospero::BufferFormat::k32_32_32UInt, Prospero::BufferFormat::k32_32_32_32UInt};
	if (descriptor.Stride() != element_size || descriptor.Format() != formats[fill.words - 1] ||
	    descriptor.SwizzleEnabled() || descriptor.IndexStride() != 0 || descriptor.AddTid() ||
	    descriptor.Base48() == 0) {
		return false;
	}
	if (input.threads_num[0] == 0 || input.threads_num[0] != fill.group_stride[0] ||
	    input.threads_num[1] != 1 || input.threads_num[2] != 1 || group_x == 0 || group_y != 1 ||
	    group_z != 1 || mode != (input.dispatch_thread_dimensions ? 0x61u : 0x41u)) {
		return false;
	}
	const uint64_t invocations = input.dispatch_thread_dimensions
	                                 ? group_x
	                                 : static_cast<uint64_t>(group_x) * input.threads_num[0];
	const auto     size        = descriptor.GetSize();
	if (invocations != descriptor.NumRecords() || size == 0 || size > UINT32_MAX ||
	    (input.dispatch_thread_dimensions &&
	     (group_x % input.threads_num[0] != 0 || input.dispatch_threads_num[0] != group_x ||
	      input.dispatch_threads_num[1] != 1 || input.dispatch_threads_num[2] != 1))) {
		return false;
	}
	if (!FillSourcesDisjoint(resources.buffers, {descriptor.Base48(), size}, fill.resource))
		return false;
	resolved_descriptor = descriptor;
	resolved_clear      = fill.value;
	resolved_size       = size;
	return true;
}

// KYTY_SPARSE_FILLS=1 (default off, read once; adapted from usa-ratt/KytyPS5-GT7 4409d9020): a
// uniform compute buffer fill (ResolveComputeBufferFill) that no image took as a clear, over memory
// with holes in its mappings (sparse memory), fills each mapped piece on the GPU, as the hardware's
// writes land there, and the dispatch is skipped; the holes are left alone, where the hardware
// drops the writes. A binding stops at the first hole, so the dispatch never reached the mapped
// pages past it (none at all when the first page is a hole). False (the dispatch runs) for a range
// without holes or with more than 16384 mapped pieces.
static bool TryFillMappedParts(RenderContext& context, const ShaderComputeInputInfo& input,
                               uint32_t group_x, uint32_t group_y, uint32_t group_z,
                               uint32_t mode) {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_SPARSE_FILLS");
		return value != nullptr && value[0] == '1';
	}();
	if (!enabled ||
	    input.stage.resources->uniform_fill.kind != ShaderRecompiler::IR::UniformFillKind::Buffer) {
		return false;
	}
	ShaderBufferResource descriptor;
	uint32_t             value = 0;
	uint64_t             size  = 0;
	if (!ResolveComputeBufferFill(input, group_x, group_y, group_z, mode, descriptor, value,
	                              size)) {
		return false;
	}
	const auto base   = descriptor.Base48();
	const auto prefix = Libs::LibKernel::Memory::ClampRangeSizeQuiet(base, size);
	if (prefix == size || (base & 3u) != 0 || (size & 3u) != 0) {
		return false;
	}
	constexpr size_t                           MaxSpans = 16384;
	std::vector<std::pair<uint64_t, uint64_t>> spans;
	if (!Libs::LibKernel::Memory::CommittedSpans(base, size, MaxSpans, &spans)) {
		return false;
	}
	uint64_t mapped = 0;
	for (const auto& span: spans) {
		mapped += span.second;
	}
	context.GetBufferCache().FillMappedSpans(spans, value);
	static std::atomic<uint32_t> logged {0};
	if (logged.fetch_add(1, std::memory_order_relaxed) < 32) {
		LOGF("GraphicsRenderDispatchDirect: buffer fill 0x%012" PRIx64 "+0x%" PRIx64
		     " with 0x%08x by cs %016" PRIx64 " over memory with holes: its %zu mapped pieces "
		     "(0x%" PRIx64 " bytes) filled, the holes left alone (a dispatch stops at the first, "
		     "0x%" PRIx64 " in; KYTY_SPARSE_FILLS)\n",
		     base, size, value, input.stage.program->shader_hash, spans.size(), mapped, prefix);
	}
	return true;
}

// nps5 rylight KYTY_CS_PREFILL=<cs hash>:<buffer index>:<hex word>[,...] (metaReadState.h; default
// off, read once), stage 1b: a listed program's listed buffer binding that the program reads and
// does not write is bound to a host scratch buffer holding the word (after the bindings were
// resolved, before they are committed), so a compute pass that reads HTILE / CMASK bytes as a tile
// mask sees the state the console's hardware would have left there. Guest memory, the buffer
// cache and the texture cache are not touched and no GPU command is recorded. One
// "[rylight] prefill" line per binding and range change (8 at most per binding), "[rylight] 10s"
// counts with the overlap line.
// nps5 rylight KYTY_WATCH_CS_IMAGE=<cs hash>:<image slot>[,...] (diagnostic, default off, read
// once, at most 4 entries; KYTY_WATCH_CS_IMAGE_AFTER=<guest frame> arms it from that frame on): at
// each dispatch of a listed CS the guest data range of the image bound at that slot becomes a
// watched range (WatchRange::SetDynamic; the last 4 distinct ranges of each entry, so frame sets
// that alternate between two targets stay watched), and the KYTY_WATCH_RANGE reporting names
// every texture-cache and buffer operation on it (upload, alias sync, takes buffer bytes, clear,
// fill) with the GPU op that ran last. Raise KYTY_WATCH_RANGE_LINES (default 400). One
// "[rylight] watch" line per new range.
struct CsImageWatch {
	uint64_t                                     hash = 0;
	uint32_t                                     slot = 0;
	std::array<std::pair<uint64_t, uint64_t>, 4> ranges {};
	uint32_t                                     next = 0;
};

static std::vector<CsImageWatch>& CsImageWatches() {
	static std::vector<CsImageWatch> watches = [] {
		std::vector<CsImageWatch> list;
		const char*               text = std::getenv("KYTY_WATCH_CS_IMAGE");
		std::string_view          rest(text != nullptr ? text : "");
		while (!rest.empty() && list.size() < 4) {
			const auto comma = rest.find(',');
			const auto item  = MetaReadState::Trim(rest.substr(0, comma));
			const auto colon = item.find(':');
			uint64_t   hash  = 0;
			uint32_t   slot  = 0;
			if (colon != std::string_view::npos &&
			    MetaReadState::ParseHex(MetaReadState::Trim(item.substr(0, colon)), 16, hash) &&
			    hash != 0 &&
			    MetaReadState::ParseIndex(MetaReadState::Trim(item.substr(colon + 1u)), slot)) {
				list.push_back({hash, slot});
			}
			if (comma == std::string_view::npos) {
				break;
			}
			rest.remove_prefix(comma + 1u);
		}
		return list;
	}();
	return watches;
}

static void NoteCsImageWatch(RenderContext& context, const ShaderComputeInputInfo& input,
                             const PreparedBindings& bindings) {
	static const uint64_t after = [] {
		const char* value = std::getenv("KYTY_WATCH_CS_IMAGE_AFTER");
		return value != nullptr ? std::strtoull(value, nullptr, 0) : 0ull;
	}();
	const auto frame = static_cast<uint64_t>(context.GetGpu().GetFrameNum());
	if (frame < after) {
		return;
	}
	auto&      watches = CsImageWatches();
	const auto hash    = input.stage.program->shader_hash;
	for (size_t e = 0; e < watches.size(); e++) {
		auto& watch = watches[e];
		if (watch.hash != hash || watch.slot >= bindings.images.size() ||
		    !bindings.images[watch.slot].image_id) {
			continue;
		}
		auto& textures = context.GetTextureCache();
		auto* image    = textures.TryGetImage(bindings.images[watch.slot].image_id);
		if (image == nullptr || image->info.data.Empty()) {
			continue;
		}
		const std::pair<uint64_t, uint64_t> range {image->info.data.address, image->info.data.size};
		if (std::find(watch.ranges.begin(), watch.ranges.end(), range) != watch.ranges.end()) {
			continue;
		}
		const auto ring    = watch.next++ % watch.ranges.size();
		watch.ranges[ring] = range;
		WatchRange::SetDynamic(static_cast<uint32_t>(e * watch.ranges.size() + ring), range.first,
		                       range.second);
		Log::WriteToConsoleAndLog(fmt::format(
		    "[rylight] watch CS {:016x} t{} 0x{:x}+0x{:x} {} {}x{} (watch slot {}) frame {}\n",
		    hash, watch.slot, range.first, range.second, vk::to_string(image->backing.format),
		    image->info.extent.width, image->info.extent.height, e * watch.ranges.size() + ring,
		    frame));
	}
}

// nps5 rylight KYTY_CS_IMAGE_SWAP=<cs hash>:<slot a>:<slot b>[,...] (diagnostic, default off, read
// once, at most 4 entries): for a listed program's dispatches, image slot a is bound to the image
// slot b resolved to (same format and extent only). Tests whether a pass reads the wrong one of two
// bound volumes (a temporal pass whose history slot points at memory no pass writes while the
// previous output sits in another slot). One "[rylight] swap" line per entry, then every 1024th.
struct CsImageSwap {
	uint64_t hash = 0;
	uint32_t a = 0, b = 0;
	uint64_t count = 0;
};

static std::vector<CsImageSwap>& CsImageSwaps() {
	static std::vector<CsImageSwap> swaps = [] {
		std::vector<CsImageSwap> list;
		const char*              text = std::getenv("KYTY_CS_IMAGE_SWAP");
		std::string_view         rest(text != nullptr ? text : "");
		while (!rest.empty() && list.size() < 4) {
			const auto comma  = rest.find(',');
			const auto item   = MetaReadState::Trim(rest.substr(0, comma));
			const auto first  = item.find(':');
			const auto second = first == std::string_view::npos ? std::string_view::npos
			                                                    : item.find(':', first + 1u);
			uint64_t   hash   = 0;
			uint32_t   a = 0, b = 0;
			if (second != std::string_view::npos &&
			    MetaReadState::ParseHex(MetaReadState::Trim(item.substr(0, first)), 16, hash) &&
			    hash != 0 &&
			    MetaReadState::ParseIndex(
			        MetaReadState::Trim(item.substr(first + 1u, second - first - 1u)), a) &&
			    MetaReadState::ParseIndex(MetaReadState::Trim(item.substr(second + 1u)), b) &&
			    a != b) {
				list.push_back({hash, a, b});
			}
			if (comma == std::string_view::npos) {
				break;
			}
			rest.remove_prefix(comma + 1u);
		}
		return list;
	}();
	return swaps;
}

static void ApplyCsImageSwap(RenderContext& context, const ShaderComputeInputInfo& input,
                             PreparedBindings& bindings) {
	const auto  hash   = input.stage.program->shader_hash;
	const auto& images = input.stage.program->info.images;
	for (auto& swap: CsImageSwaps()) {
		if (swap.hash != hash || swap.a >= bindings.images.size() ||
		    swap.b >= bindings.images.size() || swap.a >= images.size() ||
		    swap.b >= images.size() || images[swap.a].written || images[swap.b].written) {
			continue;
		}
		auto&       to    = bindings.images[swap.a];
		const auto& from  = bindings.images[swap.b];
		auto&       cache = context.GetTextureCache();
		auto*       ia    = to.image_id ? cache.TryGetImage(to.image_id) : nullptr;
		auto*       ib    = from.image_id ? cache.TryGetImage(from.image_id) : nullptr;
		const bool  same  = ia != nullptr && ib != nullptr &&
		                    ia->backing.format == ib->backing.format &&
		                    ia->info.extent == ib->info.extent && to.layout == from.layout;
		if (same) {
			to.image_id   = from.image_id;
			to.image_view = from.image_view;
			to.mip_views  = from.mip_views;
		}
		if (swap.count++ % 1024u == 0) {
			Log::WriteToConsoleAndLog(fmt::format(
			    "[rylight] swap CS {:016x} t{} <- t{} ({}) 0x{:x} <- 0x{:x} frame {} #{}\n", hash,
			    swap.a, swap.b, same ? "bound" : "refused: other format, extent or layout",
			    ia != nullptr ? ia->info.data.address : 0,
			    ib != nullptr ? ib->info.data.address : 0, context.GetGpu().GetFrameNum(),
			    swap.count));
		}
	}
}

// nps5 rylight KYTY_CS_IMAGE_LOG=<cs hash>[,...] (diagnostic, default off, read once, at most 4
// hashes; KYTY_CS_IMAGE_LOG_AFTER=<guest frame>, KYTY_CS_IMAGE_LOG_LINES=<n> default 400): one line
// per dispatch of a listed CS with the guest frame, the T# base of every image slot (w = written)
// and the first 8 user-data dwords, to see how a pass's resource addresses rotate frame by frame.
static void LogCsImages(RenderContext& context, const ShaderComputeInputInfo& input) {
	static const std::vector<uint64_t> hashes = [] {
		std::vector<uint64_t> list;
		const char*           text = std::getenv("KYTY_CS_IMAGE_LOG");
		std::string_view      rest(text != nullptr ? text : "");
		while (!rest.empty() && list.size() < 4) {
			const auto comma = rest.find(',');
			uint64_t   hash  = 0;
			if (MetaReadState::ParseHex(MetaReadState::Trim(rest.substr(0, comma)), 16, hash) &&
			    hash != 0) {
				list.push_back(hash);
			}
			if (comma == std::string_view::npos) {
				break;
			}
			rest.remove_prefix(comma + 1u);
		}
		return list;
	}();
	if (hashes.empty()) {
		return;
	}
	const auto hash = input.stage.program->shader_hash;
	if (std::find(hashes.begin(), hashes.end(), hash) == hashes.end()) {
		return;
	}
	static const uint64_t after = [] {
		const char* value = std::getenv("KYTY_CS_IMAGE_LOG_AFTER");
		return value != nullptr ? std::strtoull(value, nullptr, 0) : 0ull;
	}();
	static const uint64_t limit = [] {
		const char* value = std::getenv("KYTY_CS_IMAGE_LOG_LINES");
		return value != nullptr ? std::strtoull(value, nullptr, 0) : 400ull;
	}();
	static std::atomic<uint64_t> lines {0};
	const auto                   frame = static_cast<uint64_t>(context.GetGpu().GetFrameNum());
	if (frame < after || lines.load(std::memory_order_relaxed) >= limit) {
		return;
	}
	lines.fetch_add(1, std::memory_order_relaxed);
	std::string text      = fmt::format("[rylight] cs-images {:016x} frame {}", hash, frame);
	const auto& program   = *input.stage.program;
	const auto& resources = *input.stage.resources;
	for (size_t i = 0; i < program.info.images.size() && i < resources.images.size(); i++) {
		const auto t = DecodeNativeDescriptor<ShaderTextureResource>(resources.images[i]);
		text +=
		    fmt::format(" t{}{}=0x{:x}", i, program.info.images[i].written ? "w" : "", t.Base40());
	}
	text += " ud";
	for (size_t i = 0; i < resources.user_data.size() && i < 8; i++) {
		text += fmt::format(" {:08x}", resources.user_data[i]);
	}
	Log::WriteToConsoleAndLog(text + "\n");
}

static Buffer* PrefillScratch(RenderContext& context, uint32_t word, uint64_t range) {
	struct Scratch {
		uint32_t word   = 0;
		Buffer*  buffer = nullptr;
	};
	static std::vector<Scratch> scratches; // GPU thread
	for (const auto& scratch: scratches) {
		if (scratch.word == word && scratch.buffer->Size() >= range) {
			return scratch.buffer;
		}
	}
	const auto bytes = MetaReadState::ScratchBytes(range);
	// Never freed: a smaller predecessor may still be read by recorded work (they stay few).
	auto*      buffer = new Buffer(context.GetGraphics(), context.GetCommandScheduler(),
	                               MemoryUsage::Upload, 0, AllFlags, bytes);
	const auto mapped = buffer->Mapped();
	if (buffer->Handle() == nullptr || mapped.size() < bytes) {
		static std::atomic<uint32_t> failed {0};
		if (failed.fetch_add(1, std::memory_order_relaxed) < 4) {
			Log::WriteToConsoleAndLog(fmt::format(
			    "[rylight] KYTY_CS_PREFILL: no mapped scratch buffer of 0x{:x} bytes\n", bytes));
		}
		return nullptr;
	}
	for (uint64_t offset = 0; offset + 4u <= bytes; offset += 4u) {
		std::memcpy(mapped.data() + offset, &word, 4u);
	}
	if (!buffer->IsCoherent()) {
		buffer->Flush(0, bytes);
	}
	auto found = std::find_if(scratches.begin(), scratches.end(),
	                          [word](const Scratch& scratch) { return scratch.word == word; });
	if (found != scratches.end()) {
		found->buffer = buffer;
	} else {
		scratches.push_back({word, buffer});
	}
	return buffer;
}

static void ApplyCsPrefill(RenderContext& context, const ShaderComputeInputInfo& input,
                           PreparedBindings& bindings) {
	const auto& list    = MetaReadState::PrefillRequest();
	const auto& program = *input.stage.program;
	if (!list.Lists(program.shader_hash)) {
		return;
	}
	static std::once_flag announced;
	std::call_once(announced, [&list] {
		Log::WriteToConsoleAndLog(fmt::format(
		    "[rylight] KYTY_CS_PREFILL (stage 1b, scratch bindings): {} bindings listed, {} items "
		    "rejected\n",
		    list.entries.size(), list.rejected));
	});
	struct Logged {
		uint64_t base = UINT64_MAX, size = UINT64_MAX;
		uint32_t lines = 0;
	};
	static std::mutex                           log_mutex;
	static std::unordered_map<uint64_t, Logged> logged;
	auto&                                       textures = context.GetTextureCache();
	const auto                                  count    = std::min(
	    {program.info.buffers.size(), bindings.buffers.size(), bindings.buffer_sources.size()});
	for (const auto& entry: list.entries) {
		if (entry.hash != program.shader_hash) {
			continue;
		}
		auto     skip  = MetaReadState::PrefillSkip::Unbound;
		uint64_t base  = 0;
		uint64_t range = 0;
		auto     kind  = TextureCache::MetaKind::None;
		if (entry.buffer < count) {
			const auto& resource = program.info.buffers[entry.buffer];
			const auto& source   = bindings.buffer_sources[entry.buffer];
			auto&       bound    = bindings.buffers[entry.buffer];
			base                 = source.address;
			range                = source.address != 0 && source.size != 0 ? bound.range : 0;
			skip                 = MetaReadState::PrefillDecision(
			    resource.read, resource.written || resource.atomic, range, entry.size);
			if (skip == MetaReadState::PrefillSkip::None) {
				auto* scratch = PrefillScratch(context, entry.word, range);
				if (scratch == nullptr ||
				    !MetaReadState::SubstituteBinding(bound, scratch->Handle(), scratch->Size())) {
					skip = MetaReadState::PrefillSkip::Unbound;
				}
			}
			uint64_t meta_size = 0;
			kind = base != 0 ? textures.MetaKindAt(base, &meta_size) : TextureCache::MetaKind::None;
		}
		if (skip == MetaReadState::PrefillSkip::None) {
			g_prefill_fills.fetch_add(1, std::memory_order_relaxed);
			g_prefill_bytes.fetch_add(range, std::memory_order_relaxed);
		} else {
			g_prefill_skips.fetch_add(1, std::memory_order_relaxed);
		}
		bool print = false;
		{
			std::scoped_lock lock(log_mutex);
			auto&            state = logged[(program.shader_hash * 1031u + entry.buffer) ^
			                                (entry.size * 0x9e3779b97f4a7c15ull)];
			if (state.lines < 8 && (state.base != base || state.size != range)) {
				state.base = base;
				state.size = range;
				state.lines++;
				print = true;
			}
		}
		if (print) {
			const char* meta = kind == TextureCache::MetaKind::HTile   ? "htile"
			                   : kind == TextureCache::MetaKind::CMask ? "cmask"
			                                                           : "none";
			Log::WriteToConsoleAndLog(fmt::format(
			    "[rylight] prefill CS {:016x} b{} 0x{:x}+0x{:x} word 0x{:08x} meta={}{}{} (scratch "
			    "binding, guest bytes untouched) frame {}\n",
			    program.shader_hash, entry.buffer, base, range, entry.word, meta,
			    skip == MetaReadState::PrefillSkip::None ? "" : " SKIP ",
			    skip == MetaReadState::PrefillSkip::None ? "" : MetaReadState::SkipName(skip),
			    context.GetGpu().GetFrameNum()));
		}
	}
}

// KYTY_PATTERN_FILLS=1 (default off; GT7 fork 83707d403): the SDK's buffer fill compute shader is
// recognized from its guest code (compared once a program) instead of only by GT7's hash
// (KYTY_STENCIL_PLANE_FILL_CLEAR). With 64 threads a group, invocation i stores pattern[i & 3]
// (user data s4..s7) to element i of the V# in s[0:3] while i < s8, with buffer_store_format_x;
// each invocation picks its word with v_movrels, which keeps it out of AnalyzeUniformFill. A fill
// of one word whose range is exactly an image's memory clears that image on the GPU
// (ClearImageFromBuffer; a stencil plane needs KYTY_STENCIL_PLANE_FILL_CLEAR too).
constexpr std::array<uint32_t, 23> SdkPatternFillCode {
    0xbfa00001u,              // s_inst_prefetch 0x1
    0xd7460004u, 0x04010c09u, // v_lshl_add_u32 v4, s9, 6, v0
    0x7e000204u,              // v_mov_b32 v0, s4
    0x7e020205u,              // v_mov_b32 v1, s5
    0x7e040206u,              // v_mov_b32 v2, s6
    0x7e060207u,              // v_mov_b32 v3, s7
    0x7da80808u,              // v_cmpx_gt_u32 s8, v4
    0xbf88000du,              // s_cbranch_execz (to s_endpgm)
    0x360a0883u,              // v_and_b32 v5, 3, v4
    0xbe84047eu,              // s_mov_b64 s[4:5], exec
    0xbe86047eu,              // s_mov_b64 s[6:7], exec
    0x7e100505u,              // v_readfirstlane_b32 s8, v5
    0x7da40a08u,              // v_cmpx_eq_u32 s8, v5
    0xbefc0308u,              // s_mov_b32 m0, s8
    0x7e0c8700u,              // v_movrels_b32 v6, v0
    0x8a867e06u,              // s_andn2_b64 s[6:7], s[6:7], exec
    0xbefe0406u,              // s_mov_b64 exec, s[6:7]
    0xbf85fff9u,              // s_cbranch_scc1 (to v_readfirstlane_b32)
    0xbefe0404u,              // s_mov_b64 exec, s[4:5]
    0xe0102000u, 0x80000604u, // buffer_store_format_x v6, v4, s[0:3], 0 idxen
    0xbf810000u,              // s_endpgm
};

static bool PatternFillsOn() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_PATTERN_FILLS");
		return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
	}();
	return enabled;
}

// Whether the guest code at `code_address` (the program `shader_hash` was made from) is the SDK's
// pattern fill: compared once a program.
static bool IsSdkPatternFillCode(uint64_t shader_hash, uint64_t code_address) {
	static std::mutex                         mutex;
	static std::unordered_map<uint64_t, bool> checked;
	std::scoped_lock                          lock(mutex);
	if (const auto found = checked.find(shader_hash); found != checked.end()) {
		return found->second;
	}
	std::array<uint32_t, SdkPatternFillCode.size()> code {};
	const bool match = code_address != 0 &&
	                   LibKernel::Memory::TryReadBacking(code_address, code.data(), sizeof(code)) &&
	                   code == SdkPatternFillCode;
	if (checked.size() < 65536) {
		checked.emplace(shader_hash, match);
	}
	if (match) {
		LOGF("Dispatch: cs %016" PRIx64 " at 0x%012" PRIx64
		     " is the SDK's pattern fill (KYTY_PATTERN_FILLS): a fill of one word clears the image "
		     "whose memory it fills\n",
		     shader_hash, code_address);
	}
	return match;
}

// The SDK's pattern fill of one word in this dispatch: its address, byte size and word (as the
// fork's ResolveSdkPatternFill: the first min(s8, invocations, records) dwords of a plain dword
// array bounded by index, a one-dimensional dispatch of 64-thread groups).
static bool ResolveSdkPatternFill(const ShaderComputeInputInfo& input, uint64_t code_address,
                                  uint32_t group_x, uint32_t group_y, uint32_t group_z,
                                  uint32_t mode, uint64_t& address, uint64_t& size,
                                  uint32_t& word) {
	const auto& program   = *input.stage.program;
	const auto& resources = *input.stage.resources;
	// Its one buffer is stored to and never read; s9 is the group's index (after 9 user SGPRs).
	if (!PatternFillsOn() || code_address == 0 || program.info.buffers.size() != 1 ||
	    resources.buffers.size() != 1 || !program.info.buffers[0].written ||
	    program.info.buffers[0].read || program.info.buffers[0].atomic ||
	    !program.info.images.empty() || program.user_data_base != 0 ||
	    resources.user_data.size() < 9 || input.workgroup_register != 9 || !input.group_id[0] ||
	    input.threads_num[0] != 64 || input.threads_num[1] != 1 || input.threads_num[2] != 1 ||
	    input.dispatch_thread_dimensions || mode != 0x41u || group_x == 0 || group_y != 1 ||
	    group_z != 1) {
		return false;
	}
	const auto& user = resources.user_data;
	if (user[5] != user[4] || user[6] != user[4] || user[7] != user[4]) {
		return false; // a pattern of more than one word
	}
	const auto descriptor = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[0]);
	// The V# bound for its store is the one in s[0:3].
	ShaderBufferResource user_vsharp {};
	std::copy_n(user.begin(), 4, user_vsharp.fields);
	const auto format = descriptor.Format();
	if (user_vsharp.Base48() != descriptor.Base48() ||
	    user_vsharp.Stride() != descriptor.Stride() ||
	    user_vsharp.NumRecords() != descriptor.NumRecords() ||
	    user_vsharp.RawFormat() != descriptor.RawFormat() || descriptor.Stride() != 4 ||
	    descriptor.SwizzleEnabled() || descriptor.IndexStride() != 0 || descriptor.AddTid() ||
	    descriptor.Base48() == 0 || descriptor.OutOfBounds() > 1 || descriptor.Type() != 0 ||
	    (format != Prospero::BufferFormat::k32UInt && format != Prospero::BufferFormat::k32SInt &&
	     format != Prospero::BufferFormat::k32Float)) {
		return false;
	}
	const uint64_t elements = std::min(
	    {uint64_t {user[8]}, uint64_t {group_x} * 64u, uint64_t {descriptor.NumRecords()}});
	if (elements == 0 || elements * 4u > UINT32_MAX ||
	    !GuestRange {descriptor.Base48(), elements * 4u}.Valid() ||
	    !IsSdkPatternFillCode(program.shader_hash, code_address)) {
		return false;
	}
	address = descriptor.Base48();
	size    = elements * 4u;
	word    = user[4];
	return true;
}

// rtimage KYTY_COMPUTE_IMAGE_COPY (computeImageCopy.h): the dispatch of a proven copy kernel
// (IR::AnalyzeUniformCopy: destination element i = source element i for every invocation) copies
// the bytes [source, source + size) to [destination, destination + size) exactly when
//  - both descriptors are 32UInt elements of 4 bytes without swizzle, index stride or thread-id
//    addressing: the formatted load returns the element's dword and the formatted store writes it;
//  - the dispatch runs one invocation per element of both buffers (complete workgroups, as
//    ResolveComputeBufferFill requires), so no load is out of range and no element is left out;
//  - the two ranges do not overlap.
static bool ResolveComputeBufferCopy(const ShaderComputeInputInfo& input, uint32_t group_x,
                                     uint32_t group_y, uint32_t group_z, uint32_t mode,
                                     const ShaderRecompiler::IR::UniformCopy& copy,
                                     uint64_t& source, uint64_t& destination, uint64_t& size) {
	const auto& resources = *input.stage.resources;
	if (!copy.valid || resources.buffers.size() != 2 || copy.source >= 2 || copy.destination >= 2 ||
	    copy.source == copy.destination || !resources.images.empty()) {
		return false;
	}
	const auto from = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[copy.source]);
	const auto to =
	    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[copy.destination]);
	for (const auto* descriptor: {&from, &to}) {
		if (descriptor->Format() != Prospero::BufferFormat::k32UInt || descriptor->Stride() != 4 ||
		    descriptor->SwizzleEnabled() || descriptor->IndexStride() != 0 ||
		    descriptor->AddTid() || descriptor->Base48() == 0) {
			return false;
		}
	}
	if (input.threads_num[0] == 0 || input.threads_num[0] != copy.group_stride ||
	    input.threads_num[1] != 1 || input.threads_num[2] != 1 || group_x == 0 || group_y != 1 ||
	    group_z != 1 || mode != (input.dispatch_thread_dimensions ? 0x61u : 0x41u)) {
		return false;
	}
	const uint64_t invocations = input.dispatch_thread_dimensions
	                                 ? group_x
	                                 : static_cast<uint64_t>(group_x) * input.threads_num[0];
	const auto     bytes       = from.GetSize();
	if (invocations != from.NumRecords() || invocations != to.NumRecords() || bytes == 0 ||
	    bytes != to.GetSize() || bytes != invocations * 4u || bytes > UINT32_MAX ||
	    (input.dispatch_thread_dimensions &&
	     (group_x % input.threads_num[0] != 0 || input.dispatch_threads_num[0] != group_x ||
	      input.dispatch_threads_num[1] != 1 || input.dispatch_threads_num[2] != 1))) {
		return false;
	}
	if (from.Base48() < to.Base48() + bytes && to.Base48() < from.Base48() + bytes) {
		return false;
	}
	source      = from.Base48();
	destination = to.Base48();
	size        = bytes;
	return true;
}

// nps5 rylight3 KYTY_CS_INPUT_ZERO=<cs hash>:<image slot>[,...] (default off, read once, at most 8
// entries): before each direct dispatch of a listed program, the image bound at the listed
// read-only slot is cleared to zero through the texture cache, exactly as if a producer pass had
// written zeros. For a pass whose input no pass writes because the title dropped the producer (a
// temporal filter still scheduled after its injection pass was switched off by a title option):
// on the console that input is whatever the transient memory held; here it is a defined value.
// One "[rylight] input-zero" line per entry at first use, then every 4096th.
// nps5 rayreview: one line per set list switch, naming refused items and items past the cap
// (metaReadState.h ReportList).
template <typename Parse>
static void ReportCsList(const char* name, size_t cap, Parse&& parse) {
	const char* text = std::getenv(name);
	if (text == nullptr || text[0] == '\0') {
		return;
	}
	const auto report = MetaReadState::ReportList(text, cap, parse);
	std::printf("%s\n", MetaReadState::FormatListReport(name, report, cap).c_str());
	std::fflush(stdout);
}

static std::vector<MetaReadState::InputZeroEntry>& CsInputZeros() {
	static std::vector<MetaReadState::InputZeroEntry> entries = [] {
		ReportCsList("KYTY_CS_INPUT_ZERO", 8, MetaReadState::ParseInputZero);
		return MetaReadState::ParseInputZero(std::getenv("KYTY_CS_INPUT_ZERO"));
	}();
	return entries;
}

// nps5 ryfog KYTY_CS_INPUT_FILL_UNLESS_WRITTEN=1|<cs hash>[,...] (default off; metaReadState.h
// UnlessWrittenSetup / CsWriteMarks): a KYTY_CS_INPUT_ZERO / KYTY_CS_INPUT_FILL entry leaves its
// image alone when another compute program wrote that image (guest base) earlier in the same guest
// frame (the real producer ran). KYTY_CS_INPUT_FILL_UNLESS_WRITTEN_BY=<cs hash>[,...]: only these
// writers count. Live KYTY_CS_INPUT_FILL_UNLESS_WRITTEN_PAUSE=1: guard off (zeros / fills as
// before), writes still noted, so one run shows both pictures. Log: "[ryfog] input-zero|input-fill
// CS .. yields to CS .." / ".. acts again" at each change (first 64 per entry), every 4096th yield.
static const MetaReadState::UnlessWrittenSetup& CsFillUnlessWritten() {
	static const auto setup =
	    MetaReadState::ParseUnlessWritten(std::getenv("KYTY_CS_INPUT_FILL_UNLESS_WRITTEN"),
	                                      std::getenv("KYTY_CS_INPUT_FILL_UNLESS_WRITTEN_BY"));
	return setup;
}
static Live::Switch                 g_fill_unless_pause("KYTY_CS_INPUT_FILL_UNLESS_WRITTEN_PAUSE",
                                                        Live::ParseDefaultOff);
static MetaReadState::CsWriteMarks& CsFrameWrites() {
	static MetaReadState::CsWriteMarks marks; // GPU thread only
	return marks;
}

// Every image the dispatch writes, as a write of this frame (only with the guard on).
static void CsNoteImageWrites(const ShaderComputeInputInfo& input, uint64_t frame) {
	const auto& setup = CsFillUnlessWritten();
	if (!setup.Enabled() || input.stage.program == nullptr || input.stage.resources == nullptr) {
		return;
	}
	const auto& program   = *input.stage.program;
	const auto& resources = *input.stage.resources;
	for (uint32_t i = 0; i < program.info.images.size() && i < resources.images.size(); i++) {
		if (!program.info.images[i].written) continue;
		const auto r = DecodeNativeDescriptor<ShaderTextureResource>(resources.images[i]);
		MetaReadState::NoteCsWrite(setup, CsFrameWrites(), frame, program.shader_hash, r.Base40());
	}
}

// nps5 ryfog KYTY_CS_INPUT_FILL_UNLESS_WRITTEN_HOLD=<frames> (default 0; metaReadState.h
// FillHoldYield): after a counting write the entry keeps yielding that many frames (no single
// fill frames between producer frames). The live _PAUSE overrides it (pause = fills as before).
static uint32_t CsFillHoldFrames() {
	static const uint32_t hold =
	    MetaReadState::ParseHoldFrames(std::getenv("KYTY_CS_INPUT_FILL_UNLESS_WRITTEN_HOLD"));
	return hold;
}

// True when the zero / fill entry leaves this dispatch's image alone; logs the changes.
template <typename Entry>
static bool CsFillYield(Entry& entry, const char* what, uint64_t address, uint64_t frame) {
	const auto& setup = CsFillUnlessWritten();
	if (!setup.Enabled()) {
		return false;
	}
	const bool     paused = g_fill_unless_pause.On();
	const uint64_t writer =
	    MetaReadState::FillYieldsTo(setup, CsFrameWrites(), paused, entry.hash, address, frame);
	const bool yield = !paused && MetaReadState::FillHoldYield(writer, frame, CsFillHoldFrames(),
	                                                           entry.last_yield);
	if (yield && writer == 0) {
		entry.holds++;
	}
	if (writer != 0) {
		for (auto& w: entry.writers) {
			if (w == writer) break;
			if (w == 0) {
				w = writer;
				Log::WriteToConsoleAndLog(fmt::format(
				    "[ryfog] {} CS {:016x} t{} new writer CS {:016x} at 0x{:x} frame {}\n", what,
				    entry.hash, entry.slot, writer, address, frame));
				break;
			}
		}
	}
	if (yield != entry.yielding && entry.flips++ < 64u) {
		Log::WriteToConsoleAndLog(
		    yield ? fmt::format("[ryfog] {} CS {:016x} t{} 0x{:x} yields to CS {:016x}{} frame {} "
		                        "(yields so far {}, by hold {})\n",
		                        what, entry.hash, entry.slot, address, writer,
		                        writer == 0 ? " (hold)" : "", frame, entry.yields, entry.holds)
		          : fmt::format("[ryfog] {} CS {:016x} t{} 0x{:x} acts again frame {}{} (yields so "
		                        "far {}, by hold {})\n",
		                        what, entry.hash, entry.slot, address, frame,
		                        paused ? " (paused)" : "", entry.yields, entry.holds));
	}
	entry.yielding = yield;
	if (yield && entry.yields++ % 4096u == 4095u) {
		Log::WriteToConsoleAndLog(
		    fmt::format("[ryfog] {} CS {:016x} t{} yields {} (by hold {}) frame {}\n", what,
		                entry.hash, entry.slot, entry.yields, entry.holds, frame));
	}
	return yield;
}

void RenderExecutor::RunCsInputZero(const ShaderComputeInputInfo& input, CommandBuffer& command) {
	const auto& program   = *input.stage.program;
	const auto& resources = *input.stage.resources;
	auto&       cache     = command.GetContext().GetTextureCache();
	for (auto& entry: CsInputZeros()) {
		if (!MetaReadState::InputZeroApplies(entry, program.shader_hash, program.info.images.size(),
		                                     resources.images.size(),
		                                     entry.slot < program.info.images.size() &&
		                                         program.info.images[entry.slot].written)) {
			continue;
		}
		const auto descriptor =
		    DecodeNativeDescriptor<ShaderTextureResource>(resources.images[entry.slot]);
		if (descriptor.IsNull()) {
			continue;
		}
		// nps5 ryfog KYTY_CS_INPUT_FILL_UNLESS_WRITTEN: the real producer wrote it this frame
		if (CsFillYield(entry, "input-zero", descriptor.Base40(),
		                m_context.GetGpu().GetFrameNum())) {
			continue;
		}
		const auto binding =
		    ResolveTexture(program.info.images[entry.slot], resources.images[entry.slot]);
		bool     cleared = false;
		uint64_t address = 0;
		{
			std::scoped_lock lock {cache.m_lock};
			const auto&      image = cache.GetImage(binding.image_id);
			address                = image.info.data.address;
			if (!image.info.IsDepth()) {
				const vk::ImageSubresourceRange range {
				    vk::ImageAspectFlagBits::eColor, 0, image.info.resources.levels, 0,
				    image.info.IsVolume() ? std::max(image.info.extent.depth, 1u)
				                          : image.backing.layers};
				vk::ClearValue clear {};
				clear.color = vk::ClearColorValue {std::array<float, 4> {0.0f, 0.0f, 0.0f, 0.0f}};
				cleared = cache.ClearImage(command, binding.image_id, image.backing.format, range,
				                           clear, "cs-input-zero");
			}
		}
		if (entry.count++ % 4096u == 0) {
			Log::WriteToConsoleAndLog(
			    fmt::format("[rylight] input-zero CS {:016x} t{} 0x{:x} {} frame {} #{}\n",
			                entry.hash, entry.slot, address, cleared ? "cleared" : "refused",
			                m_context.GetGpu().GetFrameNum(), entry.count));
		}
	}
}

// nps5 rylight8 KYTY_CS_INPUT_FILL=<cs hash>:<image
// slot>:<w0>[:<w1>[:<w2>[:<w3>]]][/<first>[-<last>]][@<gate>][,...] (diagnostic, default off, read
// once, at most 16 entries; metaReadState.h): before each direct and indirect dispatch of a listed
// program, the image bound at the listed read-only slot is cleared to the raw clear words through
// the texture cache, as if a producer pass had written that value. KYTY_CS_INPUT_FILL_GATE=<dir>:
// an entry with @<gate> acts only while <dir>/<gate> exists (checked once per guest frame), so one
// run can show the picture with and without it. For an input whose producer the title dropped
// (PPSA34056 under -noraytracing: the per-pixel GI image of the tile-lighting kernels is never
// traced). One "[rylight8] input-fill" line per entry at first use, then every 4096th.
static std::vector<MetaReadState::InputFillEntry>& CsInputFills() {
	static std::vector<MetaReadState::InputFillEntry> entries = [] {
		ReportCsList("KYTY_CS_INPUT_FILL", 16, MetaReadState::ParseInputFill);
		return MetaReadState::ParseInputFill(std::getenv("KYTY_CS_INPUT_FILL"));
	}();
	return entries;
}

static bool CsInputFillGateOpen(const std::string& gate, uint64_t frame) {
	if (gate.empty()) {
		return true;
	}
	static const std::string dir = [] {
		const char* value = std::getenv("KYTY_CS_INPUT_FILL_GATE");
		return std::string(value != nullptr ? value : "");
	}();
	if (dir.empty()) {
		return false;
	}
	struct State {
		uint64_t frame = UINT64_MAX;
		bool     open  = false;
	};
	static std::unordered_map<std::string, State> states; // GPU thread only
	auto&                                         state = states[gate];
	if (state.frame != frame) {
		std::error_code error;
		const bool      open = std::filesystem::exists(std::filesystem::path(dir) / gate, error);
		if (open != state.open) {
			Log::WriteToConsoleAndLog(fmt::format("[rylight8] input-fill gate {} {} frame {}\n",
			                                      gate, open ? "open" : "closed", frame));
		}
		state.open  = open;
		state.frame = frame;
	}
	return state.open;
}

// nps5 rycs KYTY_CS_SKIP_FILL=<cs hash>:<written image
// slot>:<w0>[:<w1>[:<w2>[:<w3>]]][@<gate>][,...] (default off, read once, at most 16 entries;
// metaReadState.h SkipFillApplies / PlanSkipFill): a listed program is not dispatched; each listed
// written image is cleared to the raw words through the texture cache instead
// (KYTY_CS_INPUT_FILL_GATE gates @<gate> entries as for input fills).
// KYTY_CS_INPUT_FILL_AFTER_SKIP=1: a KYTY_CS_INPUT_FILL entry leaves out its clear when a skip fill
// already cleared the same image with the same words in this guest frame (SkipFillMarks). One
// "[rycs] skip-fill" line per entry at first use, then every 4096th.
static std::vector<MetaReadState::InputFillEntry>& CsSkipFills() {
	static std::vector<MetaReadState::InputFillEntry> entries = [] {
		ReportCsList("KYTY_CS_SKIP_FILL", 16, MetaReadState::ParseInputFill);
		return MetaReadState::ParseInputFill(std::getenv("KYTY_CS_SKIP_FILL"));
	}();
	return entries;
}

static bool CsInputFillAfterSkip() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_CS_INPUT_FILL_AFTER_SKIP");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}

static MetaReadState::SkipFillMarks& CsSkipFillMarks() {
	static MetaReadState::SkipFillMarks marks; // GPU thread only
	return marks;
}

static uint64_t CsFillImageKey(const ImageId& id) {
	return (static_cast<uint64_t>(id.generation) << 32u) | id.index;
}

void RenderExecutor::RunCsInputFill(const ShaderComputeInputInfo& input, CommandBuffer& command) {
	if (input.stage.program == nullptr || input.stage.resources == nullptr) {
		return;
	}
	const auto& program   = *input.stage.program;
	const auto& resources = *input.stage.resources;
	auto&       cache     = command.GetContext().GetTextureCache();
	const auto  frame     = m_context.GetGpu().GetFrameNum();
	for (auto& entry: CsInputFills()) {
		if (entry.hash != program.shader_hash) {
			continue;
		}
		const bool written =
		    entry.slot < program.info.images.size() && program.info.images[entry.slot].written;
		if (!MetaReadState::InputFillApplies(entry, program.shader_hash, program.info.images.size(),
		                                     resources.images.size(), written,
		                                     CsInputFillGateOpen(entry.gate, frame))) {
			continue;
		}
		const auto descriptor =
		    DecodeNativeDescriptor<ShaderTextureResource>(resources.images[entry.slot]);
		if (descriptor.IsNull()) {
			continue;
		}
		// nps5 ryfog KYTY_CS_INPUT_FILL_UNLESS_WRITTEN: the real producer wrote it this frame
		if (CsFillYield(entry, "input-fill", descriptor.Base40(), frame)) {
			continue;
		}
		const auto binding =
		    ResolveTexture(program.info.images[entry.slot], resources.images[entry.slot]);
		// nps5 rycs KYTY_CS_INPUT_FILL_AFTER_SKIP: a skip fill already cleared this image to these
		// words in this frame (CsSkipFillMarks): nothing to do.
		if (CsInputFillAfterSkip() &&
		    CsSkipFillMarks().Covers(frame, CsFillImageKey(binding.image_id), entry.words)) {
			if (entry.count++ % 4096u == 0) {
				Log::WriteToConsoleAndLog(fmt::format(
				    "[rycs] input-fill CS {:016x} t{} covered by skip-fill frame {} #{}\n",
				    entry.hash, entry.slot, frame, entry.count));
			}
			continue;
		}
		bool                         cleared = false;
		uint64_t                     address = 0;
		std::string                  format;
		MetaReadState::InputFillSpan span;
		{
			std::scoped_lock lock {cache.m_lock};
			const auto&      image = cache.GetImage(binding.image_id);
			address                = image.info.data.address;
			format                 = vk::to_string(image.backing.format);
			// ryfog3: optional layer / slice range (whole image by default)
			span = MetaReadState::InputFillLayers(entry, image.info.IsVolume()
			                                                 ? std::max(image.info.extent.depth, 1u)
			                                                 : image.backing.layers);
			if (!image.info.IsDepth() && span.count != 0) {
				const vk::ImageSubresourceRange range {vk::ImageAspectFlagBits::eColor, 0,
				                                       image.info.resources.levels, span.base,
				                                       span.count};
				vk::ClearValue                  clear {};
				for (uint32_t k = 0; k < 4; k++) {
					clear.color.uint32[k] = entry.words[k]; // raw words: float bits or integers
				}
				cleared = cache.ClearImage(command, binding.image_id, image.backing.format, range,
				                           clear, "cs-input-fill");
			}
		}
		if (entry.count++ % 4096u == 0) {
			Log::WriteToConsoleAndLog(fmt::format(
			    "[rylight8] input-fill CS {:016x} t{} 0x{:x} {} words {:08x} {:08x} {:08x} {:08x} "
			    "{}{}{} frame {} #{}\n",
			    entry.hash, entry.slot, address, format, entry.words[0], entry.words[1],
			    entry.words[2], entry.words[3], cleared ? "filled" : "refused",
			    entry.first_layer != 0 || entry.last_layer != UINT32_MAX
			        ? fmt::format(" layers {}+{}", span.base, span.count)
			        : std::string(),
			    entry.gate.empty() ? "" : " gate " + entry.gate, frame, entry.count));
		}
	}
}

bool RenderExecutor::RunCsSkipFill(const ShaderComputeInputInfo& input, CommandBuffer& command) {
	if (input.stage.program == nullptr || input.stage.resources == nullptr) {
		return false;
	}
	const auto& program   = *input.stage.program;
	const auto& resources = *input.stage.resources;
	auto&       list      = CsSkipFills();
	const auto  frame     = m_context.GetGpu().GetFrameNum();
	const auto  plan      = MetaReadState::PlanSkipFill(
	    list, program.shader_hash, program.info.images.size(), resources.images.size(),
	    [&](uint32_t slot) { return program.info.images[slot].written; },
	    [&](const std::string& gate) { return CsInputFillGateOpen(gate, frame); });
	if (plan.empty()) {
		return false;
	}
	auto& cache = command.GetContext().GetTextureCache();
	bool  all   = true;
	for (const size_t index: plan) {
		auto&      entry = list[index];
		const auto descriptor =
		    DecodeNativeDescriptor<ShaderTextureResource>(resources.images[entry.slot]);
		bool        cleared = false;
		uint64_t    address = 0;
		std::string format;
		if (!descriptor.IsNull()) {
			const auto binding =
			    ResolveTexture(program.info.images[entry.slot], resources.images[entry.slot]);
			std::scoped_lock lock {cache.m_lock};
			const auto&      image = cache.GetImage(binding.image_id);
			address                = image.info.data.address;
			format                 = vk::to_string(image.backing.format);
			if (!image.info.IsDepth()) {
				const vk::ImageSubresourceRange range {
				    vk::ImageAspectFlagBits::eColor, 0, image.info.resources.levels, 0,
				    image.info.IsVolume() ? std::max(image.info.extent.depth, 1u)
				                          : image.backing.layers};
				vk::ClearValue clear {};
				for (uint32_t k = 0; k < 4; k++) {
					clear.color.uint32[k] = entry.words[k]; // raw words: float bits or integers
				}
				cleared = cache.ClearImage(command, binding.image_id, image.backing.format, range,
				                           clear, "cs-skip-fill");
				if (cleared) {
					CsSkipFillMarks().Note(frame, CsFillImageKey(binding.image_id), entry.words);
				}
			}
		}
		all = all && cleared;
		if (entry.count++ % 4096u == 0) {
			Log::WriteToConsoleAndLog(fmt::format(
			    "[rycs] skip-fill CS {:016x} t{} 0x{:x} {} words {:08x} {:08x} {:08x} {:08x} {}{} "
			    "frame {} #{}\n",
			    entry.hash, entry.slot, address, format, entry.words[0], entry.words[1],
			    entry.words[2], entry.words[3], cleared ? "filled" : "refused (dispatch runs)",
			    entry.gate.empty() ? "" : " gate " + entry.gate, frame, entry.count));
		}
	}
	// A refused clear leaves the program to run, so its outputs are written the normal way.
	return all;
}

bool RenderExecutor::TryConsumeComputeImageClear(const ShaderComputeInputInfo& input,
                                                 CommandBuffer& command, uint32_t group_x,
                                                 uint32_t group_y, uint32_t group_z, uint32_t mode,
                                                 uint64_t code_address) {
	const auto& program   = *input.stage.program;
	const auto& resources = *input.stage.resources;
	const auto& fill      = resources.uniform_fill;
	auto&       cache     = command.GetContext().GetTextureCache();
	if (fill.kind == ShaderRecompiler::IR::UniformFillKind::Image) {
		if (mode != 0x41u || input.dispatch_thread_dimensions || fill.value > 255 ||
		    input.threads_num[2] != 1)
			return false;
		const auto  descriptor = DecodeNativeDescriptor<ShaderTextureResource>(resources.images[0]);
		const auto& resource   = program.info.images[0];
		if (descriptor.IsNull() || descriptor.Format() != Prospero::BufferFormat::k8UInt ||
		    descriptor.Type() != Prospero::ImageType::kColor2DArray || descriptor.MetaCompress() ||
		    descriptor.WriteCompress() || descriptor.BaseLevel() > descriptor.LastLevel() ||
		    descriptor.BaseLevel() > descriptor.MaxMip() ||
		    descriptor.BaseArray5() > descriptor.Depth() || descriptor.DstSelX() != 4)
			return false;
		const std::array extents {
		    std::max(1u, (descriptor.Width5() + 1u) >> descriptor.BaseLevel()),
		    std::max(1u, (descriptor.Height5() + 1u) >> descriptor.BaseLevel()),
		    descriptor.Depth() - descriptor.BaseArray5() + 1u};
		const std::array groups {group_x, group_y, group_z};
		for (uint32_t axis = 0; axis < 3; ++axis) {
			const uint64_t threads = input.threads_num[axis];
			// Guest image writes outside the descriptor dimensions are discarded. Only the
			// final workgroup may extend beyond the selected image view.
			if (threads == 0 || threads != fill.group_stride[axis] ||
			    groups[axis] != (extents[axis] + threads - 1) / threads ||
			    groups[axis] * threads > UINT32_MAX) return false;
		}
		const auto  binding     = ResolveTexture(resource, resources.images[0]);
		const auto& destination = binding.desc.info.data;
		if (!FillSourcesDisjoint(resources.buffers, destination)) return false;
		std::scoped_lock lock {cache.m_lock};
		const auto&      image = cache.GetImage(binding.image_id);
		const auto&      view  = binding.desc.view_info;
		if (image.backing.format != vk::Format::eD32SfloatS8Uint || image.info.samples != 1 ||
		    image.info.stencil != destination || view.base_level >= image.backing.mip_levels ||
		    view.base_layer >= image.backing.layers || view.layer_count != extents[2] ||
		    view.layer_count > image.backing.layers - view.base_layer ||
		    std::max(1u, image.info.extent.width >> view.base_level) != extents[0] ||
		    std::max(1u, image.info.extent.height >> view.base_level) != extents[1]) return false;
		const vk::ImageSubresourceRange range {vk::ImageAspectFlagBits::eStencil, view.base_level,
		                                       1, view.base_layer, view.layer_count};
		vk::ClearValue clear {};
		clear.depthStencil = vk::ClearDepthStencilValue {0.0f, fill.value};
		// A rejected clear (reported) leaves the guest shader to run.
		return cache.ClearImage(command, binding.image_id, image.backing.format, range, clear,
		                        "compute-stencil-fill");
	}
	// KYTY_STENCIL_PLANE_FILL_CLEAR: GT7's pattern fill (CS 0xfdc68063b0791828: thread i < s8
	// stores s[4 + (i & 3)] with BUFFER_STORE_FORMAT_X) is a uniform fill when the four pattern
	// words agree. Its waterfall loop keeps it out of AnalyzeUniformFill; it clears GT7's
	// course-map depth and stencil.
	if (StencilPlaneFillClearEnabled() && program.shader_hash == 0xfdc68063b0791828ull &&
	    resources.buffers.size() == 1 && resources.user_data.size() >= 9 &&
	    resources.user_data[4] == resources.user_data[5] &&
	    resources.user_data[4] == resources.user_data[6] &&
	    resources.user_data[4] == resources.user_data[7] && resources.user_data[8] != 0) {
		const auto pattern_buffer =
		    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[0]);
		const auto bytes = uint64_t {resources.user_data[8]} * 4u;
		if (pattern_buffer.Stride() == 4 && group_x * 64ull >= resources.user_data[8] &&
		    cache.ClearImageFromBuffer(command, pattern_buffer.Base48(), bytes,
		                               resources.user_data[4])) {
			if (MetaTraceAddress() == pattern_buffer.Base48() && MetaTraceLine()) {
				LOGF("MetaTrace: pattern fill 0x%" PRIx64 " size 0x%" PRIx64
				     " value 0x%08x: image clear\n",
				     pattern_buffer.Base48(), bytes, resources.user_data[4]);
			}
			return true;
		}
	}
	// KYTY_PATTERN_FILLS: the same SDK fill shader recognized from its code, in any title.
	if (fill.kind == ShaderRecompiler::IR::UniformFillKind::None) {
		uint64_t pattern_address = 0;
		uint64_t pattern_size    = 0;
		uint32_t pattern_word    = 0;
		if (ResolveSdkPatternFill(input, code_address, group_x, group_y, group_z, mode,
		                          pattern_address, pattern_size, pattern_word) &&
		    cache.ClearImageFromBuffer(command, pattern_address, pattern_size, pattern_word)) {
			static std::atomic<uint32_t> logged {0};
			if (logged.fetch_add(1, std::memory_order_relaxed) < 32) {
				LOGF("Dispatch: the SDK's pattern fill 0x%012" PRIx64 "+0x%" PRIx64
				     " with 0x%08x clears an image (KYTY_PATTERN_FILLS)\n",
				     pattern_address, pattern_size, pattern_word);
			}
			return true;
		}
	}
	ShaderBufferResource descriptor;
	uint32_t             packed_clear = 0;
	uint64_t             size         = 0;
	const bool resolved_fill = ResolveComputeBufferFill(input, group_x, group_y, group_z, mode,
	                                                    descriptor, packed_clear, size);
	// KYTY_META_TRACE: what became of a dispatch writing the traced address (fill or not, image
	// clear).
	const auto trace_fill = [&](const char* what) {
		const auto traced = MetaTraceAddress();
		if (traced == 0 || resources.buffers.empty()) return;
		const auto first = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[0]);
		if (first.Base48() != traced || !MetaTraceLine()) return;
		LOGF("MetaTrace: CS 0x%016" PRIx64 " fill kind %u resolved %d size 0x%" PRIx64
		     " value 0x%08x mode 0x%x groups %u %u %u: %s\n",
		     program.shader_hash, static_cast<unsigned>(fill.kind), resolved_fill ? 1 : 0, size,
		     packed_clear, mode, group_x, group_y, group_z, what);
	};
	if (!resolved_fill) {
		trace_fill("not a uniform buffer fill");
		return false;
	}
	if (!cache.ClearImageFromBuffer(command, descriptor.Base48(), size, packed_clear)) {
		trace_fill("no image clear");
		return false;
	}
	trace_fill("image clear");
	if (FrameTraceTake()) {
		LOGF("FrameTrace FILL: hash=0x%016" PRIx64 " addr=0x%" PRIx64 " size=0x%" PRIx64
		     " value=0x%08x\n",
		     program.shader_hash, descriptor.Base48(), size, packed_clear);
	}
	static std::atomic<uint32_t> logged_clears {0};
	if (logged_clears.fetch_add(1, std::memory_order_relaxed) < 32) {
		LOGF("GraphicsRenderDispatchDirect: compute image clear shader=0x%016" PRIx64
		     " addr=0x%016" PRIx64 " size=0x%016" PRIx64 " value=0x%08" PRIx32 "\n",
		     input.stage.program->shader_hash, descriptor.Base48(), size, packed_clear);
	}
	return true;
}

// KYTY_BACK_ADDRESS_BASES=1 (default off; upstream c174ade18 for another title): global loads
// read pages without a buffer as zero, so the 32 KiB after each base a compute shader loads from
// scalar data (ShaderInfo::address_bases, flattened SRT slots) get a buffer before the dispatch.
static bool BackAddressBasesEnabled() {
	static const bool enabled = [] {
		const auto* value = std::getenv("KYTY_BACK_ADDRESS_BASES");
		return value != nullptr && std::strcmp(value, "1") == 0;
	}();
	return enabled;
}

// nps5 rynan: the addresses come from cache/addressBases.h (tested); a bounded census names the
// programs whose bases get backed ("BackAddressBases:" lines, first 64 programs).
static void BackAddressBases(RenderContext& context, const ShaderStageRuntime& stage) {
	if (!BackAddressBasesEnabled() || !stage || stage.program->info.address_bases.empty()) {
		return;
	}
	const auto& flat      = stage.resources->flattened_srt;
	const auto  addresses = AddressBases::Addresses(
	    std::span<const uint32_t>(flat.data(), flat.size()),
	    std::span<const std::array<uint32_t, 2>>(stage.program->info.address_bases.data(),
	                                             stage.program->info.address_bases.size()),
	    BufferCache::CACHING_PAGESIZE);
	uint32_t backed = 0;
	for (const auto address: addresses) {
		if (context.IsMapped(address, 1)) {
			(void)context.GetBufferCache().FindBuffer(address, 1);
			backed++;
		}
	}
	static std::unordered_map<uint64_t, uint32_t> seen; // GPU thread only
	if (seen.size() < 64 && seen.emplace(stage.program->shader_hash, backed).second) {
		std::printf("BackAddressBases: CS 0x%016" PRIx64 " %zu base(s), first 0x%" PRIx64
		            ", %u mapped page address(es) backed\n",
		            stage.program->shader_hash, stage.program->info.address_bases.size(),
		            addresses.empty() ? uint64_t {0} : addresses.front(), backed);
		std::fflush(stdout);
	}
}

// nps5 nanite: KYTY_CS_PROBE / KYTY_DRAW_PROBE / KYTY_PROBE_IDS (nanProbe.h). One-shot host copies
// of bound images around a dispatch, written once their submission completed.
static bool IndirectLogEnabled();
namespace NanProbeImpl {
struct Entry {
	char             name[160] {};
	vk::Buffer       buffer = nullptr;
	vk::DeviceMemory memory = nullptr;
	void*            mapped = nullptr;
	uint32_t         width = 0, height = 0, texel = 0, layers = 1;
	uint32_t         copy_w = 0, copy_h = 0; // sarosclay: texel extent of the copy (block formats:
	                                         // width/height are block counts)
	uint64_t tick = 0;
};
static std::vector<Entry>& Pending() {
	static std::vector<Entry> pending;
	return pending;
}
static uint32_t TexelBytes(vk::Format format) {
	switch (format) {
		case vk::Format::eR8Unorm:
		case vk::Format::eR8Uint: return 1;
		case vk::Format::eR16Uint:
		case vk::Format::eR16Sfloat:
		case vk::Format::eR16Unorm:
		case vk::Format::eR8G8Unorm: return 2;
		case vk::Format::eR32Uint:
		case vk::Format::eR32Sint:
		case vk::Format::eR32Sfloat:
		case vk::Format::eR8G8B8A8Unorm:
		case vk::Format::eR8G8B8A8Uint:
		case vk::Format::eB8G8R8A8Unorm:
		case vk::Format::eB8G8R8A8Srgb: // sarosclay: probe-only allowance (the albedo target is
		                                // sRGB)
		case vk::Format::eR8G8B8A8Srgb:
		case vk::Format::eA2B10G10R10UnormPack32:
		case vk::Format::eB10G11R11UfloatPack32:
		case vk::Format::eR16G16Sfloat:
		case vk::Format::eR16G16Unorm:
		case vk::Format::eR16G16Uint: return 4;
		case vk::Format::eR32G32Uint:
		case vk::Format::eR32G32Sfloat:
		case vk::Format::eR64Uint:
		case vk::Format::eR16G16B16A16Sfloat:
		case vk::Format::eR16G16B16A16Unorm:
		case vk::Format::eR16G16B16A16Uint: return 8;
		case vk::Format::eR32G32B32A32Uint:
		case vk::Format::eR32G32B32A32Sfloat: return 16;
		default: return 0;
	}
}
// sarosclay: BC formats are dumped as raw blocks (width/height in blocks, texel = block bytes);
// probe only.
static uint32_t BlockBytes(vk::Format format) {
	switch (format) {
		case vk::Format::eBc1RgbUnormBlock:
		case vk::Format::eBc1RgbSrgbBlock:
		case vk::Format::eBc1RgbaUnormBlock:
		case vk::Format::eBc1RgbaSrgbBlock:
		case vk::Format::eBc4UnormBlock:
		case vk::Format::eBc4SnormBlock: return 8;
		case vk::Format::eBc2UnormBlock:
		case vk::Format::eBc2SrgbBlock:
		case vk::Format::eBc3UnormBlock:
		case vk::Format::eBc3SrgbBlock:
		case vk::Format::eBc5UnormBlock:
		case vk::Format::eBc5SnormBlock:
		case vk::Format::eBc6HUfloatBlock:
		case vk::Format::eBc6HSfloatBlock:
		case vk::Format::eBc7UnormBlock:
		case vk::Format::eBc7SrgbBlock: return 16;
		default: return 0;
	}
}
static void LogIdentity(const char* what, uint64_t hash, uint32_t slot, TextureCache& cache,
                        ImageId id, const TextureCache::ImageDesc* desc) {
	auto* image = cache.TryGetImage(id);
	if (image == nullptr) {
		std::fprintf(stderr, "[nanprobe] id %s 0x%016" PRIx64 " img%u slot %u:%u FREED\n", what,
		             hash, slot, id.index, id.generation);
		return;
	}
	std::fprintf(
	    stderr,
	    "[nanprobe] id %s 0x%016" PRIx64 " img%u%s slot %u:%u vk %p guest 0x%010" PRIx64
	    "+0x%" PRIx64 " %ux%u %s gpu-mod %d buf-mod %d cpu-dirty %d owner %d writes %llu reg %d\n",
	    what, hash, slot,
	    desc != nullptr ? (desc->type == TextureCache::BindingType::Storage ? " st" : " tx") : "",
	    id.index, id.generation, static_cast<void*>(static_cast<VkImage>(image->backing.image)),
	    image->info.data.address, image->info.data.size, image->backing.extent.width,
	    image->backing.extent.height, vk::to_string(image->backing.format).c_str(),
	    image->IsGpuModified() ? 1 : 0, image->IsBufferModified() ? 1 : 0,
	    image->IsCpuDirty() ? 1 : 0, image->alias_owner ? 1 : 0,
	    static_cast<unsigned long long>(image->DefiniteWrites()), image->registered ? 1 : 0);
}
// Records a level-0/layer-0 copy of `id` into the current command buffer.
static void Capture(RenderContext& context, CommandBuffer& buffer, ImageId id, const char* label,
                    uint64_t hash, uint32_t slot) {
	auto& cache = context.GetTextureCache();
	LogIdentity(label, hash, slot, cache, id, nullptr);
	auto* image = cache.TryGetImage(id);
	if (image == nullptr || image->backing.image == nullptr || image->info.IsDepth() ||
	    image->backing.samples != 1) {
		return;
	}
	uint32_t       texel = TexelBytes(image->backing.format);
	const uint32_t block = texel == 0 ? BlockBytes(image->backing.format) : 0u;
	if (texel == 0 && block == 0) {
		std::fprintf(stderr, "[nanprobe] %s img%u: format %s not dumped\n", label, slot,
		             vk::to_string(image->backing.format).c_str());
		return;
	}
	auto& graphics = context.GetGraphics();
	auto  device   = graphics.device;
	Entry e {};
	e.width  = image->backing.extent.width;
	e.height = image->backing.extent.height;
	e.texel  = texel;
	e.copy_w = e.width;
	e.copy_h = e.height;
	if (block != 0) {
		e.width  = (e.width + 3u) / 4u;
		e.height = (e.height + 3u) / 4u;
		e.texel  = block;
		texel    = block;
	}
	// saroslight: KYTY_PROBE_LAYERS=<n> copies up to n array layers (default 1) into one raw dump.
	static const uint32_t max_layers = [] {
		const auto* v = std::getenv("KYTY_PROBE_LAYERS");
		return v != nullptr && v[0] != '\0'
		           ? static_cast<uint32_t>(std::max<long>(std::strtol(v, nullptr, 10), 1))
		           : 1u;
	}();
	e.layers = image->info.IsVolume()
	               ? 1u
	               : std::max(1u, std::min(max_layers, image->info.resources.layers));
	std::snprintf(e.name, sizeof(e.name),
	              "nanprobe_%s_%016" PRIx64 "_img%u_%" PRIx64 "_%ux%u_%ub%s_L%u", label, hash, slot,
	              image->info.data.address, e.width, e.height, texel, block != 0 ? "blk" : "",
	              e.layers);
	vk::BufferCreateInfo create {};
	create.size  = static_cast<vk::DeviceSize>(e.width) * e.height * texel * e.layers;
	create.usage = vk::BufferUsageFlagBits::eTransferDst;
	if (device.createBuffer(&create, nullptr, &e.buffer) != vk::Result::eSuccess) return;
	vk::MemoryRequirements requirements {};
	device.getBufferMemoryRequirements(e.buffer, &requirements);
	const auto& memory = graphics.physical_device_memory_properties;
	const auto  wanted =
	    vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
	uint32_t type = UINT32_MAX;
	for (uint32_t i = 0; i < memory.memoryTypeCount; i++) {
		if ((requirements.memoryTypeBits & (1u << i)) != 0 &&
		    (memory.memoryTypes[i].propertyFlags & wanted) == wanted) {
			type = i;
			break;
		}
	}
	vk::MemoryAllocateInfo allocate {};
	allocate.allocationSize  = requirements.size;
	allocate.memoryTypeIndex = type;
	if (type == UINT32_MAX ||
	    device.allocateMemory(&allocate, nullptr, &e.memory) != vk::Result::eSuccess) {
		device.destroyBuffer(e.buffer, nullptr);
		return;
	}
	device.bindBufferMemory(e.buffer, e.memory, 0);
	if (device.mapMemory(e.memory, 0, VK_WHOLE_SIZE, {}, &e.mapped) != vk::Result::eSuccess) return;
	auto command = buffer.Handle();
	// Every earlier write (fragment storage writes, compute, transfers) before the copy.
	vk::MemoryBarrier full {};
	full.srcAccessMask = vk::AccessFlagBits::eMemoryWrite;
	full.dstAccessMask = vk::AccessFlagBits::eTransferRead;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                        vk::PipelineStageFlagBits::eTransfer, {}, 1, &full, 0, nullptr, 0,
	                        nullptr);
	image->Transit(vk::ImageLayout::eTransferSrcOptimal, vk::AccessFlagBits2::eTransferRead, {},
	               command);
	vk::BufferImageCopy copy {};
	copy.imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, e.layers};
	copy.imageExtent      = vk::Extent3D {e.copy_w, e.copy_h, 1};
	command.copyImageToBuffer(image->backing.image, vk::ImageLayout::eTransferSrcOptimal, e.buffer,
	                          1, &copy);
	vk::MemoryBarrier after {};
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eHostRead;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost,
	                        {}, 1, &after, 0, nullptr, 0, nullptr);
	e.tick = context.GetCommandScheduler().CurrentTick();
	Pending().push_back(e);
}
static void Write(vk::Device device, Entry& e) {
	const uint64_t       n       = static_cast<uint64_t>(e.width) * e.height;
	const auto*          src     = static_cast<const uint8_t*>(e.mapped);
	uint64_t             nonzero = 0;
	uint32_t             hi_min = UINT32_MAX, hi_max = 0, lo_min = UINT32_MAX, lo_max = 0;
	std::vector<uint8_t> bmp(n * 4);
	for (uint64_t i = 0; i < n; i++) {
		const uint8_t* t   = src + i * e.texel;
		uint32_t       low = 0;
		std::memcpy(&low, t, std::min<uint32_t>(e.texel, 4u));
		bool any = false;
		for (uint32_t b = 0; b < e.texel; b++)
			any |= t[b] != 0;
		uint8_t r = 0, g = 0, bl = 0;
		if (any) {
			nonzero++;
			lo_min = std::min(lo_min, low);
			lo_max = std::max(lo_max, low);
			if (e.texel >= 8) {
				uint32_t hi = 0;
				std::memcpy(&hi, t + 4, 4);
				hi_min = std::min(hi_min, hi);
				hi_max = std::max(hi_max, hi);
			}
			uint32_t h = low * 2654435761u;
			h ^= h >> 15;
			r  = static_cast<uint8_t>(64 + (h & 0xbf));
			g  = static_cast<uint8_t>(64 + ((h >> 8) & 0xbf));
			bl = static_cast<uint8_t>(64 + ((h >> 16) & 0xbf));
		}
		bmp[i * 4 + 0] = bl;
		bmp[i * 4 + 1] = g;
		bmp[i * 4 + 2] = r;
		bmp[i * 4 + 3] = 0xff;
	}
	const char* dir = std::getenv("KYTY_DUMP_DIR");
	std::string base =
	    dir != nullptr && dir[0] != 0 ? std::string(dir) + "/" + e.name : std::string(e.name);
	if (auto* f = std::fopen((base + ".raw").c_str(), "wb"); f != nullptr) {
		std::fwrite(src, 1, n * e.texel * e.layers, f);
		std::fclose(f);
	}
	uint8_t    header[54] {};
	const auto bytes = static_cast<uint32_t>(n * 4);
	const auto put   = [&](size_t at, uint32_t value) { std::memcpy(header + at, &value, 4); };
	header[0]        = 'B';
	header[1]        = 'M';
	put(2, 54u + bytes);
	put(10, 54u);
	put(14, 40u);
	put(18, e.width);
	put(22, static_cast<uint32_t>(-static_cast<int32_t>(e.height)));
	header[26] = 1;
	header[28] = 32;
	put(34, bytes);
	if (auto* f = std::fopen((base + ".bmp").c_str(), "wb"); f != nullptr) {
		std::fwrite(header, 1, sizeof(header), f);
		std::fwrite(bmp.data(), 1, bytes, f);
		std::fclose(f);
	}
	std::fprintf(
	    stderr, "[nanprobe] wrote %s: nonzero %.2f%% low 0x%08x..0x%08x high 0x%08x..0x%08x\n",
	    e.name,
	    100.0 * static_cast<double>(nonzero) / static_cast<double>(std::max<uint64_t>(n, 1)),
	    nonzero ? lo_min : 0u, lo_max, nonzero && e.texel >= 8 ? hi_min : 0u, hi_max);
	device.unmapMemory(e.memory);
	device.destroyBuffer(e.buffer, nullptr);
	device.freeMemory(e.memory, nullptr);
}
static void Poll(RenderContext& context) {
	auto& pending = Pending();
	if (pending.empty()) return;
	auto& scheduler = context.GetCommandScheduler();
	for (size_t i = 0; i < pending.size();) {
		if (pending[i].tick < scheduler.CurrentTick() && scheduler.IsFree(pending[i].tick)) {
			Write(context.GetGraphics().device, pending[i]);
			pending.erase(pending.begin() + static_cast<std::ptrdiff_t>(i));
		} else {
			i++;
		}
	}
}
} // namespace NanProbeImpl

// KYTY_LDS_DEVICE_BUFFER_MB (default 1024): the most memory the compute LDS device buffer may
// take; a direct dispatch with more workgroups than it holds runs its excess workgroups without
// LDS (their accesses read zero and drop writes), and says so once per shader.
static uint64_t ComputeLdsMaxBytes(const GraphicContext& graphics) {
	static const uint64_t configured = [] {
		const auto* value = std::getenv("KYTY_LDS_DEVICE_BUFFER_MB");
		const auto  mib   = value != nullptr && value[0] != '\0' ? std::strtoull(value, nullptr, 0) : 1024u;
		return std::max<uint64_t>(mib, 1u) << 20u;
	}();
	return std::min<uint64_t>(configured,
	                          graphics.GetPhysicalDeviceProperties().limits.maxStorageBufferRange);
}

// An indirect dispatch's workgroup count is GPU data: it gets at least this much (1,365 regions
// of 48 KiB), or the buffer as a direct dispatch grew it.
static constexpr uint64_t LdsIndirectBytes = 64ull << 20u;

bool RenderExecutor::BindComputeLds(const ShaderComputeInputInfo& input, PreparedBindings& bindings,
                                    const uint32_t* groups) {
	const auto& program = *input.stage.program;
	if (ShaderRecompiler::IR::FindBinding(
	        program.bindings, ShaderRecompiler::IR::DescriptorBindingKind::SharedMemory) == nullptr) {
		return false;
	}
	auto&          graphics = m_context.GetGraphics();
	const uint64_t region =
	    uint64_t {ShaderRecompiler::LdsStorageRegionDwords(input.lds_size_dwords)} * sizeof(uint32_t);
	EXIT_IF(region == 0);
	const uint64_t max_regions = std::max<uint64_t>(ComputeLdsMaxBytes(graphics) / region, 1u);
	uint64_t       regions     = 0;
	if (groups != nullptr) {
		const uint64_t count = uint64_t {groups[0]} * groups[1] * groups[2];
		regions              = std::min(count, max_regions);
		if (count > max_regions) {
			static std::atomic<uint32_t> logged {0};
			if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
				char text[256];
				std::snprintf(text, sizeof(text),
				              "Kyty LDS device buffer: compute shader 0x%016" PRIx64
				              " dispatches %" PRIu64 " workgroups of %u bytes of LDS; the buffer holds "
				              "%" PRIu64 " (KYTY_LDS_DEVICE_BUFFER_MB), the others run without LDS\n",
				              program.shader_hash, count, input.lds_size_dwords * 4u, max_regions);
				Log::WriteToConsoleAndLog(text);
			}
		}
	} else {
		const auto current = m_compute_lds != nullptr ? m_compute_lds->Size() / region : 0u;
		regions = std::min(std::max<uint64_t>(current, LdsIndirectBytes / region), max_regions);
	}
	regions            = std::max<uint64_t>(regions, 1u);
	const auto needed = regions * region;
	if (m_compute_lds == nullptr || m_compute_lds->Size() < needed) {
		auto& scheduler = m_context.GetCommandScheduler();
		const auto old_size = m_compute_lds != nullptr ? m_compute_lds->Size() : 0u;
		// Grows by at least half, so a growing series of dispatches reallocates a few times only.
		const auto size =
		    std::min(std::max(needed, old_size + old_size / 2u), max_regions * region);
		if (m_compute_lds != nullptr) {
			// Recorded commands of the current tick may still use the old buffer.
			scheduler.DeferOperation([old = std::move(m_compute_lds)]() mutable { old.reset(); });
		}
		m_compute_lds = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::DeviceLocal, 0,
		                                         vk::BufferUsageFlagBits::eStorageBuffer, size);
		static std::atomic<uint32_t> logged {0};
		if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
			char text[256];
			std::snprintf(text, sizeof(text),
			              "Kyty LDS device buffer (KYTY_LDS_DEVICE_BUFFER): %.1f MiB for compute shader "
			              "0x%016" PRIx64 " (%u bytes of LDS per workgroup, %" PRIu64 " workgroups%s)\n",
			              static_cast<double>(size) / (1024.0 * 1024.0), program.shader_hash,
			              input.lds_size_dwords * 4u, regions, groups == nullptr ? ", indirect" : "");
			Log::WriteToConsoleAndLog(text);
		}
	}
	// A direct dispatch binds its own regions; an indirect one every region the buffer holds.
	const auto range =
	    groups != nullptr ? needed : m_compute_lds->Size() / region * region;
	bindings.shared_memory = {m_compute_lds->Handle(), 0, range};
	return true;
}

// KYTY_ORDERED_APPEND=1 (default off; upstream d4465faa7): a dispatch with
// DISPATCH_INITIATOR.ORDERED_APPEND_ENABLE whose program uses GDS and whose workgroups are one
// guest wave without emulated LDS runs one workgroup per vkCmdDispatchBase, in launch order with a
// barrier between them, so ordered-append counters see the workgroups in order. Logged once.
bool OrderedAppendSplitEnabled() {
	static constexpr auto enabled_init = [] {
		const auto* value = std::getenv("KYTY_ORDERED_APPEND");
		return value != nullptr && std::strcmp(value, "1") == 0;
	};
	static constinit Common::StaticOnce<std::remove_cvref_t<decltype(enabled_init())>> enabled_once;
	const bool& enabled = enabled_once.Get(enabled_init);
	return enabled;
}

// KYTY_DCC_KEY10_FILL=1 (default off; Ghost of Yotei preset): the AGC Toolkit's clear to pixel. CS
// 0x2bd3cd129405f9a9 (V# in s[0:3], element in s[4:7], one formatted store per thread) with a
// 256-byte record stride stores the packed element (1-4 dwords of a 32-bit buffer format) once at
// the start of every 256-byte block after the Toolkit filled the target's DCC keys with 0x10; the
// hardware then reads every texel of such a block as that element. The texture cache keeps 0x10
// keys as uncompressed data, so the dispatch is replaced by a fill of the whole store range with
// the element (one dword pattern: every channel equal). Elements with unequal words keep the store
// as written (logged). Adapted from Erlou93/KytyPS5-Yotei KYTY_FIX_DCC_KEY_0X10 (renderCompute.cpp,
// TextureCache::RegisterDccPixelFill), which clears the texture at its next use instead.
static bool DccKey10FillEnabled() {
	static const bool enabled = [] {
		const auto* value = std::getenv("KYTY_DCC_KEY10_FILL");
		return value != nullptr && std::strcmp(value, "1") == 0;
	}();
	return enabled;
}

static bool TryDccKey10Fill(RenderContext& context, const ShaderComputeInputInfo& input,
                            uint32_t group_x, uint32_t group_y, uint32_t group_z,
                            bool use_thread_dimensions) {
	constexpr uint64_t ClearToPixelHash = 0x2bd3cd129405f9a9ull;
	const auto&        program          = *input.stage.program;
	const auto&        resources        = *input.stage.resources;
	if (program.shader_hash != ClearToPixelHash || use_thread_dimensions ||
	    resources.user_data.size() < 8u) {
		return false;
	}
	ShaderBufferResource v {};
	std::copy_n(resources.user_data.begin(), 4, v.fields);
	// KYTY_DCC_FILL_CS_LOG (diagnostics): the first dispatches of this shader with another record
	// stride (Erlou93/KytyPS5-Yotei registers stride-16 ones as DCC key fills).
	if (v.Stride() != 256u && std::getenv("KYTY_DCC_FILL_CS_LOG") != nullptr) {
		static std::atomic<uint32_t> fill_logged {0};
		if (fill_logged.fetch_add(1, std::memory_order_relaxed) < 64) {
			std::printf(
			    "DccFillCs: addr=0x%016" PRIx64 " stride=%u format=%u records=%u groups=%ux%ux%u "
			    "value=%08x,%08x,%08x,%08x swizzle=%d addtid=%d\n",
			    v.Base48(), v.Stride(), v.RawFormat(), v.NumRecords(), group_x, group_y, group_z,
			    resources.user_data[4], resources.user_data[5], resources.user_data[6],
			    resources.user_data[7], v.SwizzleEnabled() ? 1 : 0, v.AddTid() ? 1 : 0);
		}
	}
	if (v.Base48() == 0 || v.Stride() != 256u || v.SwizzleEnabled() || v.AddTid()) {
		return false;
	}
	// GFX10 buffer formats of 1-4 32-bit channels (UINT, SINT, FLOAT each): 20-22 (32), 62-64
	// (32_32), 72-74 (32_32_32), 75-77 (32_32_32_32).
	const uint32_t format   = v.RawFormat();
	const uint32_t channels = format >= 20u && format <= 22u   ? 1u
	                          : format >= 62u && format <= 64u ? 2u
	                          : format >= 72u && format <= 74u ? 3u
	                          : format >= 75u && format <= 77u ? 4u
	                                                           : 0u;
	const uint64_t threads =
	    uint64_t {group_x} * group_y * group_z * std::max(input.threads_num[0], 1u) *
	    std::max(input.threads_num[1], 1u) * std::max(input.threads_num[2], 1u);
	const uint64_t bytes = std::min<uint64_t>(v.NumRecords(), threads) * 256u;
	if (channels == 0 || bytes == 0) {
		return false;
	}
	const uint32_t value = resources.user_data[4];
	bool           equal = true;
	for (uint32_t i = 1; i < channels; i++) {
		equal = equal && resources.user_data[4u + i] == value;
	}
	static std::atomic<uint32_t> logged {0};
	if (logged.fetch_add(1, std::memory_order_relaxed) < 32) {
		LOGF("KYTY_DCC_KEY10_FILL: clear to pixel addr=0x%016" PRIx64 " bytes=0x%" PRIx64
		     " channels=%u element=%08x,%08x,%08x,%08x: %s\n",
		     v.Base48(), bytes, channels, resources.user_data[4],
		     channels > 1 ? resources.user_data[5] : 0u, channels > 2 ? resources.user_data[6] : 0u,
		     channels > 3 ? resources.user_data[7] : 0u,
		     equal ? "filled" : "unequal words, store kept as written");
	}
	if (!equal) {
		return false;
	}
	context.GetBufferCache().FillBuffer(v.Base48(), bytes, value, false);
	return true;
}

// sarosfable: KYTY_BUNDLE_LOG=1 (diagnostic, default off). After KYTY_BUNDLE_LOG_AFTER_S (140)
// seconds, the first two dispatches of every compute shader that has no program print their user
// data; one whose user data has the layout of the command-compaction kernel (SAROS cs
// d872ee3c0e77b1ff: s0 records, s1 record bytes, s2 trailer bytes, s3 args offset|stride<<16, V#
// args s4, V# input s8, V# output s12) also prints its record indices, their dispatch arguments,
// records, and the output region.
static const auto g_bundle_t0 = std::chrono::steady_clock::now();
static bool       BundleLogEnabled() {
	static const bool enabled = [] {
		const auto* value = std::getenv("KYTY_BUNDLE_LOG");
		return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
	}();
	return enabled;
}
static void BundleHex(const char* what, uint64_t addr, uint32_t bytes) {
	std::vector<uint32_t> words((bytes + 3u) / 4u);
	if (words.empty() ||
	    !LibKernel::Memory::TryReadBacking(addr, words.data(), words.size() * 4u)) {
		std::fprintf(stderr, "[bundle]   %s 0x%010" PRIx64 " +%u: unreadable\n", what, addr, bytes);
		return;
	}
	for (size_t i = 0; i < words.size(); i += 8) {
		std::string line;
		char        part[16];
		for (size_t k = i; k < std::min(words.size(), i + 8); k++) {
			std::snprintf(part, sizeof(part), " %08x", words[k]);
			line += part;
		}
		std::fprintf(stderr, "[bundle]   %s 0x%010" PRIx64 ":%s\n", what, addr + i * 4u,
		             line.c_str());
	}
}
template <class Cs, class Cache>
static void BundleLogNoProgram(const char* path, const Cs& cs, Cache& cache, uint32_t gx,
                               uint32_t gy, uint32_t gz, uint64_t args_addr) {
	static const double after = [] {
		const auto* value = std::getenv("KYTY_BUNDLE_LOG_AFTER_S");
		return value != nullptr && value[0] != '\0' ? std::atof(value) : 140.0;
	}();
	if (std::chrono::duration<double>(std::chrono::steady_clock::now() - g_bundle_t0).count() <
	    after)
		return;
	const uint64_t va = cs.cs_regs.data_addr;
	{
		static std::mutex                             mutex;
		static std::unordered_map<uint64_t, uint32_t> seen;
		std::scoped_lock                              lock(mutex);
		if (++seen[va] > 2) return;
	}
	const uint32_t* s = cs.cs_user_sgpr.value;
	std::fprintf(stderr,
	             "[bundle] no-program %s va 0x%010" PRIx64 " grid %ux%ux%u args 0x%010" PRIx64
	             " ud(%u): %08x %08x %08x %08x | %08x %08x %08x %08x | %08x %08x %08x %08x | %08x "
	             "%08x %08x %08x\n",
	             path, va, gx, gy, gz, args_addr, cs.cs_user_sgpr.count, s[0], s[1], s[2], s[3],
	             s[4], s[5], s[6], s[7], s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15]);
	const auto base = [&](int i) {
		return s[i] | (static_cast<uint64_t>(s[i + 1] & 0xffffu) << 32u);
	};
	const auto size = [&](int i) {
		const uint64_t stride = (s[i + 1] >> 16u) & 0x3fffu;
		return stride == 0 ? uint64_t {s[i + 2]} : stride * s[i + 2];
	};
	const uint32_t n = s[0], r = s[1] & 0xffffu, tail = s[2];
	const uint64_t args = base(4), in = base(8), out = base(12);
	if (n == 0 || n > 8192u || r == 0 || r > 4096u || (r & 3u) != 0 || tail > 4096u || args == 0 ||
	    in == 0 || out == 0) {
		return;
	}
	const uint32_t arg_off = s[3] & 0xffffu, arg_stride = s[3] >> 16u;
	std::fprintf(
	    stderr,
	    "[bundle] compactor layout: records %u x %u bytes, trailer %u bytes, args 0x%010" PRIx64
	    "+0x%" PRIx64 " (offset %u stride %u), input 0x%010" PRIx64 "+0x%" PRIx64
	    ", output 0x%010" PRIx64 "+0x%" PRIx64 " (commands at +8, trailer at +0x%x)\n",
	    n, r, tail, args, size(4), arg_off, arg_stride, in, size(8), out, size(12), 8u + n * r);
	std::vector<uint32_t> index(n);
	if (!LibKernel::Memory::TryReadBacking(in, index.data(), n * 4u)) {
		std::fprintf(stderr, "[bundle]   index table unreadable\n");
		return;
	}
	uint32_t live = 0, nonempty = 0;
	for (uint32_t i = 0; i < n; i++) {
		if (index[i] == 0xffffffffu) continue;
		live++;
		uint32_t       a[3]  = {0, 0, 0};
		const uint64_t at    = args + arg_off + uint64_t {arg_stride} * index[i];
		const bool     ok    = LibKernel::Memory::TryReadBacking(at, a, sizeof(a));
		const bool     dirty = cache.HasGpuDirtyBytes(at, sizeof(a));
		if (ok && a[0] != 0 && a[1] != 0 && a[2] != 0) nonempty++;
		if (i < 96u) {
			std::fprintf(
			    stderr, "[bundle]   record %u index %u args 0x%010" PRIx64 " = %ux%ux%u%s%s\n", i,
			    index[i], at, a[0], a[1], a[2], dirty ? " gpu-dirty" : "", ok ? "" : " unreadable");
		}
	}
	std::fprintf(
	    stderr,
	    "[bundle]   %u of %u records have an index, %u with non-empty arguments in guest memory\n",
	    live, n, nonempty);
	for (uint32_t i = 0; i < std::min(n, 2u); i++) {
		BundleHex(i == 0 ? "record0" : "record1", in + n * 4u + uint64_t {r} * i, r);
	}
	BundleHex("out-head", out, 8u + std::min(n * r, 192u));
	BundleHex("out-trailer", out + 8u + n * r, std::min(tail, 256u));
}

// nps5 ryfence KYTY_BDA_FENCE (cache/bdaFence.h): the values of a BDA-writing dispatch's
// host-checked slice sources at record time; none when the switch is off or the program has no
// fence info.
template <typename InputInfo>
static std::optional<BdaFence::Context>
BdaFenceContextOf(BufferCache& cache, const InputInfo& input_info,
                  const std::array<uint32_t, 3>& groups, bool groups_known) {
	const auto* program = input_info.stage.program;
	if (BufferCache::BdaFenceMode() == BdaFence::Mode::Off || program == nullptr ||
	    program->info.bda_fence.empty() || input_info.stage.resources == nullptr) {
		return std::nullopt;
	}
	const auto* info = cache.BdaFenceInfoOf(program->shader_hash, program->info.bda_fence);
	if (info == nullptr || !info->eligible) {
		return std::nullopt;
	}
	const auto& resources = *input_info.stage.resources;
	return BdaFence::MakeContext(
	    *info, resources.user_data, resources.flattened_srt, groups, groups_known,
	    [&](uint32_t binding, std::array<uint32_t, 4>& words) {
		    if (binding >= resources.buffers.size() ||
		        resources.buffers[binding].dword_count < 4u) {
			    return false;
		    }
		    std::copy_n(resources.buffers[binding].dwords.begin(), 4, words.begin());
		    return true;
	    },
	    [&](uint32_t offset) {
		    return std::any_of(resources.gpu_fills.begin(), resources.gpu_fills.end(),
		                       [&](const auto& fill) { return fill.flat_offset == offset; });
	    });
}

void RenderExecutor::DispatchDirect(uint64_t submit_id, CommandBuffer& buffer,
                                    uint32_t thread_group_x, uint32_t thread_group_y,
                                    uint32_t thread_group_z, uint32_t mode, bool async_compute) {
	std::shared_ptr<const void> run;
	DispatchDirectOne(submit_id, buffer, thread_group_x, thread_group_y, thread_group_z, mode,
	                  async_compute, nullptr, &run);
	if (run != nullptr) {
		// KYTY_CALL_PARTITIONS: once per partition (callPartitionDispatch.cpp).
		DispatchPartitions(buffer, run, [&](const PartitionStep& step) {
			DispatchDirectOne(submit_id, buffer, thread_group_x, thread_group_y, thread_group_z,
			                  mode, async_compute, &step, nullptr);
		});
	}
}

void RenderExecutor::DispatchDirectOne(uint64_t submit_id, CommandBuffer& buffer,
                                       uint32_t thread_group_x, uint32_t thread_group_y,
                                       uint32_t thread_group_z, uint32_t mode, bool async_compute,
                                       const PartitionStep*         step,
                                       std::shared_ptr<const void>* partition_run) {
	const WatchRange::CpReadSiteScope site_scope("dispatch"); // KYTY_CP_FAULT_WRITERS
	KYTY_GPU_OP_SITE("dispatch");
	// KYTY_CP_GAP_STATS: this scope's phases (drawPrep/cpGaps.h).
	const CpGaps::Scope gap(CpGaps::Cat::DispatchOp);
	EXIT_IF(buffer.IsInvalid());
	m_context.GetCommandScheduler().PopReadyOperations();
	auto& ctx    = buffer.GetRegisters();
	auto& sh_ctx = buffer.GetShaders();

	buffer.SetDebugInfo(static_cast<uint32_t>(CommandBufferDebugOp::DispatchDirect), submit_id,
	                    thread_group_x, thread_group_y, thread_group_z, mode,
	                    sh_ctx.GetCs().cs_regs.data_addr);

	if (thread_group_x == 0 || thread_group_y == 0 || thread_group_z == 0) {
		static std::atomic<uint32_t> log_count {0};
		if (log_count.fetch_add(1, std::memory_order_relaxed) < 32) {
			LOGF("GraphicsRenderDispatchDirect: skipping zero-sized dispatch groups=%ux%ux%u "
			     "mode=0x%08" PRIx32 " shader=0x%016" PRIx64 "\n",
			     thread_group_x, thread_group_y, thread_group_z, mode,
			     sh_ctx.GetCs().cs_regs.data_addr);
		}
		return;
	}

	RenderLockGuard lock(m_context.GetMutex());
	// KYTY_DRAW_RUN: a dispatch ends the run of the draws before it (drawPrep/drawRun.h).
	BeginDrawRun();
	if (PassDump::Before(m_context)) { // KYTY_PASS_DUMP: the previous pass segment's outputs
		buffer.EndRendering();
		PassDump::Flush(m_context);
	}
	if (sh_ctx.GetCs().cs_regs.data_addr == 0) {
		LOGF("GraphicsRenderDispatchDirect: temporary: ignoring dispatch with null CS shader, "
		     "groups=%ux%ux%u mode=%u\n",
		     thread_group_x, thread_group_y, thread_group_z, mode);
		return;
	}

	if (sh_ctx.GetCs().cs_regs.data_addr == 0) {
		return;
	}

	constexpr uint32_t DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS = 1u << 5u;
	constexpr uint32_t DISPATCH_INITIATOR_BASE_BITS             = 0x41u;
	constexpr uint32_t DISPATCH_INITIATOR_MODIFIER_BITS         = 0xa038u;
	constexpr uint32_t DISPATCH_INITIATOR_KNOWN_MASK =
	    DISPATCH_INITIATOR_BASE_BITS | DISPATCH_INITIATOR_MODIFIER_BITS;

	const uint32_t unknown_mode_bits = mode & ~DISPATCH_INITIATOR_KNOWN_MASK;
	if (unknown_mode_bits != 0) {
		static std::atomic<uint32_t> log_count {0};
		if (log_count.fetch_add(1, std::memory_order_relaxed) < 32) {
			LOGF("GraphicsRenderDispatchDirect: unknown dispatch initiator bits "
			     "mode=0x%08" PRIx32 " unknown=0x%08" PRIx32 " shader=0x%016" PRIx64
			     " groups=%ux%ux%u\n",
			     mode, unknown_mode_bits, sh_ctx.GetCs().cs_regs.data_addr, thread_group_x,
			     thread_group_y, thread_group_z);
		}
	}

	const auto& cs_regs = sh_ctx.GetCs();
	const auto& sh_regs = ctx.GetShaderRegisters();

	ShaderComputeInputInfo input_info {};
	const bool use_thread_dimensions = (mode & DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0;
	DrawPrep::MakeComputeInputInfo(cs_regs, {thread_group_x, thread_group_y, thread_group_z, mode},
	                               input_info);
	// After MakeComputeInputInfo (it resets the info). Part of the program key (GETREG HW_ID2).
	input_info.async_compute = async_compute;
	// KYTY_SHADER_CALLS_SPLIT: each program of a split kernel's chain is looked up from this.
	const auto pristine_info = input_info;
	CpGaps::Phase(CpGaps::Cat::DispatchProgram);
	ShaderProgram compute_program;
	// KYTY_DRAW_PREP_DISPATCH (drawPrep.h): the program a worker prepared from this dispatch's
	// register snapshot, when its certificate holds; otherwise the serial lookup. Workers prepare
	// graphics-queue dispatches only (MakeComputeInputInfo leaves async_compute false).
	auto* const prepared = std::exchange(m_prepared_dispatch, nullptr);
	if (step != nullptr) {
		PipelineCache::SelectCallSplitCode(step->code);
	}
	if (step == nullptr && prepared != nullptr && !async_compute &&
	    DrawPrep::ValidateDispatch(*prepared, input_info)) {
		if (DrawPrep::VerifyMode() != 0) {
			// The serial lookup on copies; it only reads memory the certificate proved clean.
			auto serial_prep = std::make_unique<PipelineCache::StagePrep>();
			auto serial_info = input_info;
			const auto serial_program = m_context.GetPipelineCache().GetComputeProgram(
			    cs_regs, sh_regs, serial_info, *serial_prep);
			(void)DrawPrep::VerifyDispatch(*prepared, serial_program, serial_info, *serial_prep);
		}
		// The prepared program is never a call kernel's (PrepareComputeProgramSpeculative): a run
		// left on this thread belongs to another dispatch.
		PipelineCache::DropCallRuns();
		std::swap(m_compute_prep, prepared->compute_prep);
		input_info                 = prepared->compute_info;
		input_info.stage.resources = &m_compute_prep.resources;
		compute_program            = prepared->compute_program;
	} else {
		const WatchRange::CpReadSiteScope cp_read_site("dispatch.prog"); // KYTY_CP_FAULT_WRITERS
		compute_program = m_context.GetPipelineCache().GetComputeProgram(cs_regs, sh_regs, input_info,
		                                                                 m_compute_prep);
	}
	if (step != nullptr) {
		PipelineCache::SelectCallSplitCode(nullptr);
	}
	if (partition_run != nullptr) {
		if (auto run = PipelineCache::TakePartitionRun(); run != nullptr) {
			*partition_run = std::move(run);
			ResetBindings();
			return;
		}
	}
	CpGaps::Phase(CpGaps::Cat::DispatchOp);
	// KYTY_RT_DUMP_BVH (diagnostic): before any binding is prepared (its readbacks may flush the
	// recording). Programs with BVH instructions only.
	if (RtBvhDumpEnabled() && compute_program && input_info.stage.program->info.uses_bvh) {
		RtBvhDispatch dump {};
		dump.shader_hash    = input_info.stage.program->shader_hash;
		dump.shader_address = cs_regs.cs_regs.data_addr;
		dump.user_sgpr      = std::span<const uint32_t>(
		    cs_regs.cs_user_sgpr.value,
		    std::min<uint32_t>(cs_regs.cs_user_sgpr.count, HW::UserSgprInfo::SGPRS_MAX));
		dump.groups = {thread_group_x, thread_group_y, thread_group_z};
		dump.frame  = static_cast<int>(m_context.GetGpu().GetFrameNum());
		RtBvhDumpOnDispatch(dump);
	}
	if (WatchReadEnabled() && compute_program) {
		WatchReadOnDispatch(
		    input_info.stage.program->shader_hash,
		    std::span<const uint32_t>(
		        cs_regs.cs_user_sgpr.value,
		        std::min<uint32_t>(cs_regs.cs_user_sgpr.count, HW::UserSgprInfo::SGPRS_MAX)),
		    static_cast<int>(m_context.GetGpu().GetFrameNum()));
	}
	if (!compute_program) {
		if (BundleLogEnabled()) [[unlikely]] {
			BundleLogNoProgram("direct", cs_regs, m_context.GetBufferCache(), thread_group_x,
			                   thread_group_y, thread_group_z, 0);
		}
		// Temporary until RT is implemented.
		DropProgramless(m_context.GetPipelineCache());
		return;
	}
	if (auto split = PipelineCache::TakeCallSplitRun(); split != nullptr) {
		// A kernel with call loops runs as its chain of dispatches (callSplitDispatch.cpp).
		ResetBindings();
		PassCensus::Exec(
		    'c', input_info.stage.program != nullptr ? input_info.stage.program->shader_hash : 0,
		    2);
		if (input_info.stage.program != nullptr && input_info.stage.resources != nullptr) {
			// KYTY_DISPATCH_TRACE / _IMAGE: split kernels too (their chain never reaches the trace
			// below).
			const uint32_t traced_groups[3] {thread_group_x, thread_group_y, thread_group_z};
			TraceDispatch(m_context, input_info, traced_groups, 0);
		}
		if (!use_thread_dimensions) {
			const auto image_dump = PlanCsImageDump(input_info);
			buffer.EndRendering();
			DispatchCallSplit(buffer, pristine_info, split, cs_regs, sh_regs, thread_group_x,
			                  thread_group_y, thread_group_z);
			RunCsImageDump(m_context, image_dump);
			PassDumpNoteDispatch(input_info); // KYTY_PASS_DUMP
		}
		if (IndirectLogEnabled()) [[unlikely]] {
			static std::mutex                   drop_mutex;
			static std::unordered_set<uint64_t> drop_logged;
			const uint64_t                      va         = cs_regs.cs_regs.data_addr;
			bool                                first_drop = false;
			{
				std::scoped_lock drop_lock(drop_mutex);
				first_drop = drop_logged.insert(va).second;
			}
			if (first_drop) {
				std::fprintf(
				    stderr, "[nanite] CS dropped (%s): no program for shader va 0x%010" PRIx64 "\n",
				    "indirect", va);
			}
		}
		if (IndirectLogEnabled()) [[unlikely]] {
			static std::mutex                   drop_mutex;
			static std::unordered_set<uint64_t> drop_logged;
			const uint64_t                      va         = cs_regs.cs_regs.data_addr;
			bool                                first_drop = false;
			{
				std::scoped_lock drop_lock(drop_mutex);
				first_drop = drop_logged.insert(va).second;
			}
			if (first_drop) {
				std::fprintf(
				    stderr, "[nanite] CS dropped (%s): no program for shader va 0x%010" PRIx64 "\n",
				    "direct", va);
			}
		}
		return;
	}
	if (use_thread_dimensions) {
		input_info.dispatch_threads_num[0]    = thread_group_x;
		input_info.dispatch_threads_num[1]    = thread_group_y;
		input_info.dispatch_threads_num[2]    = thread_group_z;
	}

	const auto& program   = *input_info.stage.program;
	PassCensus::Exec('c', program.shader_hash, 0);
	WatchRange::SetCurrentOp("CS", program.shader_hash);
	WatchRange::NoteDispatch(program.shader_hash, async_compute, thread_group_x, thread_group_y,
	                         thread_group_z, false);
	WatchRange::SetCurrentOpDetail(
	    static_cast<uint32_t>(m_context.GetGpu().GetFrameNum()),
	    input_info.stage.resources->user_data.data(),
	    static_cast<uint32_t>(input_info.stage.resources->user_data.size()), thread_group_x,
	    thread_group_y, thread_group_z);
	const auto& resources = *input_info.stage.resources;
	// A recorded metadata clear consumes the dispatch unless KYTY_COMPUTE_META_CLEAR_DISPATCH keeps
	// its guest writes (upstream 01ce97388).
	bool keep_meta_dispatch = false;
	RecordHtileRewriteClear(buffer.GetContext().GetTextureCache(), input_info);
	if (UpdateComputeMetaClears(input_info, buffer, &keep_meta_dispatch) &&
	    !ComputeMetaClearDispatchEnabled() && !keep_meta_dispatch) {
		// KYTY_STENCIL_PLANE_SYNC=2: the consumed fill may also cover images at the same address
		// (Ghost of Yotei zero-fills its z-fail volume stencil plane 0x50615a0000, also an HTile
		// there, every frame); give them the clear too, or the plane keeps last frame's counts.
		if (TextureCache::StencilPlaneSyncLevel() >= 2 && TextureCache::PreserveStencilEnabled()) {
			(void)TryConsumeComputeImageClear(input_info, buffer, thread_group_x, thread_group_y,
			                                  thread_group_z, mode);
		}
		ResetBindings();
		return;
	}
	if (TryConsumeComputeImageClear(input_info, buffer, thread_group_x, thread_group_y,
	                                thread_group_z, mode, cs_regs.cs_regs.data_addr)) {
		ResetBindings();
		return;
	}
	// mfxlayer KYTY_CS_KO (metalfx.h; diagnostic, default off): knocked-out compute shaders.
	if (MetalFx::CsKnockoutEnabled() && MetalFx::CsKnockout(program.shader_hash)) [[unlikely]] {
		ResetBindings();
		return;
	}
	if (!CsInputZeros().empty()) [[unlikely]] {
		RunCsInputZero(input_info, buffer); // nps5 rylight3 KYTY_CS_INPUT_ZERO
	}
	if (!CsSkipFills().empty() && RunCsSkipFill(input_info, buffer)) [[unlikely]] {
		ResetBindings(); // nps5 rycs KYTY_CS_SKIP_FILL: outputs cleared, program not dispatched
		return;
	}
	if (!CsInputFills().empty()) [[unlikely]] {
		RunCsInputFill(input_info, buffer); // nps5 rylight8 KYTY_CS_INPUT_FILL
	}
	if (CsFillUnlessWritten().Enabled())
	    [[unlikely]] { // nps5 ryfog KYTY_CS_INPUT_FILL_UNLESS_WRITTEN
		CsNoteImageWrites(input_info, m_context.GetGpu().GetFrameNum());
	}
	if (step == nullptr && TryFillMappedParts(m_context, input_info, thread_group_x, thread_group_y,
	                                          thread_group_z, mode)) {
		ResetBindings();
		return;
	}
	if (DccKey10FillEnabled() &&
	    TryDccKey10Fill(m_context, input_info, thread_group_x, thread_group_y, thread_group_z,
	                    use_thread_dimensions)) {
		ResetBindings();
		return;
	}
	// rtimage KYTY_COMPUTE_IMAGE_COPY: a surface copy through two buffers as a native image copy.
	bool     copy_verify_kernel = false;
	uint32_t copy_slots[2]      = {0, 0};
	uint64_t copy_source = 0, copy_destination = 0, copy_size = 0;
	if (const auto copy_mode = ComputeImageCopy::GetMode();
	    copy_mode != ComputeImageCopy::Mode::Off) [[unlikely]] {
		if (const auto copy = ComputeImageCopy::Find(program.shader_hash);
		    copy &&
		    ResolveComputeBufferCopy(input_info, thread_group_x, thread_group_y, thread_group_z,
		                             mode, *copy, copy_source, copy_destination, copy_size)) {
			TilerTrace::Count("imgcopy.kernel-dispatch", 1, copy_size);
			if (copy_mode == ComputeImageCopy::Mode::VerifyKernel) {
				copy_verify_kernel = true;
				copy_slots[0]      = copy->source;
				copy_slots[1]      = copy->destination;
			} else if (m_context.GetTextureCache().CopyImageFromBuffers(
			               buffer, copy_source, copy_destination, copy_size,
			               copy_mode == ComputeImageCopy::Mode::VerifyImage)) {
				ResetBindings();
				return;
			}
		}
	}

	if (use_thread_dimensions) {
		thread_group_x = input_info.workgroup_counts[0];
		thread_group_y = input_info.workgroup_counts[1];
		thread_group_z = input_info.workgroup_counts[2];
	}

	buffer.EndRendering();
	CpGaps::Phase(CpGaps::Cat::DispatchPipeline);
	// A software ray-tracing kernel whose pipeline is still being built, or any RT kernel after one
	// failed to build (rtSession.h), is skipped: the lighting it feeds lags or stays as it was.
	const bool rt_kernel    = input_info.stage.program->info.uses_bvh;
	const bool rt_load_hold = RtLoadHold(rt_kernel);
	auto*      pipeline_or_null =
	    rt_kernel && (RtBudgetHold(m_context) || rt_load_hold)
	        ? nullptr
	        : m_context.GetPipelineCache().TryGetComputePipeline(input_info, compute_program);
	// The pipeline is ready and no hold applies: the probe gate has the last word (rtSession.h).
	if (pipeline_or_null != nullptr && rt_kernel && RtProbeHold(m_context)) {
		pipeline_or_null = nullptr;
	}
	if (pipeline_or_null == nullptr) {
		ResetBindings();
		return;
	}
	auto& pipeline = *pipeline_or_null;
	const bool peek     = DispatchPeekWanted(input_info);
	if (peek) DispatchPeek(m_context, buffer, input_info, 0);
	auto& bindings = m_compute_bindings;
	CpGaps::Phase(CpGaps::Cat::DispatchBind);
	BufferCache::SetWatchProgram(
	    input_info.stage.program != nullptr ? input_info.stage.program->shader_hash : 0,
	    input_info.async_compute ? 1 : 0);
	if (NanProbe::Get().any) [[unlikely]] {
		NanProbe::LastCs().store(program.shader_hash, std::memory_order_relaxed);
	}
	PrepareBindings(input_info.stage, bindings);
	if (step != nullptr) {
		// KYTY_CALL_PARTITIONS: the first steps, to see that the parameters reach the program.
		static std::atomic<uint32_t> logged {0};
		if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
			Log::WriteToConsoleAndLog(
			    fmt::format("KYTY_CALL_PARTITIONS: step of CS 0x{:016x}: call-state dword {}, "
			                "report 0x{:x}, target 0x{:x}, bvh {}\n",
			                input_info.stage.program->shader_hash,
			                input_info.stage.program->bindings.call_state_dword, step->report,
			                step->target, input_info.stage.program->info.uses_bvh ? 1 : 0));
		}
	}
	if (step != nullptr && input_info.stage.program->bindings.call_state_dword !=
	                           ShaderRecompiler::IR::PushData::NoStart) {
		const auto     dword = input_info.stage.program->bindings.call_state_dword;
		const uint32_t params[ShaderRecompiler::IR::BindingLayout::CallStateDwords] = {
		    static_cast<uint32_t>(step->report),
		    static_cast<uint32_t>(step->report >> 32u),
		    static_cast<uint32_t>(step->target),
		    static_cast<uint32_t>(step->target >> 32u),
		    0u,
		    0u,
		    0u};
		std::copy(std::begin(params), std::end(params), bindings.shader_data.begin() + dword);
	}
	if (program.bindings.dispatch_thread_dword != ShaderRecompiler::IR::PushData::NoStart) {
		// The requested thread extents initialize EXEC (upstream e4aca7a60).
		std::copy(std::begin(input_info.dispatch_threads_num),
		          std::end(input_info.dispatch_threads_num),
		          bindings.shader_data.begin() + program.bindings.dispatch_thread_dword);
	}
	// The native dispatch size bounds workgroup ids for write-range proofs.
	bindings.dispatch_groups     = {thread_group_x, thread_group_y, thread_group_z};
	bindings.has_dispatch_groups = true;
	bindings.has_gather_groups   = false;
	if (program.info.uses_dma) {
		PrefaultDmaPointers(m_context.GetBufferCache(), input_info.stage);
	}
	// KYTY_DISPATCH_OVERLAP_UPLOADS: uploads of this preparation stay pending for the dispatch's
	// flush while the overlap chain is open (CommandBuffer::KeepUploadsForDispatch).
	struct DispatchPrepScope {
		const CommandBuffer& buffer;
		explicit DispatchPrepScope(const CommandBuffer& b): buffer(b) {
			buffer.SetDispatchPrep(true);
		}
		~DispatchPrepScope() { buffer.SetDispatchPrep(false); }
		void End() const { buffer.SetDispatchPrep(false); }
	} dispatch_prep(buffer);
	if (program.info.bda_writes) {
		m_context.GetBufferCache().SnapshotBdaMergePages(program.shader_hash); // KYTY_BDA_CPU_MERGE
	}
	BackAddressBases(m_context, input_info.stage);
	FindBuffers(bindings);
	if (MetalFx::FindWide()) [[unlikely]] {
		MetalFx::FindLog("dispatch", bindings, m_context.GetTextureCache(), ImageId {}, 0);
	}
	// mfxlayer KYTY_METALFX_UE (metalfx.h, default off): UE's FSR3 upscaler slot.
	if (MetalFx::UeEnabled()) [[unlikely]] {
		if (const int ue =
		        MetalFx::UeDispatch(buffer, bindings, m_context.GetTextureCache(), &m_context);
		    ue != 0) {
			if (ue == 2) {
				auto& ue_cache = m_context.GetTextureCache();
				ue_cache.CommitGpuWrite(ue_cache.GetImage(MetalFx::UeOutput()));
				if (const ImageId second = MetalFx::UeSecondOutput(); second) {
					ue_cache.CommitGpuWrite(ue_cache.GetImage(second));
				}
			}
			ResetBindings();
			return;
		}
	}
	// mfxlayer KYTY_METALFX_COMPUTE_REPLACE (metalfx.h, default off): MetalFX instead of the
	// dispatch.
	if (MetalFx::Requested() && MetalFx::ComputeReplace(input_info.stage.program->shader_hash))
	    [[unlikely]] {
		if (TryMetalFxCompute(buffer, bindings)) {
			ResetBindings();
			return;
		}
	}
	if (MetalFx::ResAuditEnabled()) [[unlikely]] {
		const uint32_t groups[3]  = {thread_group_x, thread_group_y, thread_group_z};
		const uint32_t threads[3] = {cs_regs.cs_regs.num_thread_x, cs_regs.cs_regs.num_thread_y,
		                             cs_regs.cs_regs.num_thread_z};
		MetalFx::ResAudit("dispatch", bindings, m_context.GetTextureCache(), ImageId {}, 0, groups,
		                  threads, cs_regs.cs_regs.data_addr);
	}
	CpGaps::Phase(CpGaps::Cat::DispatchBda);
	if (program.info.uses_dma) {
		NoteBdaUser("dispatch", static_cast<uint32_t>(program.stage), program.shader_hash,
		            program.info.bda_writes, 0, 0);
		// KYTY_BDA_REACH: the dispatch's reach (workgroup ids bounded by a direct dispatch's size).
		const RenderContext::BdaReachStage reach {.runtime          = &input_info.stage,
		                                          .bindless_patches = bindings.bindless_patches,
		                                          .groups           = bindings.dispatch_groups,
		                                          .has_groups       = bindings.has_dispatch_groups};
		// KYTY_RT_HW: the guest TLAS needs cached buffers before the pass maps the page table.
		if (program.info.ray_query_sites != 0) {
			PrefaultNativeRayTracing(m_context.GetBufferCache(), program.info,
			                         input_info.stage.resources->user_data);
		}
		m_context.PrepareBda(std::span<const RenderContext::BdaReachStage>(&reach, 1));
	}
	// KYTY_RT_HW: the host acceleration structures of the program's guest TLAS.
	if (program.info.ray_query_sites != 0) {
		PrepareNativeRayTracingDispatch(
		    m_context.GetNativeRayTracing(), buffer.Handle(), program.info,
		    input_info.stage.resources->user_data, m_context.GetGpu().GetFrameNum(),
		    [this](uint64_t address, uint64_t size) { return m_context.IsMapped(address, size); });
	}
	if (program.info.uses_bvh) {
		Profiler::CountFrameEvent(Profiler::FrameEvent::RtStubDispatches);
	}
	if (program.info.bda_writes) {
		// KYTY_BDA_WRITES: settled synchronously right after the dispatch below. The settle relies
		// on PrepareBda's pass above having uploaded every CPU-dirty page first.
		EXIT_IF(!program.info.uses_dma);
		m_context.GetBufferCache().PrepareBdaWrites();
	}
	CpGaps::Phase(CpGaps::Cat::DispatchRebind);
	RebindImages(bindings);
	if (PassTrace::Active()) [[unlikely]] {
		PreparedBindings* traced = &bindings;
		TracePass(m_context.GetTextureCache(), "dispatch",
		          std::span<PreparedBindings* const>(&traced, 1), {});
	}
	BindComputeLds(input_info, bindings, input_info.workgroup_counts);
	PreparedBindings* flight_stage = &bindings;
	FlightRecDraw::Begin('X', std::span<PreparedBindings* const>(&flight_stage, 1),
	                     m_context.GetCommandScheduler().CurrentTick());
	m_rebind_epoch = m_context.GetBufferCache().UnregisterEpoch();
	RebindBuffers(bindings);
	// KYTY_REBIND_AFTER_JOIN: a later binding's lookup joined a buffer an earlier one resolved.
	if (RebindAfterJoinEnabled()) {
		auto& cache = m_context.GetBufferCache();
		for (uint32_t pass = 0; pass < 4 && cache.UnregisterEpoch() != m_rebind_epoch; pass++) {
			NoteRebindAfterJoin("dispatch", nullptr);
			m_rebind_epoch = cache.UnregisterEpoch();
			RebindBuffers(bindings);
		}
	}
	// nps5 rylight KYTY_CS_PREFILL: listed metadata reads bind the word's scratch buffer.
	if (MetaReadState::PrefillRequest().Active()) [[unlikely]] {
		ApplyCsPrefill(m_context, input_info, bindings);
	}
	if (!CsImageWatches().empty()) [[unlikely]] {
		NoteCsImageWatch(m_context, input_info, bindings); // nps5 rylight KYTY_WATCH_CS_IMAGE
	}
	LogCsImages(m_context, input_info); // nps5 rylight KYTY_CS_IMAGE_LOG (diagnostic)
	if (!CsImageSwaps().empty()) [[unlikely]] {
		ApplyCsImageSwap(m_context, input_info, bindings); // nps5 rylight KYTY_CS_IMAGE_SWAP
	}
	FlightRecDraw::End(m_context.GetTextureCache(),
	                   std::span<PreparedBindings* const>(&flight_stage, 1), {});
	InputProfileDraw::Note(m_context.GetBufferCache(),
	                       std::span<PreparedBindings* const>(&flight_stage, 1));
	CpGaps::Phase(CpGaps::Cat::DispatchEmit);

	// nps5 nanite probes (nanProbe.h): identity log, after-draw and pre-dispatch image copies.
	bool nan_probe_post = false;
	if (NanProbe::Get().any) [[unlikely]] {
		NanProbeImpl::Poll(m_context);
		if (NanProbe::TickArm()) {
			auto& cache = m_context.GetTextureCache();
			if (NanProbe::IdHash(program.shader_hash)) {
				for (uint32_t i = 0; i < bindings.images.size(); i++) {
					if (NanProbe::TakeLine()) {
						NanProbeImpl::LogIdentity(
						    program.info.images[i].written ? "cs-w" : "cs-r", program.shader_hash,
						    i, cache, bindings.images[i].image_id, &bindings.images[i].desc);
					}
				}
			}
			auto& draw = NanProbe::Draw();
			if (draw.pending && !draw.done) {
				draw.done = true;
				std::fprintf(stderr,
				             "[nanprobe] after-draw probe of 0x%016" PRIx64
				             " at dispatch of CS 0x%016" PRIx64 "\n",
				             draw.hash, program.shader_hash);
				for (size_t i = 0; i < draw.index.size(); i++) {
					NanProbeImpl::Capture(m_context, buffer, ImageId {draw.index[i], draw.gen[i]},
					                      "afterdraw", draw.hash, static_cast<uint32_t>(i));
				}
				// sarosclay: the draw's sampled textures too (level 0), as "drawtex" (BC raw
				// blocks).
				for (size_t i = 0; i < draw.tex_index.size(); i++) {
					NanProbeImpl::Capture(m_context, buffer,
					                      ImageId {draw.tex_index[i], draw.tex_gen[i]}, "drawtex",
					                      draw.hash, static_cast<uint32_t>(i));
				}
			}
			static std::vector<uint64_t> cs_done_hashes;
			const auto&                  probe_hashes = NanProbe::Get().cs_hashes;
			if (std::find(probe_hashes.begin(), probe_hashes.end(), program.shader_hash) !=
			        probe_hashes.end() &&
			    std::find(cs_done_hashes.begin(), cs_done_hashes.end(), program.shader_hash) ==
			        cs_done_hashes.end()) {
				cs_done_hashes.push_back(program.shader_hash);
				nan_probe_post = true;
				for (uint32_t i = 0; i < bindings.images.size(); i++) {
					NanProbeImpl::Capture(m_context, buffer, bindings.images[i].image_id, "pre",
					                      program.shader_hash, i);
				}
			}
		}
	}
	PreparedBindings* descriptor_stage = &bindings;
	// Emission safe point (KYTY_CP_RECORDER, render.h): no native handle from the preparation above
	// is alive. Binding commits and the barrier requests below record state commands only (image
	// transitions and dependencies are batched); the dispatch goes through Sink(), which records
	// them first as one barrier, exactly as Handle() did.
	buffer.BeginEmission();
	CommitBindings(buffer, vk::PipelineBindPoint::eCompute, pipeline,
	               std::span {&descriptor_stage, 1u});
	NoteGpuArgsWriters(input_info.stage, bindings,
	                   static_cast<uint32_t>(m_context.GetGpu().GetFrameNum()),
	                   m_context.GetCommandScheduler().CurrentTick(), async_compute);
	bool has_storage_writes = bindings.shared_memory.buffer != nullptr ||
	                          HasShaderBufferWrites(input_info.stage) || program.info.bda_writes;
	has_storage_writes =
	    std::any_of(program.info.images.begin(), program.info.images.end(),
	                [](const auto& image) {
		                return image.written &&
		                       image.resource_class ==
		                           ShaderRecompiler::IR::ImageResourceClass::Storage;
	                }) ||
	    has_storage_writes;
	// KYTY_DISPATCH_OVERLAP (render.h): nothing happened since the previous dispatch, so the guest
	// did not order the two; its pending ShaderAccess request is dropped and this dispatch skips
	// its own hazard request. Emulated LDS (one device buffer) and BDA-write settles never overlap.
	const bool no_overlap      = bindings.shared_memory.buffer != nullptr || program.info.bda_writes;
	const bool overlap_enabled = DispatchOverlapEnabled();
	// nps5 ryindirect KYTY_INDIRECT_GPU_ARGS (indirectGpuArgs.h): no overlap with an open chain
	// this dispatch has a hazard with (a producer of indirect counts: init then atomics, atomics
	// then a reader), or when either access is not known exactly.
	static thread_local IndirectGpuArgs::OverlapChain overlap_chain;
	static thread_local CommandBuffer::DispatchAccess chain_access;
	const bool chain_gate = overlap_enabled && IndirectGpuArgs::Enabled();
	if (chain_gate) {
		CollectDispatchAccess(m_context.GetTextureCache(), input_info.stage, bindings,
		                      chain_access);
		if (overlap_chain.MustBreak(&buffer, chain_access.guest,
		                            chain_access.precise && !no_overlap)) {
			if (buffer.DispatchOverlapOpen()) {
				g_gpu_args_breaks.fetch_add(1, std::memory_order_relaxed);
			}
			buffer.BreakDispatchOverlap();
		}
	}
	const bool overlap = buffer.TakeDispatchOverlap(no_overlap, overlap_enabled);
	if (chain_gate) {
		overlap_chain.Note(&buffer, overlap, chain_access.guest,
		                   chain_access.precise && !no_overlap);
	}
	dispatch_prep.End();
	CountDispatchOverlap(overlap, overlap_enabled);
	// KYTY_GPU_HAZARD (render.h): no barrier against the chain when no range of this dispatch
	// overlaps a range the chain wrote (or reads one it writes).
	static thread_local CommandBuffer::DispatchAccess hazard_access;
	const bool                                        hazard_on   = GpuHazardMode() != 0;
	bool                                              hazard_skip = false;
	if (hazard_on) {
		CollectDispatchAccess(m_context.GetTextureCache(), input_info.stage, bindings,
		                      hazard_access);
		if (no_overlap) {
			hazard_access.precise = false; // emulated LDS, BDA-write settles
		}
		hazard_skip = buffer.DecideDispatchHazard(hazard_access, overlap && overlap_enabled);
	}
	// KYTY_PM4_BARRIERS=guest (render.h): the guest's own sync points order dispatches instead.
	const bool guest_barriers = GuestSyncBarriersEnabled() && !no_overlap;
	if (has_storage_writes && !(overlap && overlap_enabled) && !guest_barriers && !hazard_skip) {
		// A host fence used to serialize every dispatch. Preserve its read-before-write ordering
		// while allowing the queue to execute asynchronously.
		ShaderWriteHazardBarrier(buffer, vk::PipelineStageFlagBits::eComputeShader);
	}
	// memtrk: KYTY_CS_BIND_LOG=1 prints, once per compute shader, its grid and every image
	// (address, guest format, extent, r/w) and every written buffer (address, bytes): which pass
	// reads or writes which surface (SAROS: who reads the Nanite visibility buffer, who writes
	// scene depth).
	static const bool cs_bind_log = [] {
		const auto* value = std::getenv("KYTY_CS_BIND_LOG");
		return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
	}();
	if (cs_bind_log) {
		static std::mutex                   bind_mutex;
		static std::unordered_set<uint64_t> bind_logged;
		bool                                first = false;
		{
			std::scoped_lock lock(bind_mutex);
			first = bind_logged.insert(program.shader_hash).second;
		}
		if (first) {
			std::string line;
			char        part[160];
			for (uint32_t i = 0; i < program.info.images.size(); i++) {
				const auto& image = program.info.images[i];
				const auto  r = DecodeNativeDescriptor<ShaderTextureResource>(resources.images[i]);
				std::snprintf(part, sizeof(part), " img%u=0x%010" PRIx64 ":f%u:%ux%u:%s%s", i,
				              r.Base40(), static_cast<uint32_t>(r.Format()),
				              static_cast<uint32_t>(r.Width5()) + 1u,
				              static_cast<uint32_t>(r.Height5()) + 1u, image.read ? "r" : "",
				              image.written ? "w" : "");
				line += part;
				// saroscons: with KYTY_SAROS_HANDSHADERS set, also the view fields of each T#
				// (type, base array+depth, base level, max mip / last level) to tell which layer a
				// consumer reads.
				static const bool saros_view = [] {
					const auto* v = std::getenv("KYTY_SAROS_HANDSHADERS");
					return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
				}();
				if (saros_view) {
					std::snprintf(
					    part, sizeof(part), "{t%u a%u+%u l%u-%u}", static_cast<uint32_t>(r.Type()),
					    static_cast<uint32_t>(r.BaseArray5()), static_cast<uint32_t>(r.Depth()),
					    static_cast<uint32_t>(r.BaseLevel()),
					    static_cast<uint32_t>(image.r128 ? r.LastLevel() : r.MaxMip()));
					line += part;
				}
			}
			for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
				if (!program.info.buffers[i].written) continue;
				const auto r = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
				std::snprintf(part, sizeof(part), " wbuf%u=0x%010" PRIx64 "+0x%" PRIx64, i,
				              r.Base48(), static_cast<uint64_t>(r.GetSize()));
				line += part;
			}
			std::fprintf(stderr, "[memtrk] CS bind 0x%016" PRIx64 " grid %ux%ux%u mode 0x%x:%s\n",
			             program.shader_hash, thread_group_x, thread_group_y, thread_group_z, mode,
			             line.c_str());
		}
	}
	if (Config::GraphicsDebugDumpEnabled()) {
		const auto sampled_images = std::count_if(
		    program.info.images.begin(), program.info.images.end(), [](const auto& image) {
			    return image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled;
		    });
		const uint32_t frame_num = static_cast<uint32_t>(m_context.GetGpu().GetFrameNum());
		LOGF("GraphicsRenderDispatchDirect: frame=%u shader=0x%016" PRIx64
		     " hash=0x%016" PRIx64 " tick=%" PRIu64 " completed_tick=%" PRIu64
		     " groups=%ux%ux%u mode=0x%08" PRIx32 " local=%ux%ux%u "
		     "buffers=%zu textures=%zu sampled=%zu storage=%zu samplers=%zu push=%u\n",
		     frame_num, sh_ctx.GetCs().cs_regs.data_addr, program.shader_hash,
		     m_context.GetCommandScheduler().CurrentTick(),
		     m_context.GetCommandScheduler().GetMasterSemaphore().KnownGpuTick(),
		     thread_group_x, thread_group_y, thread_group_z, mode,
		     input_info.threads_num[0], input_info.threads_num[1],
		     input_info.threads_num[2], program.info.buffers.size(), program.info.images.size(),
		     sampled_images, program.info.images.size() - sampled_images,
		     program.info.samplers.size(),
		     program.bindings.UsesPushData()
		         ? static_cast<uint32_t>(sizeof(ShaderRecompiler::IR::PushData))
		         : 0u);
		for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
			const auto& buffer = program.info.buffers[i];
			const auto  r      = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
			LOGF("  CS buffer[%u]: source=%u usage=%s addr=0x%012" PRIx64
			     " stride=%u records=%u format=%u\n",
			     i, buffer.source, buffer.written ? "read-write" : "read-only", r.Base48(),
			     r.Stride(), r.NumRecords(), r.RawFormat());
		}
		for (uint32_t i = 0; i < program.info.images.size(); i++) {
			const auto& image = program.info.images[i];
			const auto  r     = DecodeNativeDescriptor<ShaderTextureResource>(resources.images[i]);
			LOGF("  CS texture[%u]: source=%u usage=%s sampled=%s addr=0x%010" PRIx64
			     " type=%u fmt=%u extent=%ux%u depth=%u levels=%u tile=%u\n",
			     i, image.source, image.written ? "read-write" : "read-only",
			     image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled
			         ? "true"
			         : "false",
			     r.Base40(), static_cast<uint32_t>(r.Type()), static_cast<uint32_t>(r.Format()),
			     static_cast<uint32_t>(r.Width5()) + 1u, static_cast<uint32_t>(r.Height5()) + 1u,
			     static_cast<uint32_t>(r.Depth()) + 1u,
			     r.Type() == Prospero::ImageType::kColor2DMsaa ||
			             r.Type() == Prospero::ImageType::kColor2DMsaaArray
			         ? 1u
			         : static_cast<uint32_t>(image.r128 ? r.LastLevel() : r.MaxMip()) + 1u,
			     static_cast<uint32_t>(r.TileMode()));
		}
		for (uint32_t i = 0; i < program.info.samplers.size(); i++) {
			const auto r = DecodeNativeDescriptor<ShaderSamplerResource>(
			    resources.samplers[program.info.samplers[i].snapshot_index]);
			LOGF("  CS sampler[%u]: source=%u clamp=%u/%u/%u filter=%u/%u/%u mip=%u "
			     "lod=%u-%u bias=%d\n",
			     i, program.info.samplers[i].source, static_cast<uint32_t>(r.ClampX()),
			     static_cast<uint32_t>(r.ClampY()), static_cast<uint32_t>(r.ClampZ()),
			     static_cast<uint32_t>(r.XyMagFilter()), static_cast<uint32_t>(r.XyMinFilter()),
			     static_cast<uint32_t>(r.ZFilter()), static_cast<uint32_t>(r.MipFilter()),
			     static_cast<uint32_t>(r.MinLod()), static_cast<uint32_t>(r.MaxLod()),
			     static_cast<int32_t>(r.LodBias()));
		}
	}
	{
		const uint32_t traced_groups[3] {thread_group_x, thread_group_y, thread_group_z};
		TraceDispatch(m_context, input_info, traced_groups, 0);
	}
	// KYTY_DUMP_CS_IMAGES: ordinary dispatches too (the bound images after the dispatch).
	const auto image_dump = PlanCsImageDump(input_info);
	{ // rtimage KYTY_RTIMAGE_PROBE=1 (diagnostic): dispatch shape of shaders with a formatted or
	  // written buffer, first 3 distinct shapes per shader.
		static const bool probe = [] {
			const char* value = std::getenv("KYTY_RTIMAGE_PROBE");
			return value != nullptr && value[0] == '1';
		}();
		if (probe) [[unlikely]] {
			bool any = false;
			for (const auto& resource: program.info.buffers) {
				any = any || resource.formatted || resource.written;
			}
			if (any) {
				static std::mutex                                          mutex;
				static std::unordered_map<uint64_t, std::set<std::string>> seen;
				auto                                                       text = fmt::format(
				    "groups={}x{}x{} threads={}x{}x{} mode={:#x} tdim={} fill={} nbuf={} nimg={}",
				    thread_group_x, thread_group_y, thread_group_z, input_info.threads_num[0],
				    input_info.threads_num[1], input_info.threads_num[2], mode,
				    input_info.dispatch_thread_dimensions ? 1 : 0,
				    static_cast<uint32_t>(input_info.stage.resources->uniform_fill.kind),
				    program.info.buffers.size(), program.info.images.size());
				for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
					const auto d = DecodeNativeDescriptor<ShaderBufferResource>(
					    input_info.stage.resources->buffers[i]);
					text += fmt::format(
					    " b{}[{}{}{} f{} s{} n{}]", i, program.info.buffers[i].read ? "R" : "",
					    program.info.buffers[i].written ? "W" : "",
					    program.info.buffers[i].formatted ? "F" : "",
					    static_cast<uint32_t>(d.Format()), d.Stride(), d.NumRecords());
				}
				std::scoped_lock lock {mutex};
				auto&            shapes = seen[program.shader_hash];
				if (shapes.size() < 3 && shapes.insert(text).second) {
					std::fprintf(stderr, "[rtimage] dispatch sh=%016" PRIx64 " %s\n",
					             program.shader_hash, text.c_str());
				}
			}
		}
	}
	buffer.BindPipeline(vk::PipelineBindPoint::eCompute, pipeline.pipeline);
	// Vulkan debug labels (--rd / KYTY_TRACE_VK_LABELS): the dispatch's shader and game pass.
	const bool dispatch_label = PassCensus::LabelsEnabled();
	if (dispatch_label) {
		char text[256];
		PassCensus::LabelText(text, sizeof(text), 'c', program.shader_hash, 0);
		buffer.Sink().insertDebugLabel(text);
	}
	constexpr uint32_t DispatchInitiatorOrderedAppendEnable = 1u << 3u;
	const uint64_t     group_threads = uint64_t {std::max(input_info.threads_num[0], 1u)} *
	                               std::max(input_info.threads_num[1], 1u) *
	                               std::max(input_info.threads_num[2], 1u);
	if (OrderedAppendSplitEnabled() && (mode & DispatchInitiatorOrderedAppendEnable) != 0 &&
	    (ShaderRecompiler::IR::FindBinding(program.bindings, ShaderRecompiler::IR::DescriptorBindingKind::Gds) != nullptr) && group_threads <= input_info.wave_size && !input_info.lds_storage) {
		static std::atomic_bool logged = false;
		if (!logged.exchange(true, std::memory_order_relaxed)) {
			std::printf("KYTY_ORDERED_APPEND: shader 0x%016" PRIx64
			            " runs %ux%ux%u ordered-append workgroups one by one\n",
			            program.shader_hash, thread_group_x, thread_group_y, thread_group_z);
			std::fflush(stdout);
		}
		for (uint32_t z = 0; z < thread_group_z; ++z) {
			for (uint32_t y = 0; y < thread_group_y; ++y) {
				for (uint32_t x = 0; x < thread_group_x; ++x) {
					if ((x | y | z) != 0u) {
						ShaderAccessBarrier(buffer, vk::PipelineStageFlagBits::eComputeShader);
					}
					buffer.Sink().dispatchBase(x, y, z, 1, 1, 1);
				}
			}
		}
	} else {
		// nps5 memtrk: KYTY_CS_MAX_GROUPS=<hex hash>:<n>[,<hex hash>:<n>...] (opt-in, SAROS). A
		// persistent-threads kernel (UE5 culling: workgroups pull work through a global atomic and
		// spin on flags other workgroups publish) assumes all its workgroups run at once; on Metal
		// workgroups that are not yet resident never publish, and the resident ones spin to the
		// loop cap. The listed programs' 1D grids are capped at n workgroups (enough to be
		// co-resident). The first dispatch of each listed program is logged with its grid.
		struct CsLimit {
			uint64_t hash;
			uint32_t groups;
		};
		static const std::vector<CsLimit> limits = [] {
			std::vector<CsLimit> list;
			const char*          v = std::getenv("KYTY_CS_MAX_GROUPS");
			while (v != nullptr && *v != '\0') {
				char*          end  = nullptr;
				const uint64_t hash = std::strtoull(v, &end, 16);
				if (end == nullptr || *end != ':') break;
				const auto n = static_cast<uint32_t>(std::strtoul(end + 1, &end, 10));
				list.push_back({hash, n});
				v = (end != nullptr && *end == ',') ? end + 1 : nullptr;
			}
			return list;
		}();
		uint32_t gx = thread_group_x;
		for (const auto& limit: limits) {
			if (limit.hash == program.shader_hash) {
				static std::mutex                   mutex;
				static std::unordered_set<uint64_t> logged;
				bool                                first = false;
				{
					std::scoped_lock lock(mutex);
					first = logged.insert(program.shader_hash).second;
				}
				if (first) {
					std::fprintf(stderr,
					             "[memtrk] KYTY_CS_MAX_GROUPS: CS 0x%016" PRIx64
					             " grid %ux%ux%u (group %llu threads)%s%u\n",
					             program.shader_hash, thread_group_x, thread_group_y,
					             thread_group_z, static_cast<unsigned long long>(group_threads),
					             thread_group_y == 1 && thread_group_z == 1
					                 ? " -> x capped at "
					                 : ", not 1D: left at x=",
					             thread_group_y == 1 && thread_group_z == 1
					                 ? std::min(thread_group_x, limit.groups)
					                 : thread_group_x);
				}
				if (thread_group_y == 1 && thread_group_z == 1 && limit.groups != 0) {
					gx = std::min(gx, limit.groups);
				}
			}
		}
		if (CsVerifyHash() != 0 && program.shader_hash == CsVerifyHash()) [[unlikely]] {
			CsVerifyDispatch(m_context, buffer, input_info,
			                 thread_group_x * thread_group_y * thread_group_z);
		}
		if (LiveProbe::Hash() != 0 && program.shader_hash == LiveProbe::Hash()) [[unlikely]] {
			LiveProbe::Dispatch(m_context, buffer, input_info);
		}
		if (static_cast<uint64_t>(gx) * thread_group_y * thread_group_z > 4194304u) [[unlikely]] {
			// nps5 memtrk: name the program behind KK's dispatch-clamp line (SAROS: 66977792x1x1
			// since r55).
			static std::mutex                   clamp_mutex;
			static std::unordered_set<uint64_t> clamp_logged;
			bool                                first = false;
			{
				std::scoped_lock lock(clamp_mutex);
				first = clamp_logged.insert(program.shader_hash).second;
			}
			if (first) {
				std::fprintf(stderr,
				             "[memtrk] oversized direct dispatch: CS 0x%016" PRIx64
				             " grid %ux%ux%u (group %llu threads, mode 0x%x, "
				             "async %d)\n",
				             program.shader_hash, gx, thread_group_y, thread_group_z,
				             static_cast<unsigned long long>(group_threads), mode,
				             async_compute ? 1 : 0);
			}
		}
		buffer.Sink().dispatch(gx, thread_group_y, thread_group_z);
		m_context.GetBufferCache().FlagReadbackAfterDispatch(program.shader_hash, gx,
		                                                     thread_group_y, thread_group_z);
	}
	if (hazard_on) {
		buffer.NoteHazardDispatch(hazard_access);
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::Dispatches);
	if (auto& cache = m_context.GetTextureCache(); cache.HasStencilStorageShadows()) {
		cache.FlushStencilStorageShadows(); // KYTY_STENCIL_STORAGE_SHADOW
	}
	if (!image_dump.items.empty()) {
		ShaderAccessBarrier(buffer, vk::PipelineStageFlagBits::eComputeShader);
		RunCsImageDump(m_context, image_dump);
	}
	PassDumpNoteDispatch(input_info); // KYTY_PASS_DUMP
	if (CsDumpFullListed(input_info)) [[unlikely]] { // nps5 rynan KYTY_CS_DUMP_FULL
		ShaderAccessBarrier(buffer, vk::PipelineStageFlagBits::eComputeShader);
		CsDumpFull(m_context, input_info);
	}
	if (const auto op = NanScanTake(m_context.GetGpu().GetFrameNum()); op != 0) {
		ShaderAccessBarrier(buffer, vk::PipelineStageFlagBits::eComputeShader);
		const auto frame = m_context.GetGpu().GetFrameNum();
		for (uint32_t i = 0;
		     i < program.info.images.size() && i < input_info.stage.resources->images.size(); i++) {
			const auto r = DecodeNativeDescriptor<ShaderTextureResource>(
			    input_info.stage.resources->images[i]);
			if (r.Base40() == 0) continue;
			(void)m_context.GetTextureCache().DebugNanScan(
			    r.Base40(), static_cast<uint32_t>(r.Width5()) + 1u,
			    static_cast<uint32_t>(r.Height5()) + 1u,
			    fmt::format("f{} op {} CS 0x{:016x} groups {}x{}x{} image {} {}", frame, op,
			                program.shader_hash, thread_group_x, thread_group_y, thread_group_z, i,
			                program.info.images[i].written ? "written" : "read"));
		}
	}

	// The removed host fence also ordered read-only dispatches before later writers.
	if (!guest_barriers) {
		ShaderAccessBarrier(buffer, vk::PipelineStageFlagBits::eComputeShader);
	}
	buffer.NoteGuestDispatch(no_overlap);
	ProducerBarrierAfter(m_context, buffer, input_info.stage, bindings);
	RyProbe::After(m_context, buffer, input_info.stage, bindings, async_compute);
	if (copy_verify_kernel) [[unlikely]] {
		// rtimage KYTY_COMPUTE_IMAGE_COPY=verify-kernel: the guest shader ran; the destination
		// range must now hold the source range's bytes.
		static std::atomic<uint32_t> ordinal {0};
		const auto                   n = ordinal.fetch_add(1, std::memory_order_relaxed);
		if ((n < 64 || n % 16 == 0) && bindings.buffers.size() == 2) {
			const auto& layout = program.bindings;
			const auto  start  = [&](uint32_t slot) {
				const auto dword = layout.memory_offset_dword + slot / 4u;
				return bindings.buffers[slot].offset +
				       ((bindings.shader_data[dword] >> ((slot % 4u) * 8u)) & 0xffu);
			};
			m_context.GetTextureCache().VerifyBufferRanges(
			    "imgcopy-kernel", copy_destination, bindings.buffers[copy_slots[0]].buffer,
			    start(copy_slots[0]), bindings.buffers[copy_slots[1]].buffer, start(copy_slots[1]),
			    copy_size);
		}
	}
	if (nan_probe_post) [[unlikely]] {
		for (uint32_t i = 0; i < bindings.images.size(); i++) {
			if (program.info.images[i].written) {
				NanProbeImpl::Capture(m_context, buffer, bindings.images[i].image_id, "post",
				                      program.shader_hash, i);
			}
		}
	}
	if (program.info.bda_writes) {
		// nps5 ryfence KYTY_BDA_FENCE: the record-time context of the certificate (a partitioned
		// dispatch's workgroup ids are not the whole grid: no dispatch size then).
		const auto fence_context =
		    BdaFenceContextOf(m_context.GetBufferCache(), input_info,
		                      {thread_group_x, thread_group_y, thread_group_z}, step == nullptr);
		m_context.GetBufferCache().SettleBdaWrites(program.shader_hash, &program.info.bda_fence,
		                                           fence_context ? &*fence_context : nullptr);
	}
	if (peek) DispatchPeek(m_context, buffer, input_info, 1);
	// A proven uniform buffer fill leaves a known value (e.g. DCC fast-clear codes). Recording
	// it lets consumers skip reading the range back while nothing else writes it.
	{
		ShaderBufferResource known_descriptor;
		uint32_t             known_value = 0;
		uint64_t             known_size  = 0;
		const auto groups_x = use_thread_dimensions ? input_info.dispatch_threads_num[0]
		                                           : thread_group_x;
		if (ResolveComputeBufferFill(input_info, groups_x,
		                             use_thread_dimensions ? input_info.dispatch_threads_num[1]
		                                                   : thread_group_y,
		                             use_thread_dimensions ? input_info.dispatch_threads_num[2]
		                                                   : thread_group_z,
		                             mode, known_descriptor, known_value, known_size)) {
			m_context.GetBufferCache().RecordKnownFill(known_descriptor.Base48(), known_size,
			                                           known_value);
			// nps5 layerclr KYTY_CMASK_FILL_CLEAR: the fills of registered colour CMASK ranges
			// (first 32 distinct base/word pairs).
			if (CmaskFillClearEnabled() &&
			    m_context.GetTextureCache().IsColorMeta(known_descriptor.Base48())) [[unlikely]] {
				static std::mutex                   mutex;
				static std::unordered_set<uint64_t> seen;
				bool                                print = false;
				{
					std::scoped_lock lock(mutex);
					print = seen.size() < 32 &&
					        seen.insert(known_descriptor.Base48() ^ (uint64_t {known_value} << 40u))
					            .second;
				}
				if (print) {
					std::fprintf(stderr,
					             "[layerclr] CS %016" PRIx64 " filled colour CMASK 0x%" PRIx64
					             "+0x%" PRIx64 " with 0x%08x (frame %d)\n",
					             program.shader_hash, known_descriptor.Base48(), known_size,
					             known_value, static_cast<int>(m_context.GetGpu().GetFrameNum()));
				}
			}
		}
	}
	// Observe only dispatches that actually reached the native path. This reuses the
	// already materialized descriptor/value proof and performs no guest-memory reads.
	if (Profiler::DetailedEnabled() && tracy::ProfilerAvailable() && TracyIsConnected) {
		ShaderBufferResource fill_descriptor;
		uint32_t fill_value = 0;
		uint64_t fill_size = 0;
		const auto groups_x = use_thread_dimensions ? input_info.dispatch_threads_num[0]
		                                           : thread_group_x;
		const auto groups_y = use_thread_dimensions ? input_info.dispatch_threads_num[1]
		                                           : thread_group_y;
		const auto groups_z = use_thread_dimensions ? input_info.dispatch_threads_num[2]
		                                           : thread_group_z;
		if (ResolveComputeBufferFill(input_info, groups_x, groups_y, groups_z, mode,
		                             fill_descriptor, fill_value, fill_size)) {
			KYTY_PROFILER_DETAIL_BLOCK("Compute::UniformFillEligible");
			static std::atomic<uint32_t> fill_count {0};
			constexpr uint32_t MaxFillMessages = 4096;
			const auto ordinal = fill_count.fetch_add(1, std::memory_order_relaxed);
			if (ordinal < MaxFillMessages) {
				char text[512];
				const uint32_t byte = fill_value & 0xffu;
				const auto written = std::snprintf(
				    text, sizeof(text),
				    "COMPUTE_UNIFORM_FILL id=%u shader=0x%" PRIx64 " address=0x%" PRIx64
				    " bytes=%" PRIu64 " value=0x%08x byte_uniform=%u tick=%" PRIu64,
				    ordinal + 1u, program.shader_hash, fill_descriptor.Base48(), fill_size,
				    fill_value, fill_value == byte * 0x01010101u ? 1u : 0u,
				    m_context.GetCommandScheduler().CurrentTick());
				if (written > 0 && static_cast<size_t>(written) < sizeof(text)) {
					TracyMessageS(text, static_cast<size_t>(written), 0);
				}
			} else if (ordinal == MaxFillMessages) {
				TracyMessageLS("COMPUTE_UNIFORM_FILL_LIMIT messages=4096", 0);
			}
		}
	}
	// nps5 KYTY_METALFX (metalfx.h): a compute pass that scales the scene to the output size.
	if (MetalFx::Requested() && !MetalFx::ComputeReplace(program.shader_hash)) [[unlikely]] {
		TryMetalFxCompute(buffer, bindings);
	}
	ResetBindings();
}

// nps5 nanite: KYTY_INDIRECT_LOG=1 prints, once per compute shader dispatched indirectly, its
// images (address, guest format, extent, r/w), shader address, argument address and the arguments
// as guest memory holds them (and whether a GPU write to them is pending); and the first 64
// indirect dispatches KYTY_SKIP_EMPTY_INDIRECT drops. SAROS: who writes the G-buffer for Nanite
// pixels.
static bool IndirectLogEnabled() {
	static const bool enabled = [] {
		const auto* value = std::getenv("KYTY_INDIRECT_LOG");
		return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
	}();
	return enabled;
}

void RenderExecutor::DispatchIndirect(uint64_t submit_id, CommandBuffer& buffer,
                                      uint64_t args_addr, uint32_t mode, bool async_compute) {
	std::shared_ptr<const void> run;
	DispatchIndirectOne(submit_id, buffer, args_addr, mode, async_compute, nullptr, &run);
	if (run != nullptr) {
		DispatchPartitions(buffer, run, [&](const PartitionStep& step) {
			DispatchIndirectOne(submit_id, buffer, args_addr, mode, async_compute, &step, nullptr);
		});
	}
}

void RenderExecutor::DispatchIndirectOne(uint64_t submit_id, CommandBuffer& buffer,
                                         uint64_t args_addr, uint32_t mode, bool async_compute,
                                         const PartitionStep*         step,
                                         std::shared_ptr<const void>* partition_run) {
	KYTY_GPU_OP_SITE("dispatch.indirect");
	const WatchRange::CpReadSiteScope site_scope("dispatch"); // KYTY_CP_FAULT_WRITERS
	g_overlap_indirect.fetch_add(1, std::memory_order_relaxed);
	const CpGaps::Scope gap(CpGaps::Cat::DispatchOp);
	EXIT_IF(buffer.IsInvalid() || args_addr == 0 || (args_addr & 3u) != 0);
	// KYTY_INDIRECT_THREADS_GPU: the arguments are thread counts (the command processor sends these
	// here only with the switch on).
	const bool thread_counts = (mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0;
	m_context.GetCommandScheduler().PopReadyOperations();
	buffer.SetDebugInfo(static_cast<uint32_t>(CommandBufferDebugOp::DispatchIndirect), submit_id,
	                    static_cast<uint32_t>(args_addr), static_cast<uint32_t>(args_addr >> 32u),
	                    0, mode, buffer.GetShaders().GetCs().cs_regs.data_addr);
	RenderLockGuard lock(m_context.GetMutex());
	// KYTY_DRAW_RUN: a dispatch ends the run of the draws before it (drawPrep/drawRun.h).
	BeginDrawRun();
	if (PassDump::Before(m_context)) { // KYTY_PASS_DUMP: the previous pass segment's outputs
		buffer.EndRendering();
		PassDump::Flush(m_context);
	}
	const auto& cs_regs = buffer.GetShaders().GetCs();
	if (cs_regs.cs_regs.data_addr == 0) {
		NaniteShadeStats::NoteIndirect(args_addr, NaniteShadeStats::Outcome::NoShader, 0);
		return;
	}
	ShaderComputeInputInfo input_info {};
	input_info.async_compute                = async_compute;
	input_info.dispatch_thread_dimensions   = thread_counts;
	input_info.dispatch_dimensions_indirect = thread_counts;
	CpGaps::Phase(CpGaps::Cat::DispatchProgram);
	ShaderProgram compute_program;
	// KYTY_DRAW_PREP_DISPATCH (drawPrep.h): as in DispatchDirect, from no workgroup counts.
	auto* const prepared = std::exchange(m_prepared_dispatch, nullptr);
	// nps5 ryindirect KYTY_INDIRECT_GPU_ARGS: the record's block joins the producer-barrier and
	// upload-keep registry (gpuTouchedPages.h ArgsBlocks).
	if (IndirectGpuArgs::Enabled()) {
		(void)GpuTouched::g_args_blocks.Register(args_addr);
	}
	// KYTY_SKIP_EMPTY_INDIRECT (live, default on; upstream be5915c24): arguments no GPU write is
	// pending for, read from guest memory, with a zero group count: the dispatch does nothing.
	if (g_skip_empty_indirect.Get() != 0) {
		vk::DispatchIndirectCommand args {};
		const auto                  source = IndirectArgsSource(m_context, args_addr, sizeof(args));
		const bool read = source == IndirectGpuArgs::Source::Backing &&
		                  LibKernel::Memory::TryReadBacking(args_addr, &args, sizeof(args));
		if (IndirectGpuArgs::SkipEmpty(source, read, args.x, args.y, args.z)) {
			g_overlap_empty_indirect.fetch_add(1, std::memory_order_relaxed);
			SkipEmptyLog::NoteSkip(cs_regs.cs_regs.data_addr, args_addr);
			if (IndirectLogEnabled()) [[unlikely]] {
				static std::atomic<uint32_t> skips {0};
				if (skips.fetch_add(1, std::memory_order_relaxed) < 64) {
					std::fprintf(stderr,
					             "[nanite] CS-ind skip empty: shader va 0x%010" PRIx64
					             " args 0x%010" PRIx64 " = %ux%ux%u\n",
					             cs_regs.cs_regs.data_addr, args_addr, args.x, args.y, args.z);
				}
			}
			NaniteShadeStats::NoteIndirect(args_addr, NaniteShadeStats::Outcome::SkipEmpty, 0);
			return;
		}
	}
	if (step != nullptr) {
		PipelineCache::SelectCallSplitCode(step->code);
	}
	if (step == nullptr && prepared != nullptr && !async_compute && !thread_counts &&
	    DrawPrep::ValidateDispatch(*prepared, input_info)) {
		if (DrawPrep::VerifyMode() != 0) {
			auto serial_prep = std::make_unique<PipelineCache::StagePrep>();
			auto serial_info = input_info;
			const auto serial_program = m_context.GetPipelineCache().GetComputeProgram(
			    cs_regs, buffer.GetRegisters().GetShaderRegisters(), serial_info, *serial_prep);
			(void)DrawPrep::VerifyDispatch(*prepared, serial_program, serial_info, *serial_prep);
		}
		PipelineCache::DropCallRuns(); // as in DispatchDirect
		std::swap(m_compute_prep, prepared->compute_prep);
		input_info                 = prepared->compute_info;
		input_info.stage.resources = &m_compute_prep.resources;
		compute_program            = prepared->compute_program;
	} else {
		// KYTY_WORKGROUP_IMAGES: images enumerated per workgroup need the dispatch's counts. Read
		// them from guest memory when no GPU write of them is pending; when one is (or they were
		// not read), and the program asked for them, synchronize the arguments and retry once.
		const bool workgroup_images = ShaderRecompiler::GetCodegenOptions().workgroup_images;
		// synced: right after SynchronizeGpuBackingForRead (the backing holds the GPU's bytes).
		const auto read_counts = [&](bool synced) {
			vk::DispatchIndirectCommand args {};
			const bool                  from_backing =
			    synced ? IndirectArgsCleanForBackingRead(m_context, args_addr, sizeof(args))
			           : IndirectArgsSource(m_context, args_addr, sizeof(args)) ==
			                 IndirectGpuArgs::Source::Backing;
			if (!from_backing ||
			    !LibKernel::Memory::TryReadBacking(args_addr, &args, sizeof(args))) {
				return false;
			}
			input_info.workgroup_counts[0] = args.x;
			input_info.workgroup_counts[1] = args.y;
			input_info.workgroup_counts[2] = args.z;
			if (thread_counts) {
				const uint32_t local[3] = {cs_regs.cs_regs.num_thread_x,
				                           cs_regs.cs_regs.num_thread_y,
				                           cs_regs.cs_regs.num_thread_z};
				for (uint32_t i = 0; i < 3u; i++) {
					const auto threads = input_info.workgroup_counts[i];
					input_info.workgroup_counts[i] =
					    threads == 0 ? 0u : (threads - 1u) / std::max(local[i], 1u) + 1u;
				}
			}
			return true;
		};
		bool counts_read = false;
		if (workgroup_images) {
			counts_read = read_counts(false);
			(void)ShaderRecompiler::IR::TakeWorkgroupCountsMissing();
		}
		compute_program = m_context.GetPipelineCache().GetComputeProgram(
		    cs_regs, buffer.GetRegisters().GetShaderRegisters(), input_info, m_compute_prep);
		if (workgroup_images && !compute_program &&
		    ShaderRecompiler::IR::TakeWorkgroupCountsMissing() && !counts_read &&
		    m_context.SynchronizeGpuBackingForRead(args_addr,
		                                           sizeof(vk::DispatchIndirectCommand)) &&
		    read_counts(true)) {
			static std::atomic<uint32_t> logged {0};
			if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
				Log::WriteToConsoleAndLog(fmt::format(
				    "KYTY_WORKGROUP_IMAGES: indirect dispatch of CS 0x{:x}: GPU-written arguments "
				    "{}x{}x{} read back for its workgroup images\n",
				    cs_regs.cs_regs.data_addr, input_info.workgroup_counts[0],
				    input_info.workgroup_counts[1], input_info.workgroup_counts[2]));
			}
			// Zero groups: nothing to run (the program stays empty and the dispatch is dropped).
			if (std::ranges::find(input_info.workgroup_counts, 0u) ==
			    std::end(input_info.workgroup_counts)) {
				compute_program = m_context.GetPipelineCache().GetComputeProgram(
				    cs_regs, buffer.GetRegisters().GetShaderRegisters(), input_info,
				    m_compute_prep);
			}
		}
	}
	if (step != nullptr) {
		PipelineCache::SelectCallSplitCode(nullptr);
	}
	if (input_info.stage.program != nullptr) {
		SkipEmptyLog::NoteRun(cs_regs.cs_regs.data_addr, input_info.stage.program->shader_hash,
		                      args_addr);
	}
	if (partition_run != nullptr) {
		if (auto run = PipelineCache::TakePartitionRun(); run != nullptr) {
			*partition_run = std::move(run);
			ResetBindings();
			return;
		}
	}
	CpGaps::Phase(CpGaps::Cat::DispatchPipeline);
	if (WatchReadEnabled() && compute_program) {
		WatchReadOnDispatch(
		    input_info.stage.program->shader_hash,
		    std::span<const uint32_t>(
		        cs_regs.cs_user_sgpr.value,
		        std::min<uint32_t>(cs_regs.cs_user_sgpr.count, HW::UserSgprInfo::SGPRS_MAX)),
		    static_cast<int>(m_context.GetGpu().GetFrameNum()));
	}
	if (!compute_program) {
		if (BundleLogEnabled()) [[unlikely]] {
			BundleLogNoProgram("indirect", cs_regs, m_context.GetBufferCache(), 0, 0, 0, args_addr);
		}
		// sarosbundle: this return was silent (the "CS dropped" prints live in DispatchDirect
		// only).
		if (IndirectLogEnabled()) [[unlikely]] {
			static std::mutex                   drop_mutex;
			static std::unordered_set<uint64_t> drop_logged;
			const uint64_t                      va         = cs_regs.cs_regs.data_addr;
			bool                                first_drop = false;
			{
				std::scoped_lock drop_lock(drop_mutex);
				first_drop = drop_logged.insert(va).second;
			}
			if (first_drop) {
				std::fprintf(
				    stderr, "[nanite] CS dropped (%s): no program for shader va 0x%010" PRIx64 "\n",
				    "indirect-dispatch", va);
			}
		}
		NaniteShadeStats::NoteIndirect(args_addr, NaniteShadeStats::Outcome::NoProgram, 0);
		// Temporary until RT is implemented.
		DropProgramless(m_context.GetPipelineCache());
		return;
	}
	if (PipelineCache::TakeCallSplitRun() != nullptr) {
		// KYTY_SHADER_CALLS_SPLIT: an indirect dispatch's wave count is GPU data; not split yet.
		static std::atomic_flag logged = ATOMIC_FLAG_INIT;
		if (!logged.test_and_set()) {
			Log::WriteToConsoleAndLog(
			    "KYTY_SHADER_CALLS_SPLIT: indirect dispatches of split kernels are skipped.\n");
		}
		ResetBindings();
		return;
	}
	if (MetalFx::CsKnockoutEnabled() && MetalFx::CsKnockout(input_info.stage.program->shader_hash))
	    [[unlikely]] {
		ResetBindings();
		return;
	}
	buffer.EndRendering();
	if (!CsSkipFills().empty() && RunCsSkipFill(input_info, buffer)) [[unlikely]] {
		ResetBindings(); // nps5 rycs KYTY_CS_SKIP_FILL (indirect too)
		return;
	}
	if (!CsInputFills().empty()) [[unlikely]] {
		RunCsInputFill(input_info, buffer); // nps5 rylight8 KYTY_CS_INPUT_FILL (indirect too)
	}
	if (CsFillUnlessWritten().Enabled())
	    [[unlikely]] { // nps5 ryfog KYTY_CS_INPUT_FILL_UNLESS_WRITTEN
		CsNoteImageWrites(input_info, m_context.GetGpu().GetFrameNum());
	}
	const bool rt_kernel    = input_info.stage.program->info.uses_bvh;
	const bool rt_load_hold = RtLoadHold(rt_kernel);
	auto*      pipeline_or_null =
	    rt_kernel && (RtBudgetHold(m_context) || rt_load_hold)
	        ? nullptr
	        : m_context.GetPipelineCache().TryGetComputePipeline(input_info, compute_program);
	// The pipeline is ready and no hold applies: the probe gate has the last word (rtSession.h).
	if (pipeline_or_null != nullptr && rt_kernel && RtProbeHold(m_context)) {
		pipeline_or_null = nullptr;
	}
	if (pipeline_or_null == nullptr) {
		NaniteShadeStats::NoteIndirect(args_addr, NaniteShadeStats::Outcome::NotReady, 0);
		ResetBindings();
		return;
	}
	auto& pipeline = *pipeline_or_null;
	const bool peek     = DispatchPeekWanted(input_info);
	if (peek) DispatchPeek(m_context, buffer, input_info, 0);
	auto& bindings = m_compute_bindings;
	CpGaps::Phase(CpGaps::Cat::DispatchBind);
	BufferCache::SetWatchProgram(
	    input_info.stage.program != nullptr ? input_info.stage.program->shader_hash : 0,
	    input_info.async_compute ? 1 : 0);
	PrepareBindings(input_info.stage, bindings);
	if (step != nullptr) {
		// KYTY_CALL_PARTITIONS: the first steps, to see that the parameters reach the program.
		static std::atomic<uint32_t> logged {0};
		if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
			Log::WriteToConsoleAndLog(
			    fmt::format("KYTY_CALL_PARTITIONS: step of CS 0x{:016x}: call-state dword {}, "
			                "report 0x{:x}, target 0x{:x}, bvh {}\n",
			                input_info.stage.program->shader_hash,
			                input_info.stage.program->bindings.call_state_dword, step->report,
			                step->target, input_info.stage.program->info.uses_bvh ? 1 : 0));
		}
	}
	if (step != nullptr && input_info.stage.program->bindings.call_state_dword !=
	                           ShaderRecompiler::IR::PushData::NoStart) {
		const auto     dword = input_info.stage.program->bindings.call_state_dword;
		const uint32_t params[ShaderRecompiler::IR::BindingLayout::CallStateDwords] = {
		    static_cast<uint32_t>(step->report),
		    static_cast<uint32_t>(step->report >> 32u),
		    static_cast<uint32_t>(step->target),
		    static_cast<uint32_t>(step->target >> 32u),
		    0u,
		    0u,
		    0u};
		std::copy(std::begin(params), std::end(params), bindings.shader_data.begin() + dword);
	}
	// GPU-produced dispatch arguments: workgroup ids stay unbounded for write-range proofs.
	bindings.has_dispatch_groups = false;
	// KYTY_WRITE_RANGE_GATHER: arguments the dispatch takes from guest memory (clean now) give the
	// gather evaluation its workgroup counts; GPU-produced ones leave it unknown (whole binding).
	bindings.has_gather_groups = false;
	if (WriteRangeGatherOn() && !thread_counts) {
		vk::DispatchIndirectCommand args {};
		if (IndirectArgsSource(m_context, args_addr, sizeof(args)) ==
		        IndirectGpuArgs::Source::Backing &&
		    LibKernel::Memory::TryReadBacking(args_addr, &args, sizeof(args))) {
			bindings.gather_groups     = {args.x, args.y, args.z};
			bindings.has_gather_groups = true;
		}
	}
	if (input_info.stage.program->info.uses_dma) {
		PrefaultDmaPointers(m_context.GetBufferCache(), input_info.stage);
	}
	if (input_info.stage.program->info.bda_writes) {
		m_context.GetBufferCache().SnapshotBdaMergePages(
		    input_info.stage.program->shader_hash); // KYTY_BDA_CPU_MERGE
	}
	// The writer of the bindings FindBuffers obtains is this dispatch (KYTY_WATCH_RANGE / WRITERS).
	WatchRange::SetCurrentOp("CS", input_info.stage.program->shader_hash);
	WatchRange::SetCurrentOpDetail(
	    static_cast<uint32_t>(m_context.GetGpu().GetFrameNum()),
	    input_info.stage.resources->user_data.data(),
	    static_cast<uint32_t>(input_info.stage.resources->user_data.size()), 0xffffffffu,
	    0xffffffffu, 0xffffffffu);
	BackAddressBases(m_context, input_info.stage);
	FindBuffers(bindings);
	if (MetalFx::FindWide()) [[unlikely]] {
		MetalFx::FindLog("dispatch", bindings, m_context.GetTextureCache(), ImageId {}, 0);
	}
	// mfxlayer KYTY_METALFX_UE (metalfx.h, default off): UE's FSR3 upscaler slot.
	if (MetalFx::UeEnabled()) [[unlikely]] {
		if (const int ue =
		        MetalFx::UeDispatch(buffer, bindings, m_context.GetTextureCache(), &m_context);
		    ue != 0) {
			if (ue == 2) {
				auto& ue_cache = m_context.GetTextureCache();
				ue_cache.CommitGpuWrite(ue_cache.GetImage(MetalFx::UeOutput()));
				if (const ImageId second = MetalFx::UeSecondOutput(); second) {
					ue_cache.CommitGpuWrite(ue_cache.GetImage(second));
				}
			}
			ResetBindings();
			return;
		}
	}
	// mfxlayer KYTY_METALFX_COMPUTE_REPLACE (metalfx.h, default off): MetalFX instead of the
	// dispatch.
	if (MetalFx::Requested() && MetalFx::ComputeReplace(input_info.stage.program->shader_hash))
	    [[unlikely]] {
		if (TryMetalFxCompute(buffer, bindings)) {
			ResetBindings();
			return;
		}
	}
	if (MetalFx::ResAuditEnabled()) [[unlikely]] {
		MetalFx::ResAudit("dispatch-indirect", bindings, m_context.GetTextureCache(), ImageId {}, 0,
		                  nullptr, nullptr, cs_regs.cs_regs.data_addr);
	}
	CpGaps::Phase(CpGaps::Cat::DispatchBda);
	const auto& program = *input_info.stage.program;
	PassCensus::Exec('c', program.shader_hash, 1);
	WatchRange::SetCurrentOp("CS", program.shader_hash);
	WatchRange::NoteDispatch(program.shader_hash, async_compute, 0, 0, 0, true);
	if (program.info.uses_dma) {
		NoteBdaUser("dispatch", static_cast<uint32_t>(program.stage), program.shader_hash,
		            program.info.bda_writes, 0, 0);
		// KYTY_BDA_REACH: the dispatch's reach (workgroup ids bounded by a direct dispatch's size).
		const RenderContext::BdaReachStage reach {.runtime          = &input_info.stage,
		                                          .bindless_patches = bindings.bindless_patches,
		                                          .groups           = bindings.dispatch_groups,
		                                          .has_groups       = bindings.has_dispatch_groups};
		// KYTY_RT_HW: the guest TLAS needs cached buffers before the pass maps the page table.
		if (program.info.ray_query_sites != 0) {
			PrefaultNativeRayTracing(m_context.GetBufferCache(), program.info,
			                         input_info.stage.resources->user_data);
		}
		m_context.PrepareBda(std::span<const RenderContext::BdaReachStage>(&reach, 1));
	}
	// KYTY_RT_HW: the host acceleration structures of the program's guest TLAS.
	if (program.info.ray_query_sites != 0) {
		PrepareNativeRayTracingDispatch(
		    m_context.GetNativeRayTracing(), buffer.Handle(), program.info,
		    input_info.stage.resources->user_data, m_context.GetGpu().GetFrameNum(),
		    [this](uint64_t address, uint64_t size) { return m_context.IsMapped(address, size); });
	}
	if (program.info.uses_bvh) {
		Profiler::CountFrameEvent(Profiler::FrameEvent::RtStubDispatches);
	}
	if (program.info.bda_writes) {
		// KYTY_BDA_WRITES: settled synchronously right after the dispatch below. The settle relies
		// on PrepareBda's pass above having uploaded every CPU-dirty page first.
		EXIT_IF(!program.info.uses_dma);
		m_context.GetBufferCache().PrepareBdaWrites();
	}
	CpGaps::Phase(CpGaps::Cat::DispatchRebind);
	BindComputeLds(input_info, bindings, nullptr);
	RebindImages(bindings);
	if (IndirectLogEnabled()) [[unlikely]] {
		const auto&                         iprogram   = *input_info.stage.program;
		const auto&                         iresources = *input_info.stage.resources;
		static std::mutex                   ind_mutex;
		static std::unordered_set<uint64_t> ind_logged;
		bool                                first = false;
		{
			std::scoped_lock ind_lock(ind_mutex);
			first = ind_logged.insert(iprogram.shader_hash).second;
		}
		if (first) {
			std::string line;
			char        part[160];
			for (uint32_t k = 0; k < iprogram.info.images.size(); k++) {
				const auto& image = iprogram.info.images[k];
				const auto  r = DecodeNativeDescriptor<ShaderTextureResource>(iresources.images[k]);
				std::snprintf(part, sizeof(part), " img%u=0x%010" PRIx64 ":f%u:%ux%u:%s%s", k,
				              r.Base40(), static_cast<uint32_t>(r.Format()),
				              static_cast<uint32_t>(r.Width5()) + 1u,
				              static_cast<uint32_t>(r.Height5()) + 1u, image.read ? "r" : "",
				              image.written ? "w" : "");
				line += part;
			}
			vk::DispatchIndirectCommand guest_args {};
			const bool                  dirty =
			    m_context.GetBufferCache().HasGpuDirtyBytes(args_addr, sizeof(guest_args));
			const bool read =
			    LibKernel::Memory::TryReadBacking(args_addr, &guest_args, sizeof(guest_args));
			std::fprintf(stderr,
			             "[nanite] CS-ind bind 0x%016" PRIx64 " va 0x%010" PRIx64
			             " args 0x%010" PRIx64 " guest-args %ux%ux%u%s%s:%s\n",
			             iprogram.shader_hash, cs_regs.cs_regs.data_addr, args_addr, guest_args.x,
			             guest_args.y, guest_args.z, dirty ? " gpu-dirty" : "",
			             read ? "" : " unreadable", line.c_str());
		}
	}
	if (PassTrace::Active()) [[unlikely]] {
		PreparedBindings* traced = &bindings;
		TracePass(m_context.GetTextureCache(), "dispatch",
		          std::span<PreparedBindings* const>(&traced, 1), {});
	}
	// Acquiring arguments can merge cache buffers; finalize shader bindings afterward.
	// KYTY_RAW_READ_IMAGE_SYNC_OBTAINS (BufferCache::PrepareReadRange), before the epoch is taken.
	m_context.GetBufferCache().PrepareReadRange(args_addr, sizeof(vk::DispatchIndirectCommand));
	PreparedBindings* flight_stage = &bindings;
	FlightRecDraw::Begin('X', std::span<PreparedBindings* const>(&flight_stage, 1),
	                     m_context.GetCommandScheduler().CurrentTick());
	m_rebind_epoch = m_context.GetBufferCache().UnregisterEpoch();
	auto [args_buffer, args_offset] = m_context.GetBufferCache().ObtainBuffer(
	    args_addr, sizeof(vk::DispatchIndirectCommand), false);
	EXIT_IF(args_buffer == nullptr || (args_offset & 3u) != 0);
	DispatchGuard::Slot guard_slot {};
	const bool          guard_checks = DispatchGuard::Enabled();
	// KYTY_INDIRECT_GPU_ARGS_LOG: the record the GPU consumes, copied through a guard slot (no
	// limits: the same counts) and printed at completion.
	const auto& gpu_args_log = IndirectGpuArgs::LogRequest();
	const bool  trace_args   = gpu_args_log.Active() && gpu_args_log.Wants(program.shader_hash);
	if (guard_checks || thread_counts || trace_args) {
		if (m_dispatch_guard == nullptr) {
			m_dispatch_guard = std::make_unique<DispatchGuard>(m_context);
		}
		guard_slot = m_dispatch_guard->Reserve();
	}
	if (thread_counts &&
	    program.bindings.dispatch_thread_dword != ShaderRecompiler::IR::PushData::NoStart) {
		// KYTY_INDIRECT_THREADS_GPU: the dispatch-thread dwords hold the address of the slot's copy
		// of the thread counts (written by the guard pass below), which bounds the lanes.
		const auto threads               = m_dispatch_guard->SlotThreads(guard_slot);
		const auto dword                 = program.bindings.dispatch_thread_dword;
		bindings.shader_data[dword]      = static_cast<uint32_t>(threads);
		bindings.shader_data[dword + 1u] = static_cast<uint32_t>(threads >> 32u);
		bindings.shader_data[dword + 2u] = 0u;
	}
	RebindBuffers(bindings);
	NoteGpuArgsWriters(input_info.stage, bindings,
	                   static_cast<uint32_t>(m_context.GetGpu().GetFrameNum()),
	                   m_context.GetCommandScheduler().CurrentTick(), async_compute);
	// KYTY_REBIND_AFTER_JOIN: the bindings' lookups joined the argument buffer (or one another's).
	if (RebindAfterJoinEnabled()) {
		auto& cache = m_context.GetBufferCache();
		for (uint32_t pass = 0; pass < 4 && cache.UnregisterEpoch() != m_rebind_epoch; pass++) {
			NoteRebindAfterJoin("indirect dispatch", nullptr);
			m_rebind_epoch               = cache.UnregisterEpoch();
			std::tie(args_buffer, args_offset) =
			    cache.ObtainBuffer(args_addr, sizeof(vk::DispatchIndirectCommand), false);
			EXIT_IF(args_buffer == nullptr || (args_offset & 3u) != 0);
			RebindBuffers(bindings);
		}
	}
	// nps5 rylight KYTY_CS_PREFILL: listed metadata reads bind the word's scratch buffer.
	if (MetaReadState::PrefillRequest().Active()) [[unlikely]] {
		ApplyCsPrefill(m_context, input_info, bindings);
	}
	if (!CsImageWatches().empty()) [[unlikely]] {
		NoteCsImageWatch(m_context, input_info, bindings); // nps5 rylight KYTY_WATCH_CS_IMAGE
	}
	LogCsImages(m_context, input_info); // nps5 rylight KYTY_CS_IMAGE_LOG (diagnostic)
	if (!CsImageSwaps().empty()) [[unlikely]] {
		ApplyCsImageSwap(m_context, input_info, bindings); // nps5 rylight KYTY_CS_IMAGE_SWAP
	}
	FlightRecDraw::End(m_context.GetTextureCache(),
	                   std::span<PreparedBindings* const>(&flight_stage, 1), {});
	InputProfileDraw::Note(m_context.GetBufferCache(),
	                       std::span<PreparedBindings* const>(&flight_stage, 1));
	CpGaps::Phase(CpGaps::Cat::DispatchEmit);
	PreparedBindings* descriptor_stage = &bindings;
	// Emission safe point (see DispatchDirect).
	buffer.BeginEmission();
	vk::Buffer dispatch_buffer = args_buffer->Handle();
	uint64_t   dispatch_offset = args_offset;
	if (guard_slot.buffer) {
		std::array<uint32_t, 3> local_size {0, 0, 0};
		if (thread_counts) {
			local_size = {std::max(cs_regs.cs_regs.num_thread_x, 1u),
			              std::max(cs_regs.cs_regs.num_thread_y, 1u),
			              std::max(cs_regs.cs_regs.num_thread_z, 1u)};
		}
		m_dispatch_guard->Record(buffer, guard_slot, args_buffer->Handle(), args_offset,
		                         program.shader_hash, local_size, guard_checks);
		dispatch_buffer = guard_slot.buffer;
		dispatch_offset = guard_slot.offset;
		if (trace_args) {
			static std::mutex                             trace_mutex;
			static std::unordered_map<uint64_t, uint64_t> trace_counts;
			uint64_t                                      n = 0;
			{
				std::scoped_lock trace_lock(trace_mutex);
				n = trace_counts[program.shader_hash]++;
			}
			if (gpu_args_log.ShouldPrint(n)) {
				IndirectGpuArgs::LineInfo info;
				info.hash      = program.shader_hash;
				info.shader_va = cs_regs.cs_regs.data_addr;
				info.args      = args_addr;
				info.n         = n;
				info.frame     = static_cast<uint32_t>(m_context.GetGpu().GetFrameNum());
				vk::DispatchIndirectCommand backing {};
				info.backing_ok =
				    LibKernel::Memory::TryReadBacking(args_addr, &backing, sizeof(backing));
				info.backing[0] = backing.x;
				info.backing[1] = backing.y;
				info.backing[2] = backing.z;
				info.dirty =
				    m_context.GetBufferCache().HasGpuDirtyBytes(args_addr, sizeof(backing));
				info.clean = IndirectArgsCleanForBackingRead(m_context, args_addr, sizeof(backing));
				info.gpu_touched = IndirectGpuArgs::ArgsGpuTouched(args_addr, sizeof(backing));
				std::array<IndirectGpuArgs::Writer, 4> writers {};
				size_t                                 found = 0;
				{
					std::scoped_lock writers_lock(g_gpu_args_writers_mutex);
					info.ordinal = g_gpu_args_writers.Ordinal();
					found        = g_gpu_args_writers.Find(args_addr, sizeof(backing), writers);
				}
				info.writers     = std::span<const IndirectGpuArgs::Writer>(writers.data(), found);
				info.host        = HostBits(args_buffer->Handle());
				info.host_offset = args_offset;
				info.tick        = m_context.GetCommandScheduler().CurrentTick();
				info.gpu_tick = m_context.GetCommandScheduler().GetMasterSemaphore().KnownGpuTick();
				info.async    = async_compute;
				if (IndirectGpuArgs::g_probe_ranges.Add(args_addr)) {
					std::fprintf(stderr, "[ryprobe] watching record block 0x%010" PRIx64 "\n",
					             args_addr & ~uint64_t {63});
				}
				m_dispatch_guard->Trace(guard_slot, IndirectGpuArgs::FormatLine(info));
			}
		}
	}
	CommitBindings(buffer, vk::PipelineBindPoint::eCompute, pipeline,
	               std::span {&descriptor_stage, 1u});
	const bool has_storage_writes = bindings.shared_memory.buffer != nullptr ||
	    HasShaderBufferWrites(input_info.stage) || program.info.bda_writes ||
	    std::any_of(program.info.images.begin(), program.info.images.end(), [](const auto& image) {
		    return image.written && image.resource_class ==
		                                ShaderRecompiler::IR::ImageResourceClass::Storage;
	    });
	// KYTY_PM4_BARRIERS=guest (render.h): the guest's own sync points order dispatches instead.
	const bool guest_barriers = GuestSyncBarriersEnabled() &&
	                            bindings.shared_memory.buffer == nullptr &&
	                            !program.info.bda_writes;
	if (has_storage_writes && !guest_barriers) {
		ShaderWriteHazardBarrier(buffer, vk::PipelineStageFlagBits::eComputeShader);
	}
	if (BarrierBatchEnabled()) {
		buffer.RequestMemoryBarrier(vk::PipelineStageFlagBits2::eAllGraphics |
		                                vk::PipelineStageFlagBits2::eComputeShader |
		                                vk::PipelineStageFlagBits2::eTransfer,
		                            vk::AccessFlagBits2::eShaderWrite |
		                                vk::AccessFlagBits2::eTransferWrite,
		                            vk::PipelineStageFlagBits2::eDrawIndirect,
		                            vk::AccessFlagBits2::eIndirectCommandRead,
		                            BarrierOrigin::IndirectArgs);
	} else {
		vk::MemoryBarrier barrier {};
		barrier.srcAccessMask =
		    vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eTransferWrite;
		barrier.dstAccessMask = vk::AccessFlagBits::eIndirectCommandRead;
		buffer.Handle().pipelineBarrier(vk::PipelineStageFlagBits::eAllGraphics |
		                                    vk::PipelineStageFlagBits::eComputeShader |
		                                    vk::PipelineStageFlagBits::eTransfer,
		                                vk::PipelineStageFlagBits::eDrawIndirect, {}, 1, &barrier,
		                                0, nullptr, 0, nullptr);
	}
	TraceDispatch(m_context, input_info, nullptr, args_addr);
	buffer.BindPipeline(vk::PipelineBindPoint::eCompute, pipeline.pipeline);
	const bool dispatch_label = PassCensus::LabelsEnabled(); // --rd / KYTY_TRACE_VK_LABELS
	if (dispatch_label) {
		char text[256];
		PassCensus::LabelText(text, sizeof(text), 'c', program.shader_hash, 0);
		buffer.Sink().insertDebugLabel(text);
	}
	buffer.Sink().dispatchIndirect(dispatch_buffer, dispatch_offset);
	// KYTY_GPU_HAZARD: not noted as a chain dispatch (its argument read is in the draw-indirect
	// stage, which a later ShaderAccess flush does not order): the chain ends here.
	NaniteShadeStats::NoteIndirect(args_addr, NaniteShadeStats::Outcome::Executed,
	                               program.shader_hash);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::Dispatches);
	if (auto& cache = m_context.GetTextureCache(); cache.HasStencilStorageShadows()) {
		cache.FlushStencilStorageShadows(); // KYTY_STENCIL_STORAGE_SHADOW
	}
	if (!guest_barriers) {
		ShaderAccessBarrier(buffer, vk::PipelineStageFlagBits::eComputeShader);
	}
	PassDumpNoteDispatch(input_info); // KYTY_PASS_DUMP
	if (CsDumpFullListed(input_info)) [[unlikely]] { // nps5 rynan KYTY_CS_DUMP_FULL
		ShaderAccessBarrier(buffer, vk::PipelineStageFlagBits::eComputeShader);
		CsDumpFull(m_context, input_info);
	}
	if (const auto op = NanScanTake(m_context.GetGpu().GetFrameNum()); op != 0) {
		ShaderAccessBarrier(buffer, vk::PipelineStageFlagBits::eComputeShader);
		const auto frame = m_context.GetGpu().GetFrameNum();
		for (uint32_t i = 0;
		     i < program.info.images.size() && i < input_info.stage.resources->images.size(); i++) {
			const auto r = DecodeNativeDescriptor<ShaderTextureResource>(
			    input_info.stage.resources->images[i]);
			if (r.Base40() == 0) continue;
			(void)m_context.GetTextureCache().DebugNanScan(
			    r.Base40(), static_cast<uint32_t>(r.Width5()) + 1u,
			    static_cast<uint32_t>(r.Height5()) + 1u,
			    fmt::format("f{} op {} CS 0x{:016x} indirect image {} {}", frame, op,
			                program.shader_hash, i,
			                program.info.images[i].written ? "written" : "read"));
		}
	}
	if (program.info.bda_writes) {
		// nps5 ryfence KYTY_BDA_FENCE: an indirect dispatch's size is GPU data: no dispatch size.
		const auto fence_context =
		    BdaFenceContextOf(m_context.GetBufferCache(), input_info, {0, 0, 0}, false);
		m_context.GetBufferCache().SettleBdaWrites(program.shader_hash, &program.info.bda_fence,
		                                           fence_context ? &*fence_context : nullptr);
	}
	if (peek) DispatchPeek(m_context, buffer, input_info, 1);
	if (MetalFx::Requested() && !MetalFx::ComputeReplace(program.shader_hash)) [[unlikely]] {
		TryMetalFxCompute(buffer, bindings);
	}
	ResetBindings();
}

} // namespace Libs::Graphics
