// KYTY_MOVIE_LEAN: process state of movie lean mode (logic and documentation in movieLean.h).
#include "graphics/host_gpu/renderer/movieLean.h"

#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"

#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <mutex>

namespace Libs::Graphics::MovieLean {
namespace {

using StateFn = uint64_t (*)();

uint64_t NowNs() {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                 std::chrono::steady_clock::now().time_since_epoch())
	                                 .count());
}

const char* RealEnv(const char* name) {
	return std::getenv(name);
}

struct Process {
	Config  cfg;
	StateFn state = nullptr;
	bool    on    = false;
};

const Process& GetProcess() {
	static const Process process = [] {
		Process p;
		p.cfg             = ParseConfig(RealEnv);
		const char* asked = std::getenv("KYTY_MOVIE_LEAN");
		const bool  request =
		    asked != nullptr && asked[0] != '\0' && !(asked[0] == '0' && asked[1] == '\0');
		if (p.cfg.mode != Mode::Off) {
			p.state = reinterpret_cast<StateFn>(dlsym(RTLD_DEFAULT, "nps5_host_movie_state"));
			if (p.state == nullptr) {
				p.cfg.mode    = Mode::Off;
				p.cfg.refused = "the runtime exports no nps5_host_movie_state (a translation "
				                "without the movie state)";
			}
		}
		p.on = p.cfg.mode != Mode::Off;
		if (request) {
			char   rules[512] = "";
			size_t used       = 0;
			for (const auto& r: p.cfg.keep_rt) {
				const int n = std::snprintf(rules + used, sizeof(rules) - used, "%s%ux%u:%u",
				                            used != 0 ? "," : "", r.w, r.h, r.format);
				if (n < 0 || static_cast<size_t>(n) >= sizeof(rules) - used) {
					break;
				}
				used += static_cast<size_t>(n);
			}
			char streams[256] = "";
			used              = 0;
			for (const auto& s: p.cfg.streams) {
				const int n = std::snprintf(streams + used, sizeof(streams) - used, "%s%ux%u",
				                            used != 0 ? "," : "", s.w, s.h);
				if (n < 0 || static_cast<size_t>(n) >= sizeof(streams) - used) {
					break;
				}
				used += static_cast<size_t>(n);
			}
			if (p.on) {
				std::printf("MovieLean: on, mode %u (%s), streams %s, keep targets %s, keep %zu "
				            "hashes, drop %zu hashes, "
				            "enter after %u flips, stale after %u ms, trace %u, settle every %u ms "
				            "after an exit (reads %u, "
				            "buffers %u)\n",
				            static_cast<unsigned>(p.cfg.mode),
				            p.cfg.mode == Mode::Whitelist
				                ? "draws by pass, dispatches by KEEP only"
				                : "draws by pass, dispatches unless on DROP",
				            streams[0] != '\0' ? streams : "any", rules[0] != '\0' ? rules : "-",
				            p.cfg.keep.Size(), p.cfg.drop.Size(), p.cfg.enter_flips, p.cfg.stale_ms,
				            p.cfg.trace, p.cfg.settle_ms, p.cfg.settle_reads, p.cfg.settle_buffers);
			} else {
				std::printf("MovieLean: off (%s)\n",
				            p.cfg.refused != nullptr ? p.cfg.refused : "?");
			}
			std::fflush(stdout);
		}
		return p;
	}();
	return process;
}

// Lean state published by the graphics front at each flip.
std::atomic<bool>     g_lean {false};
std::atomic<uint64_t> g_last_flip_ns {0};

// Guest shader address -> hash of the program last prepared from it (direct mapped; an overwritten
// slot only turns a hash unknown, and an unknown dispatch runs).
struct ShaderSlot {
	std::atomic<uint64_t> address {0};
	std::atomic<uint64_t> hash {0};
};
constexpr uint32_t                  ShaderSlots = 8192;
std::array<ShaderSlot, ShaderSlots> g_shaders;
constexpr uint32_t                  ShaderIndex(uint64_t address) {
	return static_cast<uint32_t>(((address >> 8u) ^ (address >> 21u)) & (ShaderSlots - 1u));
}

// Counters (front threads and the resolver).
struct AtomicCounters {
	std::atomic<uint64_t> draws_kept {0}, draws_dropped {0}, dispatches_kept {0},
	    dispatches_dropped {0}, cs_unknown {0};
	std::atomic<uint64_t> eop {0}, release_mem {0}, event_write {0}, write_data {0}, dma {0},
	    waits {0}, waits_suspended {0}, flips_executed {0}, draws_executed {0},
	    dispatches_executed {0};
	std::atomic<uint64_t> settle_sweeps {0}, settle_images {0}, settle_bytes {0}, settle_reads {0};
	std::atomic<uint64_t> settle_buffer_pages {0}, settle_buffer_drops {0}, settle_buffer_bytes {0},
	    settle_buffer_queued {0}, settle_buffer_copies {0};
};
AtomicCounters g_counts;

// Lean exit settle: sweeps the front asked for (any thread reads) and the resolver's count of those
// it ran.
std::atomic<uint64_t> g_settle_requested {0};
std::atomic<bool>     g_settle_armed {false};
uint64_t              g_settle_taken = 0; // resolver (GPU thread) only
uint64_t     g_settle_copies_seen    = 0; // resolver: BufferCache::SettleCopies at the last sweep
UncleanReads g_unclean_reads;             // GPU thread only

// Graphics-front state (the front thread; the mutex orders it with the trace of other fronts).
struct FrontState {
	std::mutex mutex;
	Gate       gate;
	Settle     settle;
	PassTally  tally;
	Counters   window; // gate and pass counts of the current 10 s
	uint64_t   window_start = 0;
	MovieWord  movie;
	uint32_t   lean_frames = 0; // lean flips since the last entry
	uint32_t   traced      = 0; // traced frames so far
	// trace of the current frame
	std::atomic<bool>       tracing {false};
	uint32_t                trace_id    = 0;
	uint32_t                trace_index = 0;
	bool                    seg_open    = false;
	uint64_t                seg_key     = 0;
	DrawFacts               seg_facts;
	uint32_t                seg_draws = 0, seg_kept = 0;
	std::array<uint64_t, 4> seg_vs {}, seg_ps {};
	uint32_t                seg_nvs = 0, seg_nps = 0;
};
FrontState& Front() {
	static FrontState state;
	return state;
}

void AddUnique(std::array<uint64_t, 4>& list, uint32_t& n, uint64_t value) {
	for (uint32_t i = 0; i < n; i++) {
		if (list[i] == value) {
			return;
		}
	}
	if (n < list.size()) {
		list[n++] = value;
	}
}

void FlushSegment(FrontState& s) {
	if (!s.seg_open) {
		return;
	}
	s.seg_open          = false;
	char   targets[160] = "";
	size_t used         = 0;
	for (uint32_t i = 0; i < s.seg_facts.color_count; i++) {
		const auto& t = s.seg_facts.colors[i];
		const int   n = std::snprintf(targets + used, sizeof(targets) - used, "%s%ux%u:%u",
		                              i != 0 ? "," : "", t.w, t.h, t.format);
		if (n < 0 || static_cast<size_t>(n) >= sizeof(targets) - used) {
			break;
		}
		used += static_cast<size_t>(n);
	}
	char vs[80] = "";
	char ps[80] = "";
	used        = 0;
	for (uint32_t i = 0; i < s.seg_nvs; i++) {
		used += static_cast<size_t>(std::snprintf(vs + used, sizeof(vs) - used, "%s%016" PRIx64,
		                                          i != 0 ? "," : "", s.seg_vs[i]));
	}
	used = 0;
	for (uint32_t i = 0; i < s.seg_nps; i++) {
		used += static_cast<size_t>(std::snprintf(ps + used, sizeof(ps) - used, "%s%016" PRIx64,
		                                          i != 0 ? "," : "", s.seg_ps[i]));
	}
	std::printf("MovieLeanTrace t%u #%u draws %u kept %u targets %s vs %s ps %s %s\n", s.trace_id,
	            s.trace_index++, s.seg_draws, s.seg_kept,
	            targets[0] != '\0' ? targets : "depth-only", vs[0] != '\0' ? vs : "-",
	            ps[0] != '\0' ? ps : "-",
	            s.seg_kept == s.seg_draws ? "K" : (s.seg_kept == 0 ? "D" : "mixed"));
}

const char* WhyName(Why why) {
	switch (why) {
		case Why::KeepHash: return "keep-hash";
		case Why::DropHash: return "drop-hash";
		case Why::KeepTarget: return "keep-target";
		case Why::NoTarget: return "no-kept-target";
		case Why::CsDefault: return "default";
		case Why::CsUnknown: return "unknown-hash";
		case Why::CsNotKept: return "not-kept";
	}
	return "?";
}

struct TargetProbe {
	[[nodiscard]] static bool Bound(const HW::RenderTarget& rt) {
		return rt.info.format != Prospero::ChannelLayout::kInvalid;
	}
	[[nodiscard]] static uint32_t Format(const HW::RenderTarget& rt) {
		return TextureRenderTargetFormatNumber(rt.info.format, rt.info.channel_type,
		                                       rt.info.channel_order);
	}
};

} // namespace

bool Configured() {
	return GetProcess().on;
}

bool Active() {
	if (!g_lean.load(std::memory_order_relaxed)) [[likely]] {
		return false;
	}
	// A title that stops flipping through the command processor leaves no stale lean state behind.
	return NowNs() - g_last_flip_ns.load(std::memory_order_relaxed) < 1'000'000'000u;
}

void NoteShader(uint64_t address, uint64_t hash) noexcept {
	if (address == 0 || hash == 0 || !Configured()) {
		return;
	}
	auto& slot = g_shaders[ShaderIndex(address)];
	if (slot.address.load(std::memory_order_relaxed) == address &&
	    slot.hash.load(std::memory_order_relaxed) == hash) {
		return;
	}
	slot.address.store(0, std::memory_order_relaxed);
	std::atomic_thread_fence(std::memory_order_release);
	slot.hash.store(hash, std::memory_order_relaxed);
	slot.address.store(address, std::memory_order_release);
}

uint64_t HashAt(uint64_t address) noexcept {
	if (address == 0) {
		return 0;
	}
	const auto& slot  = g_shaders[ShaderIndex(address)];
	const auto  first = slot.address.load(std::memory_order_acquire);
	const auto  hash  = slot.hash.load(std::memory_order_relaxed);
	std::atomic_thread_fence(std::memory_order_acquire);
	const auto second = slot.address.load(std::memory_order_relaxed);
	return first == address && second == address ? hash : 0;
}

void OnFrontFlip() {
	const auto& process = GetProcess();
	if (!process.on) {
		return;
	}
	auto&           s = Front();
	std::lock_guard lock(s.mutex);
	const auto      now  = NowNs();
	const auto      word = process.state();
	const auto      step = s.gate.OnFlip(process.cfg, word, now);
	s.movie              = DecodeWord(word);
	g_last_flip_ns.store(now, std::memory_order_relaxed);
	g_lean.store(step.lean, std::memory_order_relaxed);
	// The flip ends the frame's last pass and its trace.
	s.tally.Close();
	if (s.tracing.load(std::memory_order_relaxed)) {
		FlushSegment(s);
		std::printf("MovieLeanTrace t%u end (%u entries)\n", s.trace_id, s.trace_index);
		std::fflush(stdout);
		s.tracing.store(false, std::memory_order_relaxed);
	}
	// The buffer settle notes refused reads from the first lean flip on: the pages refused while
	// lean are what the exit sweep starts watching.
	if (step.lean && process.cfg.settle_buffers != 0 && process.cfg.settle_ms != 0 &&
	    !g_settle_armed.load(std::memory_order_relaxed)) {
		g_settle_armed.store(true, std::memory_order_relaxed);
	}
	if (s.settle.OnFlip(process.cfg, step, now)) {
		if (process.cfg.settle_reads != 0) {
			g_settle_armed.store(true, std::memory_order_relaxed);
		}
		g_settle_requested.fetch_add(1, std::memory_order_release);
	}
	if (step.entered || step.exited) {
		std::printf("MovieLean: %s (movie %ux%u serial %u, %u lean flips before)\n",
		            step.entered ? "enter" : "exit", s.movie.width, s.movie.height, s.movie.serial,
		            step.exited ? s.lean_frames : 0u);
		std::fflush(stdout);
	}
	s.window.flips++;
	s.window.lean_flips += step.lean ? 1u : 0u;
	s.window.enters += step.entered ? 1u : 0u;
	s.window.exits += step.exited ? 1u : 0u;
	s.lean_frames = step.entered ? 1u : (step.lean ? s.lean_frames + 1u : 0u);
	if (step.lean && s.lean_frames == 10u && s.traced < process.cfg.trace) {
		// The next frame, parsed lean, is printed pass by pass.
		s.tracing.store(true, std::memory_order_relaxed);
		s.trace_id    = ++s.traced;
		s.trace_index = 0;
		s.seg_open    = false;
		std::printf("MovieLeanTrace t%u begin: movie %ux%u serial %u\n", s.trace_id, s.movie.width,
		            s.movie.height, s.movie.serial);
	}
	if (s.window_start == 0) {
		s.window_start = now;
	}
	if (now - s.window_start >= 10'000'000'000u) {
		Counters c       = s.window;
		c.passes_kept    = s.tally.kept;
		c.passes_skipped = s.tally.skipped;
		s.tally.kept     = 0;
		s.tally.skipped  = 0;
		const auto take  = [](std::atomic<uint64_t>& a) {
			return a.exchange(0, std::memory_order_relaxed);
		};
		c.draws_kept           = take(g_counts.draws_kept);
		c.draws_dropped        = take(g_counts.draws_dropped);
		c.dispatches_kept      = take(g_counts.dispatches_kept);
		c.dispatches_dropped   = take(g_counts.dispatches_dropped);
		c.cs_unknown           = take(g_counts.cs_unknown);
		c.eop                  = take(g_counts.eop);
		c.release_mem          = take(g_counts.release_mem);
		c.event_write          = take(g_counts.event_write);
		c.write_data           = take(g_counts.write_data);
		c.dma                  = take(g_counts.dma);
		c.waits                = take(g_counts.waits);
		c.waits_suspended      = take(g_counts.waits_suspended);
		c.flips_executed       = take(g_counts.flips_executed);
		c.draws_executed       = take(g_counts.draws_executed);
		c.dispatches_executed  = take(g_counts.dispatches_executed);
		c.settle_sweeps        = take(g_counts.settle_sweeps);
		c.settle_images        = take(g_counts.settle_images);
		c.settle_bytes         = take(g_counts.settle_bytes);
		c.settle_reads         = take(g_counts.settle_reads);
		c.settle_buffer_pages  = take(g_counts.settle_buffer_pages);
		c.settle_buffer_drops  = take(g_counts.settle_buffer_drops);
		c.settle_buffer_bytes  = take(g_counts.settle_buffer_bytes);
		c.settle_buffer_queued = take(g_counts.settle_buffer_queued);
		c.settle_buffer_copies = take(g_counts.settle_buffer_copies);
		char line[1536];
		(void)FormatLine(line, sizeof(line), "10s", s.movie, s.gate.GetPhase(), c);
		std::printf("%s\n", line);
		std::fflush(stdout);
		s.window       = {};
		s.window_start = now;
	}
}

bool DropDraw(const HW::Context& ctx, const HW::Shader& shaders, bool async_queue,
              bool real_front) {
	const auto& cfg = GetProcess().cfg;
	DrawFacts   facts;
	CollectTargets(ctx, TargetProbe {}, facts);
	auto&      s       = Front();
	const bool tracing = real_front && s.tracing.load(std::memory_order_relaxed);
	if (tracing || !cfg.keep.Empty() || !cfg.drop.Empty()) {
		facts.vs = HashAt(shaders.GetVs().es_regs.data_addr);
		facts.ps = HashAt(shaders.GetPs().ps_regs.data_addr);
	}
	const auto decision = DecideDraw(cfg, facts);
	if (!real_front) {
		return !decision.keep; // the prefetch / reference front: same decision, counted by the real
		                       // parse
	}
	(decision.keep ? g_counts.draws_kept : g_counts.draws_dropped)
	    .fetch_add(1, std::memory_order_relaxed);
	if (!async_queue) {
		const auto& depth = ctx.GetDepthRenderTarget();
		uint64_t    key   = depth.z_write_base_addr;
		for (uint32_t slot = 0; slot < MaxColorTargets; slot++) {
			const auto& rt = ctx.GetRenderTarget(slot);
			if (rt.base.addr != 0 && TargetProbe::Bound(rt)) {
				key = rt.base.addr;
				break;
			}
		}
		std::lock_guard lock(s.mutex);
		s.tally.Note(key, decision.keep);
		if (s.tracing.load(std::memory_order_relaxed)) {
			if (s.seg_open && s.seg_key != key) {
				FlushSegment(s);
			}
			if (!s.seg_open) {
				s.seg_open  = true;
				s.seg_key   = key;
				s.seg_facts = facts;
				s.seg_draws = s.seg_kept = 0;
				s.seg_nvs = s.seg_nps = 0;
			}
			s.seg_draws++;
			s.seg_kept += decision.keep ? 1u : 0u;
			AddUnique(s.seg_vs, s.seg_nvs, facts.vs);
			AddUnique(s.seg_ps, s.seg_nps, facts.ps);
		}
	}
	return !decision.keep;
}

bool DropDispatch(const HW::Shader& shaders, uint32_t x, uint32_t y, uint32_t z, bool indirect,
                  bool async_queue, bool real_front) {
	const auto& cfg      = GetProcess().cfg;
	const auto  cs       = HashAt(shaders.GetCs().cs_regs.data_addr);
	const auto  decision = DecideDispatch(cfg, cs);
	if (!real_front) {
		return !decision.keep;
	}
	(decision.keep ? g_counts.dispatches_kept : g_counts.dispatches_dropped)
	    .fetch_add(1, std::memory_order_relaxed);
	if (cs == 0) {
		g_counts.cs_unknown.fetch_add(1, std::memory_order_relaxed);
	}
	auto& s = Front();
	if (s.tracing.load(std::memory_order_relaxed)) {
		std::lock_guard lock(s.mutex);
		if (s.tracing.load(std::memory_order_relaxed)) {
			FlushSegment(s);
			if (indirect) {
				std::printf("MovieLeanTrace t%u #%u dispatch %016" PRIx64 " indirect %s %s%s\n",
				            s.trace_id, s.trace_index++, cs, decision.keep ? "K" : "D",
				            WhyName(decision.why), async_queue ? " async" : "");
			} else {
				std::printf("MovieLeanTrace t%u #%u dispatch %016" PRIx64 " %ux%ux%u %s %s%s\n",
				            s.trace_id, s.trace_index++, cs, x, y, z, decision.keep ? "K" : "D",
				            WhyName(decision.why), async_queue ? " async" : "");
			}
		}
	}
	return !decision.keep;
}

bool SettleDue() noexcept {
	const auto requested = g_settle_requested.load(std::memory_order_acquire);
	if (requested == g_settle_taken) [[likely]] {
		return false;
	}
	g_settle_taken = requested; // requests that piled up are one sweep
	return true;
}

bool SettleArmed() noexcept {
	return g_settle_armed.load(std::memory_order_relaxed);
}

void NoteUncleanRead(uint64_t begin, uint64_t size) noexcept {
	g_unclean_reads.Add(begin, size);
}

void TakeUncleanReads(void (*fn)(uint64_t begin, uint64_t size, void* user), void* user) noexcept {
	g_unclean_reads.Take([&](uint64_t begin, uint64_t size) { fn(begin, size, user); });
}

void NoteSettle(uint64_t images, uint64_t bytes, uint64_t reads) noexcept {
	g_counts.settle_sweeps.fetch_add(1, std::memory_order_relaxed);
	g_counts.settle_images.fetch_add(images, std::memory_order_relaxed);
	g_counts.settle_bytes.fetch_add(bytes, std::memory_order_relaxed);
	g_counts.settle_reads.fetch_add(reads, std::memory_order_relaxed);
	static std::atomic<uint32_t> logged {0};
	if (images != 0 && logged.fetch_add(1, std::memory_order_relaxed) < 32) {
		std::printf("MovieLean settle: released the GPU ownership of %" PRIu64
		            " superseded image(s), %" PRIu64 " KiB\n",
		            images, bytes >> 10u);
		std::fflush(stdout);
	}
}

void NoteSettleBuffers(uint64_t pages, uint64_t drops, uint64_t drop_bytes, uint64_t queued,
                       uint64_t copies_total) noexcept {
	const auto copies =
	    copies_total >= g_settle_copies_seen ? copies_total - g_settle_copies_seen : 0;
	g_settle_copies_seen = copies_total;
	g_counts.settle_buffer_pages.fetch_add(pages, std::memory_order_relaxed);
	g_counts.settle_buffer_drops.fetch_add(drops, std::memory_order_relaxed);
	g_counts.settle_buffer_bytes.fetch_add(drop_bytes, std::memory_order_relaxed);
	g_counts.settle_buffer_queued.fetch_add(queued, std::memory_order_relaxed);
	g_counts.settle_buffer_copies.fetch_add(copies, std::memory_order_relaxed);
	static std::atomic<uint32_t> logged {0};
	if ((drops != 0 || queued != 0) && logged.fetch_add(1, std::memory_order_relaxed) < 32) {
		std::printf("MovieLean settle: buffers: %" PRIu64
		            " refused pages, dropped the GPU-dirty marks of %" PRIu64
		            " CPU-owned page(s) (%" PRIu64 " B), queued %" PRIu64
		            " stuck page(s) for publication (%" PRIu64 " copied so far)\n",
		            pages, drops, drop_bytes, queued, copies_total);
		std::fflush(stdout);
	}
}

uint32_t SettleBuffersMode() noexcept {
	const auto& process = GetProcess();
	return process.on && process.cfg.settle_ms != 0 ? process.cfg.settle_buffers : 0u;
}

void NoteResolverOp(ResolverOp op) noexcept {
	auto add = [](std::atomic<uint64_t>& a) { a.fetch_add(1, std::memory_order_relaxed); };
	switch (op) {
		case ResolverOp::EndOfPipe: add(g_counts.eop); break;
		case ResolverOp::ReleaseMem: add(g_counts.release_mem); break;
		case ResolverOp::EventWrite: add(g_counts.event_write); break;
		case ResolverOp::WriteData: add(g_counts.write_data); break;
		case ResolverOp::Dma: add(g_counts.dma); break;
		case ResolverOp::Wait: add(g_counts.waits); break;
		case ResolverOp::WaitSuspended: add(g_counts.waits_suspended); break;
		case ResolverOp::Flip: add(g_counts.flips_executed); break;
		case ResolverOp::Draw: add(g_counts.draws_executed); break;
		case ResolverOp::Dispatch: add(g_counts.dispatches_executed); break;
		case ResolverOp::Other: break;
	}
}

} // namespace Libs::Graphics::MovieLean
