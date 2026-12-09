// KYTY_MOVIE_LEAN unit test (renderer/movieLean.h, header only; synthetic command streams, no GPU, no title data).
// Standalone:
//   clang++ -std=c++20 -O2 -Isrc tests/MovieLeanTests.cpp -o /tmp/movie_lean_tests && /tmp/movie_lean_tests
// CMake target: movie_lean_tests.
//
// The model: a front that applies the gate at every flip and the per-op decisions while lean (as CommandProcessor's
// LeanDropDraw / LeanDropDispatch / LeanFlip do), and a renderer stand-in that begins a rendering instance lazily at
// the first draw into a target (as Kyty's dynamic rendering does), ends it at a dispatch or flip, and records every
// label, fence, write and wait it executes.
#include "graphics/host_gpu/renderer/cache/settleBufferBytes.h"
#include "graphics/host_gpu/renderer/cache/supersededImages.h"
#include "graphics/host_gpu/renderer/drawPrep/certUncleanDiag.h"
#include "graphics/host_gpu/renderer/movieLean.h"

#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace Libs::Graphics::MovieLean;

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                                                   \
	do {                                                                                           \
		g_checks++;                                                                                \
		if (!(c)) {                                                                                \
			g_failed++;                                                                            \
			std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c);                              \
		}                                                                                          \
	} while (0)

static constexpr uint64_t kMs = 1'000'000u;

// ---- fake environment for ParseConfig ----
static std::map<std::string, std::string> g_env;
static const char*                        FakeEnv(const char* name) {
    const auto it = g_env.find(name);
    return it == g_env.end() ? nullptr : it->second.c_str();
}
static Config Cfg(std::map<std::string, std::string> env) {
	g_env = std::move(env);
	return ParseConfig(FakeEnv);
}

// ---- synthetic command stream ----
enum class K { Draw, Dispatch, Eop, ReleaseMem, EventWrite, WriteData, Wait, Flip };
struct Op {
	K        k       = K::Eop;
	uint64_t target  = 0; // colour target address (0: depth-only)
	uint32_t w = 0, h = 0, fmt = 0;
	uint64_t vs = 0, ps = 0, cs = 0;
	uint32_t value = 0; // label / write value
};

static Op Draw(uint64_t target, uint32_t w, uint32_t h, uint32_t fmt, uint64_t vs, uint64_t ps) {
	Op o;
	o.k      = K::Draw;
	o.target = target;
	o.w      = w;
	o.h      = h;
	o.fmt    = fmt;
	o.vs     = vs;
	o.ps     = ps;
	return o;
}
static Op Depth(uint64_t vs) {
	return Draw(0, 0, 0, 0, vs, 0);
}
static Op Dispatch(uint64_t cs) {
	Op o;
	o.k  = K::Dispatch;
	o.cs = cs;
	return o;
}
static Op Label(K k, uint32_t value) {
	Op o;
	o.k     = k;
	o.value = value;
	return o;
}

// Shader hashes and targets of the model title.
constexpr uint64_t CsCull = 0xa1, CsLight = 0xa2, CsVideo = 0xc1, CsComposite = 0xc2;
constexpr uint64_t VsWorld = 0xf1, PsWorld = 0xb1, VsDepth = 0xf124, VsVideo = 0xe1, PsVideo = 0xe2, VsUi = 0xd1,
                   PsUi = 0xd2, PsText = 0xd3;
constexpr uint64_t TgWorld = 0x1000, TgVideo = 0x3000, TgUi = 0x4000, TgSmall = 0x5000;

// One frame: world cull + G-buffer + shadow (depth-only) + lighting, a label, the video pass, the UI pass, the
// composite, writes / fences / a wait, the flip.
static void Frame(std::vector<Op>& s, uint32_t frame) {
	s.push_back(Dispatch(CsCull));
	for (int i = 0; i < 50; i++) s.push_back(Draw(TgWorld, 1440, 810, 43, VsWorld, PsWorld));
	for (int i = 0; i < 30; i++) s.push_back(Depth(VsDepth));
	s.push_back(Draw(TgSmall, 64, 64, 37, VsWorld, PsWorld)); // a small world pass of the UI's format
	s.push_back(Dispatch(CsLight));
	s.push_back(Label(K::Eop, frame * 10u + 1u));
	s.push_back(Dispatch(CsVideo));
	s.push_back(Draw(TgVideo, 3840, 2160, 37, VsVideo, PsVideo));
	for (int i = 0; i < 4; i++) s.push_back(Draw(TgUi, 1920, 1080, 37, VsUi, PsUi));
	s.push_back(Draw(TgUi, 1920, 1080, 37, VsUi, PsText));
	s.push_back(Dispatch(CsComposite));
	s.push_back(Label(K::WriteData, frame * 10u + 2u));
	s.push_back(Label(K::ReleaseMem, frame * 10u + 3u));
	s.push_back(Label(K::EventWrite, frame * 10u + 4u));
	s.push_back(Label(K::Wait, frame * 10u + 5u));
	s.push_back(Label(K::Flip, frame));
}

struct Renderer {
	uint64_t                     active = 0; // target of the open rendering instance
	std::map<uint64_t, uint32_t> begins;     // BeginRendering per target
	uint32_t                     draws = 0, dispatches = 0;
	std::vector<std::pair<K, uint32_t>> signalled; // every non-draw op, in order
	std::vector<uint64_t>               cs_run;

	void End() { active = 0; }
	void DoDraw(const Op& o) {
		const uint64_t key = o.target != 0 ? o.target : 0xdee9;
		if (active != key) {
			End();
			active = key;
			begins[key]++;
		}
		draws++;
	}
	void DoDispatch(const Op& o) {
		End();
		dispatches++;
		cs_run.push_back(o.cs);
	}
	void DoOther(const Op& o) {
		if (o.k == K::Flip) End();
		signalled.emplace_back(o.k, o.value);
	}
};

// The movie as the runtime reports it at each flip.
struct Movie {
	bool     active = true;
	uint32_t w = 3840, h = 2160;
	bool     advancing = true; // the serial moves each flip
	uint32_t serial    = 0;
	uint64_t Word() {
		if (advancing) serial++;
		return EncodeWord({active, w, h, serial});
	}
};

struct FrontModel {
	Config    cfg;
	Gate      gate;
	bool      lean = false;
	Renderer  r;
	PassTally tally;
	uint64_t  now      = 0;
	uint32_t  dropped  = 0;
	uint32_t  bad_drop = 0; // a dropped draw with a kept target or a kept hash

	// `movie(frame)` gives the runtime word for a flip.
	template <typename MovieFn>
	void Run(const std::vector<Op>& s, MovieFn&& movie, std::vector<bool>* lean_per_frame = nullptr) {
		uint32_t frame = 0;
		for (const auto& o: s) {
			switch (o.k) {
				case K::Draw: {
					if (lean) {
						DrawFacts f;
						f.vs = o.vs;
						f.ps = o.ps;
						if (o.target != 0) {
							f.colors[0]   = {o.w, o.h, o.fmt};
							f.color_count = 1;
						}
						const auto d = DecideDraw(cfg, f);
						tally.Note(o.target, d.keep);
						if (!d.keep) {
							dropped++;
							const bool on_drop = cfg.drop.Contains(o.vs) || cfg.drop.Contains(o.ps);
							for (const auto& rule: cfg.keep_rt) {
								if (o.target != 0 && TargetMatches(rule, f.colors[0]) && !on_drop) bad_drop++;
							}
							if (cfg.keep.Contains(o.vs) || cfg.keep.Contains(o.ps)) bad_drop++;
							break;
						}
					}
					r.DoDraw(o);
					break;
				}
				case K::Dispatch:
					if (lean && !DecideDispatch(cfg, o.cs).keep) {
						dropped++;
						break;
					}
					r.DoDispatch(o);
					break;
				case K::Flip: {
					now += 16 * kMs;
					const auto step = gate.OnFlip(cfg, movie(frame), now);
					tally.Close();
					if (lean_per_frame != nullptr) lean_per_frame->push_back(lean);
					lean = step.lean;
					frame++;
					r.DoOther(o);
					break;
				}
				default: r.DoOther(o); break;
			}
		}
	}
};

// ---- lean exit settle: the image-ownership model ("dropped writer -> range stays unclean forever") ----
// Guest memory with images the title renders into, the clean-for-a-backing-read predicate as Kyty asks it
// (TextureCache::IsRegionGpuModified: any GPU-modified colour image over the range), and the life of an image as the
// texture cache keeps it: a GPU write (render / store) refreshes a CPU-dirty image whole and leaves it GPU-modified; a
// CPU write over it makes it definitely CPU-dirty (or adds a kept range under KYTY_IMAGE_GPU_KEEP); a write of an alias
// over the same bytes disowns it. Draws prepared ahead read per-draw constants the CPU writes; their commit fails
// ("certunclean") when the predicate refuses the range.
struct DepthId {
	bool valid = false;
	explicit operator bool() const noexcept { return valid; }
};
struct FakeImage {
	uint64_t begin = 0, end = 0;
	bool     gpu_modified = false, cpu_dirty = false, kept = false;
	DepthId  depth_id;
	[[nodiscard]] bool IsGpuModified() const noexcept { return gpu_modified; }
	[[nodiscard]] bool IsDefinitelyCpuDirty() const noexcept { return cpu_dirty; }
	[[nodiscard]] bool HasKeptDirty() const noexcept { return cpu_dirty && kept; }
	[[nodiscard]] bool Overlaps(uint64_t b, uint64_t e) const noexcept { return b < end && begin < e; }
};
struct Memory {
	std::vector<FakeImage> images;
	[[nodiscard]] bool Clean(uint64_t b, uint64_t e) const {
		for (const auto& i: images) {
			if (i.gpu_modified && !static_cast<bool>(i.depth_id) && i.Overlaps(b, e)) return false;
		}
		return true;
	}
	void GpuWrite(size_t id) { // the image is bound as a target: refreshed if CPU-dirty, then written
		auto& i       = images[id];
		i.cpu_dirty   = false;
		i.kept        = false;
		i.gpu_modified = true;
		for (size_t k = 0; k < images.size(); k++) { // an alias written over the same bytes disowns the others
			if (k != id && images[k].Overlaps(i.begin, i.end)) images[k].gpu_modified = false;
		}
	}
	void CpuWrite(uint64_t b, uint64_t e, bool keep_gpu_bytes = false) {
		for (auto& i: images) {
			if (!i.Overlaps(b, e)) continue;
			if (keep_gpu_bytes && i.gpu_modified && (!i.cpu_dirty || i.kept)) {
				i.cpu_dirty = true;
				i.kept      = true; // KYTY_IMAGE_GPU_KEEP: the other bytes stay the GPU's
			} else {
				i.cpu_dirty = true;
				i.kept      = false;
			}
		}
	}
	// TextureCache::ReleaseSupersededGpuOwnership.
	uint32_t Settle() {
		uint32_t released = 0;
		for (auto& i: images) {
			if (Libs::Graphics::SupersededImages::Superseded(i)) {
				i.gpu_modified = false;
				released++;
			}
		}
		return released;
	}
};

struct SettleRun {
	uint64_t certunclean_after_exit = 0; // failed commits from the movie's end to the end of the run
	uint64_t certunclean_last_100   = 0; // ... in the last 100 frames
	uint32_t sweeps = 0, released = 0;
	bool     stale_read = false; // a commit took bytes an image still owned (the predicate called them clean wrongly)
};

// 2 s of title frames, a 7 s movie (lean while it plays when `with_lean`), then 23 s of in-game frames. Memory M holds a
// colour image (0) a compute shader writes every frame and a depth image (1) over the same bytes that a depth-only pass
// writes later in the frame; the depth write disowns the colour image (an alias write), so at the end of a frame M is
// owned by the depth image only, which the clean predicate does not count. While lean the compute shader runs (kept)
// and the depth pass is dropped: the colour image stays GPU-modified. After the movie neither pass runs (the in-game
// graph renders elsewhere; `cs_after_movie`: the compute shader keeps writing image 0 every frame), and from `cpu_from`
// on the CPU writes per-draw constants into M, which 10 draws per frame read.
static SettleRun RunSettleModel(const Config& cfg, bool with_lean, uint32_t cpu_from, bool cs_after_movie,
                                bool keep_gpu_bytes = false) {
	Memory m;
	m.images.push_back({0x10000, 0x18000});
	m.images.push_back({0x10000, 0x18000});
	m.images[1].depth_id.valid = true;
	const uint64_t c_begin = 0x11000, c_end = 0x11020; // the constants a draw reads
	Gate      gate;
	Settle    settle;
	Movie     movie;
	SettleRun out;
	bool      lean = false;
	uint64_t  now  = 0;
	const uint32_t movie_begin = 86, movie_end = 387, frames = 32 * 43;
	for (uint32_t f = 0; f < frames; f++) {
		const bool movie_on = f >= movie_begin && f < movie_end;
		if (f < movie_end || cs_after_movie) {
			m.GpuWrite(0); // the compute pass (dispatches are kept while lean)
		}
		if (f < movie_end && !(with_lean && lean)) {
			m.GpuWrite(1); // the depth-only pass (dropped while lean)
		}
		if (f >= cpu_from) {
			m.CpuWrite(c_begin, c_end, keep_gpu_bytes);
			const bool clean = m.Clean(c_begin, c_end);
			bool       owned = false;
			for (const auto& i: m.images) {
				if (i.gpu_modified && !static_cast<bool>(i.depth_id) && i.Overlaps(c_begin, c_end) &&
				    !(i.cpu_dirty && !i.kept)) {
					owned = true;
				}
			}
			out.stale_read = out.stale_read || (clean && owned);
			if (!clean && f >= movie_end) {
				out.certunclean_after_exit += 10;
				if (f + 100 >= frames) out.certunclean_last_100 += 10;
			}
		}
		// The flip: the front's gate and settle schedule, then the resolver's sweep (ExecFlip).
		now += 23 * kMs;
		movie.active    = movie_on;
		const auto step = gate.OnFlip(cfg, with_lean ? movie.Word() : 0, now);
		if (settle.OnFlip(cfg, step, now)) {
			out.sweeps++;
			out.released += m.Settle();
		}
		lean = step.lean;
	}
	return out;
}

static Config LeanCfg(const char* mode = "1") {
	return Cfg({{"KYTY_MOVIE_LEAN", mode}, {"KYTY_MOVIE_LEAN_KEEP_RT", "1920x1080:37,3840x2160:37"}});
}

// ---- buffer settle model (cache/settleBufferBytes.h) ----
// One buffer page S of per-draw constants that 10 draws read every frame (a certificate holds when S has no GPU-dirty
// bytes and no publication in flight). W, a compute shader, binds the whole buffer writable every 20 frames up to the
// movie's end (kept while lean) and does write S. D, a reader dispatch, runs every frame up to the movie's end and is
// dropped while lean; its command-processor read of the buffer drains (publishes) the window S lies in, the path that
// cleaned S in mode 1. After the movie neither runs, so with D dropped S stays GPU-dirty to the end of the run.
// Versions are the truth: a read the predicates call clean while the guest bytes are not the newest is a stale read.
namespace BufModel {
namespace SB = Libs::Graphics::SettleBufferBytes;
using DecideFn = SB::Action (*)(const SB::Page&, bool);
enum class Trk : uint8_t { Clean, Cpu, Gpu };
struct PageM {
	Trk      trk   = Trk::Cpu;
	bool     dirty = false;
	uint32_t write_tick = 0, done_frame = 0; // newest GPU write registration (frame + 1), its completion frame
	uint32_t guest_ver = 0, gpu_ver = 0, newest_ver = 0;
	uint32_t pubs = 0;                        // publications in flight
	struct Pub {
		uint32_t land = 0, ver = 0, issue_tick = 0;
	};
	std::vector<Pub> flight;
};
struct Scenario {
	bool     lean        = true;
	uint32_t buffers     = 2;     // KYTY_MOVIE_LEAN_SETTLE_BUFFERS
	bool     orphan      = false; // the CPU rewrites S after W's last bind through a path that leaves the byte marks
	bool     live_writer = false; // W keeps binding the buffer every 20 frames after the movie
	bool     slow_pub    = false; // a readback of S issued at frame 379 lands 200 frames later
	uint32_t gpu_latency = 1;     // frames from a write's registration to its completion
	DecideFn decide      = nullptr;
};
struct Out {
	uint64_t certunclean_after_exit = 0, certunclean_last_100 = 0;
	uint32_t drops = 0, queued = 0, copies = 0, sweeps = 0;
	uint32_t clean_from = 0; // first frame after the exit from which every read held
	bool     stale_read = false, overlap = false;
};
static SB::Action RealDecide(const SB::Page& p, bool publish) {
	return SB::Decide(p, publish);
}
static void Land(PageM& s, uint32_t f, bool all) {
	for (auto it = s.flight.begin(); it != s.flight.end();) {
		if (all || it->land <= f) {
			s.guest_ver = it->ver;
			if (s.trk == Trk::Gpu && s.write_tick <= it->issue_tick && !s.dirty) s.trk = Trk::Clean;
			it = s.flight.erase(it);
		} else {
			++it;
		}
	}
	s.pubs = static_cast<uint32_t>(s.flight.size());
}
static Out Run(const Scenario& sc) {
	const auto decide = sc.decide != nullptr ? sc.decide : RealDecide;
	Config     cfg    = LeanCfg("2");
	cfg.settle_buffers = sc.buffers;
	PageM                 s;
	SB::StuckWatch        watch;
	SB::PublishQueue      queue;
	Gate                  gate;
	Settle                settle;
	Movie                 movie;
	Out                   out;
	bool                  lean = false, refused_since = false, armed = false;
	uint64_t              now  = 0;
	const uint32_t        movie_begin = 86, movie_end = 387, frames = 32 * 43;
	s.newest_ver = s.guest_ver = s.gpu_ver = 1; // written by the CPU at load, uploaded
	out.clean_from = UINT32_MAX;
	uint32_t last_unclean = 0;
	for (uint32_t f = 0; f < frames; f++) {
		const uint32_t tick = f + 1;
		Land(s, f, false);
		const bool movie_on = f >= movie_begin && f < movie_end;
		// W: a writable binding of the whole buffer (CPU-dirty bytes uploaded first), which writes S.
		if ((f < movie_end || sc.live_writer) && f % 20 == 0) {
			if (s.trk == Trk::Cpu) s.gpu_ver = s.guest_ver;
			s.trk        = Trk::Gpu;
			s.dirty      = true;
			s.write_tick = tick;
			s.done_frame = f + sc.gpu_latency;
			s.newest_ver = s.gpu_ver = s.newest_ver + 1;
			watch.NoteWrite(0x10000, 0x8000);
		}
		if (sc.slow_pub && f == 379) { // an earlier reader's readback of S, landing late
			s.flight.push_back({f + 200, s.gpu_ver, tick});
			s.dirty = false;
			s.pubs  = static_cast<uint32_t>(s.flight.size());
		}
		// D: its read of the buffer drains the window (waits for every writer, lands older publications first).
		if (f < movie_end && !(sc.lean && lean)) {
			Land(s, f, true);
			if (s.dirty) {
				s.guest_ver = s.gpu_ver;
				s.dirty     = false;
				s.trk       = Trk::Clean;
			}
		}
		if (sc.orphan && f == 383) { // the CPU's new constants; the byte marks lag behind the tracker
			s.trk        = Trk::Cpu;
			s.newest_ver = s.guest_ver = s.newest_ver + 1;
		}
		// The draws.
		const bool clean = !s.dirty && s.pubs == 0;
		if (clean && s.guest_ver != s.newest_ver) out.stale_read = true;
		if (!clean) {
			last_unclean = f;
			if (armed) refused_since = true; // MovieLean::NoteUncleanRead (armed from the first lean entry)
			if (f >= movie_end) {
				out.certunclean_after_exit += 10;
				if (f + 100 >= frames) out.certunclean_last_100 += 10;
			}
		}
		// The submission: queued pages become eager readbacks (BufferCache::IssueEagerReadbacks).
		out.copies += queue.Offer([&](uint64_t) {
			if (!s.dirty) return SB::PublishQueue::Result::Drop;
			if (s.pubs != 0) out.overlap = true; // a second publication of the same bytes in flight
			s.flight.push_back({f + 1, s.gpu_ver, tick});
			s.pubs  = static_cast<uint32_t>(s.flight.size());
			s.dirty = false;
			return SB::PublishQueue::Result::Issued;
		});
		// The flip: gate, settle schedule, the resolver's sweep.
		now += 23 * kMs;
		movie.active    = movie_on;
		const auto step = gate.OnFlip(cfg, sc.lean ? movie.Word() : 0, now);
		armed           = armed || step.lean;
		if (settle.OnFlip(cfg, step, now)) {
			out.sweeps++;
			if (cfg.settle_buffers != 0) {
				uint64_t pages[1] = {0x11000};
				size_t   n        = 0;
				if (refused_since) {
					SB::Page p;
					p.dirty_bytes         = s.dirty;
					p.tracker_gpu         = s.trk == Trk::Gpu;
					p.tracker_cpu         = s.trk == Trk::Cpu;
					p.publication_pending = s.pubs != 0;
					p.writer_done         = f >= s.done_frame;
					p.written_since_last  = !watch.Quiet(0x11000);
					const auto a          = decide(p, cfg.settle_buffers == 2);
					if (a == SB::Action::Drop) {
						s.dirty = false;
						out.drops++;
					} else if (a == SB::Action::Publish) {
						out.queued += queue.Push(0x11000) ? 1u : 0u;
					}
					n = 1;
				}
				watch.Reset(pages, n, 0x1000);
			}
			refused_since = false;
		}
		lean = step.lean;
	}
	if (last_unclean + 1 < frames) out.clean_from = last_unclean + 1;
	return out;
}
// Rule mutations: each must break a property of the model.
static SB::Action DropAnyTracker(const SB::Page& p, bool publish) { // drops GPU-owned bytes too
	if (p.dirty_bytes && !p.publication_pending && p.writer_done) return SB::Action::Drop;
	return SB::Decide(p, publish);
}
static SB::Action PublishUnwatched(const SB::Page& p, bool publish) { // no stuck interval
	auto q               = p;
	q.written_since_last = false;
	return SB::Decide(q, publish);
}
static SB::Action IgnorePending(const SB::Page& p, bool publish) { // publication / readback in flight ignored
	auto q                = p;
	q.publication_pending = false;
	q.readback_pending    = false;
	return SB::Decide(q, publish);
}
static SB::Action CpuPageAsGpu(const SB::Page& p, bool publish) { // a CPU-owned page published (GPU bytes win)
	auto q        = p;
	q.tracker_gpu = p.tracker_gpu || p.tracker_cpu;
	q.tracker_cpu = false;
	return SB::Decide(q, publish);
}
} // namespace BufModel

int main() {
	// ---- the state word: bit layout shared with the runtime (recomp nps5_vp9host.c) ----
	{
		const MovieWord m {true, 3840, 2160, 0x123456};
		const auto      w = EncodeWord(m);
		CHECK((w & 1u) == 1u);
		CHECK(((w >> 8u) & 0xffffu) == 3840u && ((w >> 24u) & 0xffffu) == 2160u && (w >> 40u) == 0x123456u);
		const auto d = DecodeWord(w);
		CHECK(d.active && d.width == 3840 && d.height == 2160 && d.serial == 0x123456);
		CHECK(!DecodeWord(0).active && DecodeWord(EncodeWord({false, 1, 2, 3})).serial == 3);
		CHECK(DecodeWord(EncodeWord({true, 0x1ffff, 5, 0x1ffffff})).width == 0xffff); // fields clip, never spill
		CHECK(DecodeWord(EncodeWord({true, 0x1ffff, 5, 0x1ffffff})).height == 5);
	}
	// ---- lists ----
	{
		HashSet h;
		CHECK(h.Parse("0123456789abcdef, 0xFEDCBA9876543210,a1") && h.Size() == 3);
		CHECK(h.Contains(0x0123456789abcdefull) && h.Contains(0xfedcba9876543210ull) && h.Contains(0xa1));
		CHECK(!h.Contains(0) && !h.Contains(0xa2));
		CHECK(h.Parse("a1,a1,,a1") && h.Size() == 1);
		CHECK(!h.Parse("a1,zz") && h.Empty());
		CHECK(!h.Parse("11112222333344445") && h.Empty()); // 17 digits
		CHECK(!h.Parse("a1;b2") && h.Empty());
		CHECK(h.Parse(nullptr) && h.Empty() && h.Parse("") && h.Empty());
		std::vector<RtRule> rt;
		CHECK(ParseRtList("1920x1080:37, 3840x2160", rt) && rt.size() == 2);
		CHECK(rt[0].w == 1920 && rt[0].h == 1080 && rt[0].format == 37 && rt[1].format == 0);
		CHECK(!ParseRtList("1920x", rt) && rt.empty());
		CHECK(!ParseRtList("0x1080", rt) && !ParseRtList("1920*1080", rt) && !ParseRtList("1920x1080:", rt));
		CHECK(!ParseRtList("1920x1080x3", rt));
		std::vector<Size> st;
		CHECK(ParseSizeList("3840x2160,2560x1440", st) && st.size() == 2 && st[1].h == 1440);
		CHECK(!ParseSizeList("3840x2160:37", st)); // a stream size has no format
	}
	// ---- configuration ----
	{
		CHECK(Cfg({}).mode == Mode::Off && Cfg({}).refused == nullptr);
		CHECK(Cfg({{"KYTY_MOVIE_LEAN", "0"}}).mode == Mode::Off);
		const auto no_keep = Cfg({{"KYTY_MOVIE_LEAN", "1"}});
		CHECK(no_keep.mode == Mode::Off && no_keep.refused != nullptr); // nothing kept = the movie dropped too
		CHECK(Cfg({{"KYTY_MOVIE_LEAN", "3"}, {"KYTY_MOVIE_LEAN_KEEP_RT", "1920x1080"}}).mode == Mode::Off);
		const auto c = LeanCfg();
		CHECK(c.mode == Mode::Draws && c.Armed() && c.refused == nullptr);
		CHECK(c.streams.size() == 1 && c.streams[0].w == 3840 && c.streams[0].h == 2160); // the default stream size
		CHECK(c.enter_flips == 3 && c.stale_ms == 100 && c.trace == 0);
		CHECK(LeanCfg("2").mode == Mode::Whitelist);
		CHECK(Cfg({{"KYTY_MOVIE_LEAN", "1"}, {"KYTY_MOVIE_LEAN_KEEP", "d2"}}).Armed()); // a hash keep rule arms too
		const auto bad = Cfg({{"KYTY_MOVIE_LEAN", "1"}, {"KYTY_MOVIE_LEAN_KEEP_RT", "1920x1080"},
		                      {"KYTY_MOVIE_LEAN_DROP", "xyz"}});
		CHECK(bad.mode == Mode::Off && bad.refused != nullptr); // a malformed list never half-applies
		CHECK(Cfg({{"KYTY_MOVIE_LEAN", "1"}, {"KYTY_MOVIE_LEAN_KEEP_RT", "1920x1080"}, {"KYTY_MOVIE_LEAN_ENTER_FLIPS", "0"}})
		          .mode == Mode::Off);
		const auto tuned = Cfg({{"KYTY_MOVIE_LEAN", "1"}, {"KYTY_MOVIE_LEAN_KEEP_RT", "1920x1080"},
		                        {"KYTY_MOVIE_LEAN_STREAMS", ""}, {"KYTY_MOVIE_LEAN_ENTER_FLIPS", "5"},
		                        {"KYTY_MOVIE_LEAN_STALE_MS", "250"}, {"KYTY_MOVIE_LEAN_TRACE", "2"}});
		CHECK(tuned.mode == Mode::Draws && tuned.streams.empty() && tuned.enter_flips == 5 && tuned.stale_ms == 250 &&
		      tuned.trace == 2);
	}
	// ---- decisions ----
	{
		auto c = LeanCfg();
		CHECK(c.keep.Parse("e9") && c.drop.Parse("d3,e9,a1"));
		DrawFacts ui;
		ui.colors[0]   = {1920, 1080, 37};
		ui.color_count = 1;
		ui.vs          = VsUi;
		ui.ps          = PsUi;
		CHECK(DecideDraw(c, ui).keep && DecideDraw(c, ui).why == Why::KeepTarget);
		ui.colors[0].format = 43; // same size, another format: not the UI pass
		CHECK(!DecideDraw(c, ui).keep && DecideDraw(c, ui).why == Why::NoTarget);
		ui.colors[0].format = 37;
		ui.ps               = PsText; // on DROP: dropped even inside a kept pass
		CHECK(!DecideDraw(c, ui).keep && DecideDraw(c, ui).why == Why::DropHash);
		ui.vs = 0xe9; // KEEP beats DROP
		CHECK(DecideDraw(c, ui).keep && DecideDraw(c, ui).why == Why::KeepHash);
		DrawFacts depth; // depth-only, unknown hashes: dropped
		CHECK(!DecideDraw(c, depth).keep);
		depth.vs = 0xe9;
		CHECK(DecideDraw(c, depth).keep);
		DrawFacts mrt; // a kept target in a later slot keeps the draw
		mrt.colors[0]   = {1440, 810, 43};
		mrt.colors[1]   = {3840, 2160, 37};
		mrt.color_count = 2;
		CHECK(DecideDraw(c, mrt).keep);
		mrt.color_count = 1;
		CHECK(!DecideDraw(c, mrt).keep);
		RtRule any {1920, 1080, 0};
		CHECK(TargetMatches(any, {1920, 1080, 43}) && !TargetMatches(any, {1920, 1081, 43}));
		// dispatches: mode 1 runs all but DROP; unknown runs; mode 2 runs KEEP (and unknown) only
		CHECK(!DecideDispatch(c, 0xa1).keep && DecideDispatch(c, 0xa1).why == Why::DropHash);
		CHECK(DecideDispatch(c, 0xa2).keep && DecideDispatch(c, 0xa2).why == Why::CsDefault);
		CHECK(DecideDispatch(c, 0).keep && DecideDispatch(c, 0).why == Why::CsUnknown);
		CHECK(DecideDispatch(c, 0xe9).keep);
		auto w = LeanCfg("2");
		CHECK(w.keep.Parse("c1,c2"));
		CHECK(DecideDispatch(w, CsVideo).keep && DecideDispatch(w, CsComposite).keep);
		CHECK(!DecideDispatch(w, CsLight).keep && DecideDispatch(w, CsLight).why == Why::CsNotKept);
		CHECK(DecideDispatch(w, 0).keep);
	}
	// ---- the targets of register state ----
	{
		struct Rt {
			struct {
				uint64_t addr = 0;
			} base;
			struct {
				uint32_t format = 0;
			} info;
			struct {
				uint32_t width = 0, height = 0;
			} attrib2;
		};
		struct Ctx {
			std::array<Rt, 8> rts {};
			uint32_t          mask = 0;
			[[nodiscard]] const Rt& GetRenderTarget(uint32_t slot) const { return rts[slot]; }
			[[nodiscard]] uint32_t  GetRenderTargetMask() const { return mask; }
		};
		struct Probe {
			[[nodiscard]] static bool     Bound(const Rt& rt) { return rt.info.format != 0; }
			[[nodiscard]] static uint32_t Format(const Rt& rt) { return rt.info.format == 9 ? 0 : rt.info.format; }
		};
		Ctx ctx;
		ctx.rts[0].base.addr      = 0x4000;
		ctx.rts[0].info.format    = 37;
		ctx.rts[0].attrib2.width  = 1919;
		ctx.rts[0].attrib2.height = 1079;
		ctx.rts[1].base.addr      = 0x5000; // masked off
		ctx.rts[1].info.format    = 43;
		ctx.rts[2].base.addr      = 0x6000; // no format: unbound
		ctx.rts[3].base.addr      = 0x7000; // format without a host format: kept as 0
		ctx.rts[3].info.format    = 9;
		ctx.rts[3].attrib2        = {63, 63};
		ctx.mask                  = 0x0000f00fu | 0x0f00u;
		DrawFacts f;
		CHECK(CollectTargets(ctx, Probe {}, f) == 2);
		CHECK(f.colors[0].w == 1920 && f.colors[0].h == 1080 && f.colors[0].format == 37);
		CHECK(f.colors[1].w == 64 && f.colors[1].format == 0);
		ctx.mask = 0;
		CHECK(CollectTargets(ctx, Probe {}, f) == 0 && f.color_count == 0);
	}
	// ---- the gate ----
	{
		const auto c = LeanCfg();
		Gate       g;
		uint64_t   t = 0;
		Movie      m;
		// entry after exactly 3 qualifying flips
		auto s1 = g.OnFlip(c, m.Word(), t += 16 * kMs);
		auto s2 = g.OnFlip(c, m.Word(), t += 16 * kMs);
		CHECK(s1.qualifies && !s1.lean && s2.qualifies && !s2.lean && g.GetPhase() == Phase::Arming);
		auto s3 = g.OnFlip(c, m.Word(), t += 16 * kMs);
		CHECK(s3.lean && s3.entered && g.GetPhase() == Phase::Lean);
		auto s4 = g.OnFlip(c, m.Word(), t += 16 * kMs);
		CHECK(s4.lean && !s4.entered);
		// a 30 fps movie on 60 Hz flips: the serial moves every other flip, still fresh
		m.advancing = false;
		CHECK(g.OnFlip(c, m.Word(), t += 16 * kMs).lean);
		m.advancing = true;
		CHECK(g.OnFlip(c, m.Word(), t += 16 * kMs).lean);
		// the movie ends (destroy clears the bit): out at once
		m.active = false;
		auto e   = g.OnFlip(c, m.Word(), t += 16 * kMs);
		CHECK(!e.lean && e.exited && g.GetPhase() == Phase::Off && g.Streak() == 0);
		CHECK(!g.OnFlip(c, m.Word(), t += 16 * kMs).exited); // one exit only
		// frozen picture with the bit still set (last frame shown, decoder alive): out after the stale time
		m.active = true;
		for (int i = 0; i < 3; i++) g.OnFlip(c, m.Word(), t += 16 * kMs);
		CHECK(g.GetPhase() == Phase::Lean);
		m.advancing = false;
		CHECK(g.OnFlip(c, m.Word(), t += 50 * kMs).lean);
		auto st = g.OnFlip(c, m.Word(), t += 60 * kMs); // 110 ms without a new frame
		CHECK(!st.lean && st.exited);
		m.advancing = true;
	}
	{
		// probes (one frame, then destroy) never enter; nor do other sizes; nor does an unarmed mode
		const auto c = LeanCfg();
		Gate       g;
		uint64_t   t = 0;
		for (int probe = 0; probe < 30; probe++) {
			CHECK(!g.OnFlip(c, EncodeWord({true, 3840, 2160, 1}), t += 16 * kMs).lean);
			CHECK(!g.OnFlip(c, EncodeWord({false, 0, 0, 0}), t += 16 * kMs).lean);
		}
		CHECK(g.GetPhase() == Phase::Off);
		Gate     g2;
		uint32_t serial = 0;
		for (int i = 0; i < 20; i++) CHECK(!g2.OnFlip(c, EncodeWord({true, 2560, 1440, ++serial}), t += 16 * kMs).lean);
		auto any = Cfg({{"KYTY_MOVIE_LEAN", "1"}, {"KYTY_MOVIE_LEAN_KEEP_RT", "1920x1080"}, {"KYTY_MOVIE_LEAN_STREAMS", ""}});
		Gate g3;
		bool entered = false;
		for (int i = 0; i < 5; i++) entered = g3.OnFlip(any, EncodeWord({true, 2560, 1440, ++serial}), t += 16 * kMs).lean;
		CHECK(entered); // empty stream list = any size
		Config off;
		Gate   g4;
		for (int i = 0; i < 20; i++) CHECK(!g4.OnFlip(off, EncodeWord({true, 3840, 2160, ++serial}), t += 16 * kMs).lean);
		auto five = Cfg({{"KYTY_MOVIE_LEAN", "1"}, {"KYTY_MOVIE_LEAN_KEEP_RT", "1920x1080"}, {"KYTY_MOVIE_LEAN_ENTER_FLIPS", "5"}});
		Gate g5;
		int  first = -1;
		for (int i = 0; i < 8 && first < 0; i++)
			if (g5.OnFlip(five, EncodeWord({true, 3840, 2160, ++serial}), t += 16 * kMs).lean) first = i;
		CHECK(first == 4);
	}
	// ---- synthetic streams through the model front and renderer ----
	{
		std::vector<Op> s;
		for (uint32_t f = 0; f < 12; f++) Frame(s, f);
		Movie      off_movie;
		FrontModel off; // KYTY_MOVIE_LEAN unset
		off.Run(s, [&](uint32_t) { return off_movie.Word(); });
		CHECK(off.dropped == 0 && off.r.draws == 12u * 87u && off.r.dispatches == 12u * 4u);
		CHECK(off.r.begins[TgWorld] == 12 && off.r.begins[0xdee9] == 12 && off.r.begins[TgUi] == 12);

		Movie      lean_movie;
		FrontModel on;
		on.cfg = LeanCfg();
		std::vector<bool> lean_frames;
		on.Run(s, [&](uint32_t) { return lean_movie.Word(); }, &lean_frames);
		// frames 0-2 full (the gate arms on flips 0, 1, 2), frames 3-11 lean
		CHECK(lean_frames.size() == 12 && !lean_frames[2] && lean_frames[3] && lean_frames[11]);
		// skipped passes never begin rendering in lean frames: the world, small and depth-only passes begin only in
		// the 3 full frames; the video and UI passes in all 12
		CHECK(on.r.begins[TgWorld] == 3 && on.r.begins[0xdee9] == 3 && on.r.begins[TgSmall] == 3);
		CHECK(on.r.begins[TgVideo] == 12 && on.r.begins[TgUi] == 12);
		CHECK(on.r.draws == 3u * 87u + 9u * 6u && on.bad_drop == 0);
		// every label, fence, write, wait and flip runs exactly as with the switch off, in the same order
		CHECK(on.r.signalled == off.r.signalled);
		// mode 1 without a DROP list keeps every dispatch
		CHECK(on.r.dispatches == off.r.dispatches);
		CHECK(on.tally.kept == 9u * 2u && on.tally.skipped == 9u * 3u);

		// with world compute on DROP: cull and lighting go, video and composite run; labels unchanged
		FrontModel dropcs;
		dropcs.cfg = LeanCfg();
		CHECK(dropcs.cfg.drop.Parse("a1,a2"));
		Movie m3;
		dropcs.Run(s, [&](uint32_t) { return m3.Word(); });
		CHECK(dropcs.r.dispatches == 3u * 4u + 9u * 2u && dropcs.r.signalled == off.r.signalled);
		// whitelist with the video and composite kernels
		FrontModel white;
		white.cfg = LeanCfg("2");
		CHECK(white.cfg.keep.Parse("c1,c2"));
		Movie m4;
		white.Run(s, [&](uint32_t) { return m4.Word(); });
		uint32_t late_world_cs = 0;
		for (size_t i = 3u * 4u; i < white.r.cs_run.size(); i++) late_world_cs += white.r.cs_run[i] == CsCull || white.r.cs_run[i] == CsLight;
		CHECK(white.r.dispatches == 3u * 4u + 9u * 2u && late_world_cs == 0 && white.r.signalled == off.r.signalled);

		// the movie ends after frame 7: the flip ending frame 8 sees it, frame 9 runs the whole graph again, nothing
		// else changes
		Movie      ending;
		FrontModel resume;
		resume.cfg = LeanCfg();
		std::vector<bool> lf;
		resume.Run(s, [&](uint32_t frame) {
			ending.active = frame < 8;
			return ending.Word();
		}, &lf);
		CHECK(lf[8] && !lf[9] && !lf[11]);
		CHECK(resume.r.begins[TgWorld] == 3u + 3u && resume.r.signalled == off.r.signalled);
		// a 2560x1440 movie is not listed: the full graph throughout
		Movie      small;
		small.w = 2560;
		small.h = 1440;
		FrontModel other;
		other.cfg = LeanCfg();
		other.Run(s, [&](uint32_t) { return small.Word(); });
		CHECK(other.dropped == 0 && other.r.begins[TgWorld] == 12);
	}
	// ---- seeded random streams: the invariants hold for any op mix ----
	{
		uint32_t rng      = 7;
		auto     next     = [&] { return rng = rng * 1664525u + 1013904223u, rng >> 8; };
		uint32_t failures = 0;
		for (int run = 0; run < 2000; run++) {
			std::vector<Op> s;
			const uint32_t  frames = 4 + next() % 8;
			for (uint32_t f = 0; f < frames; f++) {
				const uint32_t ops = 5 + next() % 60;
				for (uint32_t i = 0; i < ops; i++) {
					switch (next() % 8) {
						case 0: s.push_back(Dispatch(0xa0 + next() % 4)); break;
						case 1: s.push_back(Label(static_cast<K>(2 + next() % 5), next())); break;
						case 2: s.push_back(Depth(0xf0 + next() % 3)); break;
						case 3: s.push_back(Draw(TgUi, 1920, 1080, 37, VsUi, 0xd0 + next() % 4)); break;
						case 4: s.push_back(Draw(TgVideo, 3840, 2160, 37, VsVideo, PsVideo)); break;
						default:
							s.push_back(Draw(0x10000 + 0x1000 * (next() % 5), 64u << (next() % 4), 64, 37 + next() % 3,
							                 0xf0 + next() % 3, 0xb0 + next() % 3));
							break;
					}
				}
				s.push_back(Label(K::Flip, f));
			}
			Movie a, b;
			b.active = (next() & 1u) != 0;
			FrontModel off, on;
			on.cfg = LeanCfg((next() & 1u) != 0 ? "1" : "2");
			(void)on.cfg.keep.Parse((next() & 1u) != 0 ? "a1,d2" : "");
			(void)on.cfg.drop.Parse((next() & 1u) != 0 ? "a2,d3,f1" : "");
			off.Run(s, [&](uint32_t) { return a.Word(); });
			on.Run(s, [&](uint32_t) { return b.Word(); });
			const bool ok = on.r.signalled == off.r.signalled && on.bad_drop == 0 &&
			                on.r.draws + on.r.dispatches + on.dropped == off.r.draws + off.r.dispatches &&
			                (b.active || on.dropped == 0);
			failures += ok ? 0u : 1u;
		}
		CHECK(failures == 0);
	}
	// ---- the 10 s line ----
	{
		Counters c;
		c.flips          = 300;
		c.lean_flips     = 290;
		c.enters         = 1;
		c.draws_kept     = 1450;
		c.draws_dropped  = 652000;
		c.passes_skipped = 55000;
		c.eop            = 2900;
		c.waits          = 800;
		char line[1024];
		const int n = FormatLine(line, sizeof(line), "10s", {true, 3840, 2160, 9}, Phase::Lean, c);
		CHECK(n > 0 && static_cast<size_t>(n) < sizeof(line));
		CHECK(std::strstr(line, "MovieLean 10s: movie on 3840x2160 (lean), flips 300 lean 290 enter 1 exit 0") == line);
		CHECK(std::strstr(line, "draws kept 1450 dropped 652000 (5.0 / 2248.3 per lean flip)") != nullptr);
		CHECK(std::strstr(line, "passes kept 0 skipped 55000") != nullptr);
		CHECK(std::strstr(line, "labels eop 2900") != nullptr && std::strstr(line, "waits 800 (suspended 0)") != nullptr);
		Counters zero;
		CHECK(FormatLine(line, sizeof(line), "10s", {}, Phase::Off, zero) > 0 &&
		      std::strstr(line, "movie off 0x0 (off)") != nullptr);
	}
	// ---- lean exit settle (cache/supersededImages.h + Settle) ----
	{
		const auto on  = LeanCfg();
		auto       off = on;
		off.settle_ms  = 0;
		CHECK(on.settle_ms == 1000 && on.settle_reads == 0);
		CHECK(Cfg({{"KYTY_MOVIE_LEAN", "2"}, {"KYTY_MOVIE_LEAN_KEEP_RT", "1920x1080"}, {"KYTY_MOVIE_LEAN_SETTLE_READS", "1"}})
		          .settle_reads == 1);
		CHECK(Cfg({{"KYTY_MOVIE_LEAN", "2"}, {"KYTY_MOVIE_LEAN_KEEP_RT", "1920x1080"}, {"KYTY_MOVIE_LEAN_SETTLE_READS", "2"}})
		          .mode == Mode::Off);
		CHECK(Cfg({{"KYTY_MOVIE_LEAN", "1"}, {"KYTY_MOVIE_LEAN_KEEP_RT", "1920x1080"}, {"KYTY_MOVIE_LEAN_SETTLE_MS", "0"}})
		          .settle_ms == 0);
		CHECK(Cfg({{"KYTY_MOVIE_LEAN", "1"}, {"KYTY_MOVIE_LEAN_KEEP_RT", "1920x1080"}, {"KYTY_MOVIE_LEAN_SETTLE_MS", "250"}})
		          .settle_ms == 250);
		CHECK(Cfg({{"KYTY_MOVIE_LEAN", "1"}, {"KYTY_MOVIE_LEAN_KEEP_RT", "1920x1080"},
		           {"KYTY_MOVIE_LEAN_SETTLE_MS", "700000"}})
		          .mode == Mode::Off);
		// Control: no lean, the depth pass disowns the colour image every frame: the constants are clean after the movie.
		const auto control = RunSettleModel(off, false, 400, false);
		CHECK(control.certunclean_after_exit == 0 && !control.stale_read);
		// The bug: the depth pass is dropped while lean, the colour image stays GPU-modified, the CPU reuses M after the
		// movie: every draw reading the constants fails its certificate to the end of the run.
		const auto bug = RunSettleModel(off, true, 400, false);
		CHECK(bug.certunclean_last_100 == 1000 && bug.certunclean_after_exit > 8000 && bug.sweeps == 0);
		CHECK(!bug.stale_read);
		// The CPU already wrote M while lean (the diag's "first seen during the movie"): released at the exit flip.
		const auto during = RunSettleModel(on, true, 200, false);
		CHECK(during.certunclean_after_exit <= 10u && !during.stale_read && during.released >= 1); // the exit frame
		CHECK(during.certunclean_last_100 == 0);
		const auto during_bug = RunSettleModel(off, true, 200, false);
		CHECK(during_bug.certunclean_last_100 == 1000);
		// The CPU writes M after the exit: the next periodic sweep (1 s) releases it.
		const auto fixed = RunSettleModel(on, true, 400, false);
		CHECK(fixed.certunclean_last_100 == 0);
		CHECK(fixed.certunclean_after_exit > 0 && fixed.certunclean_after_exit <= 10u * 44u);
		CHECK(fixed.sweeps >= 20 && fixed.released >= 1 && !fixed.stale_read);
		// Late reuse (the level loads 20 s after the movie).
		const auto late = RunSettleModel(on, true, 387 + 20 * 43, false);
		CHECK(late.certunclean_last_100 == 0 && late.certunclean_after_exit <= 10u * 44u && !late.stale_read);
		const auto late_bug = RunSettleModel(off, true, 387 + 20 * 43, false);
		CHECK(late_bug.certunclean_last_100 == 1000);
		// The compute shader keeps writing the colour image after the movie: each frame's GPU write makes it the owner
		// again before the CPU write supersedes it; the settle never lets a commit take bytes an image still owns.
		const auto live = RunSettleModel(on, true, 400, true);
		CHECK(!live.stale_read);
		// KYTY_IMAGE_GPU_KEEP: a CPU write that keeps the image's other bytes leaves it a source: never released.
		const auto kept = RunSettleModel(on, true, 400, false, true);
		CHECK(!kept.stale_read && kept.certunclean_last_100 == 1000 && kept.released == 0);
		// The rule itself.
		FakeImage img;
		img.gpu_modified = true;
		img.cpu_dirty    = true;
		CHECK(Libs::Graphics::SupersededImages::Superseded(img));
		img.kept = true;
		CHECK(!Libs::Graphics::SupersededImages::Superseded(img)); // kept range: still a source
		img.kept      = false;
		img.cpu_dirty = false;
		CHECK(!Libs::Graphics::SupersededImages::Superseded(img)); // GPU bytes current
		img.cpu_dirty      = true;
		img.depth_id.valid = true;
		CHECK(!Libs::Graphics::SupersededImages::Superseded(img)); // depth: not in the predicate
		img.depth_id.valid = false;
		img.gpu_modified   = false;
		CHECK(!Libs::Graphics::SupersededImages::Superseded(img));
		// Settle schedule: nothing before the first exit, a sweep at the exit flip, none while lean, then every period.
		Settle   st;
		GateStep step;
		CHECK(!st.OnFlip(on, step, 5'000 * kMs));
		step.exited = true;
		CHECK(st.OnFlip(on, step, 6'000 * kMs) && st.Armed());
		step.exited = false;
		CHECK(!st.OnFlip(on, step, 6'500 * kMs));
		CHECK(st.OnFlip(on, step, 7'000 * kMs));
		step.lean = true;
		CHECK(!st.OnFlip(on, step, 9'000 * kMs));
		step.lean = false;
		CHECK(st.OnFlip(on, step, 9'010 * kMs));
		Settle never;
		step.exited = true;
		CHECK(!never.OnFlip(off, step, 1'000 * kMs) && !never.Armed());
	}
	// ---- the 10 s line: settle part ----
	{
		Counters c;
		c.settle_sweeps = 12;
		c.settle_images = 3;
		c.settle_bytes  = 3u << 20u;
		char line[1024];
		(void)FormatLine(line, sizeof(line), "10s", {}, Phase::Off, c);
		CHECK(std::strstr(line, "| settle sweeps 12 released 3 images (3072 KiB), published 0 reads") != nullptr);
	}
	// ---- the settle's refused-read set (buffer GPU-dirty / pending publication reads to publish) ----
	{
		UncleanReads set;
		set.Add(0x40'8002'1320u, 0x20);
		set.Add(0x40'8002'1340u, 0x20); // same 4 KiB page: once
		set.Add(0x40'8002'2000u, 0x40);
		set.Add(0x40'8002'3000u, 0);    // empty: ignored
		CHECK(set.Count() == 2);
		std::vector<std::pair<uint64_t, uint64_t>> got;
		set.Take([&](uint64_t b, uint64_t n) { got.emplace_back(b, n); });
		CHECK(got.size() == 2 && got[0].first == 0x40'8002'1320u && got[0].second == 0x20 &&
		      got[1].first == 0x40'8002'2000u && got[1].second == 0x40);
		CHECK(set.Count() == 0);
		for (uint64_t i = 0; i < 100; i++) set.Add(0x1000u * (i + 1u), 8);
		CHECK(set.Count() == UncleanReads::Capacity);
		size_t n = 0;
		set.Take([&](uint64_t, uint64_t) { n++; });
		CHECK(n == UncleanReads::Capacity && set.Count() == 0);
		// The model's buffer case: a range left GPU-dirty with no writer stays refused every frame until a sweep
		// publishes it (the publication makes the backing current: the dirty mark goes), once per sweep at most.
		bool     dirty = true;
		uint32_t refused = 0, published = 0;
		Settle   st;
		GateStep step;
		step.exited = true;
		uint64_t now = 0;
		for (uint32_t f = 0; f < 200; f++) {
			if (dirty) {
				refused++;
				set.Add(0x40'8002'1320u, 0x20);
			}
			now += 23 * kMs;
			if (st.OnFlip(LeanCfg(), step, now)) {
				set.Take([&](uint64_t, uint64_t) {
					published++;
					dirty = false;
				});
			}
			step.exited = false;
		}
		CHECK(refused == 1 && published == 1 && !dirty);
	}
	// ---- buffer settle (cache/settleBufferBytes.h; KYTY_MOVIE_LEAN_SETTLE_BUFFERS) ----
	{
		namespace SB = Libs::Graphics::SettleBufferBytes;
		CHECK(LeanCfg("2").settle_buffers == 0 && LeanCfg().settle_buffers == 0); // opt-in
		CHECK(Cfg({{"KYTY_MOVIE_LEAN", "2"}, {"KYTY_MOVIE_LEAN_KEEP_RT", "1920x1080"}, {"KYTY_MOVIE_LEAN_SETTLE_BUFFERS", "2"}})
		          .settle_buffers == 2);
		CHECK(Cfg({{"KYTY_MOVIE_LEAN", "2"}, {"KYTY_MOVIE_LEAN_KEEP_RT", "1920x1080"}, {"KYTY_MOVIE_LEAN_SETTLE_BUFFERS", "0"}})
		          .settle_buffers == 0);
		CHECK(Cfg({{"KYTY_MOVIE_LEAN", "2"}, {"KYTY_MOVIE_LEAN_KEEP_RT", "1920x1080"}, {"KYTY_MOVIE_LEAN_SETTLE_BUFFERS", "1"}})
		          .settle_buffers == 1);
		CHECK(Cfg({{"KYTY_MOVIE_LEAN", "2"}, {"KYTY_MOVIE_LEAN_KEEP_RT", "1920x1080"}, {"KYTY_MOVIE_LEAN_SETTLE_BUFFERS", "3"}})
		          .mode == Mode::Off);
		// The rule on single pages.
		SB::Page stuck;
		stuck.dirty_bytes = stuck.tracker_gpu = stuck.writer_done = true;
		CHECK(SB::Decide(stuck, true) == SB::Action::Publish);
		CHECK(SB::Decide(stuck, false) == SB::Action::Keep); // mode 1: GPU-owned bytes are never dropped
		auto p = stuck;
		p.written_since_last = true; // the title still writes it (or the previous sweep did not watch it)
		CHECK(SB::Decide(p, true) == SB::Action::Keep);
		p                     = stuck;
		p.publication_pending = true;
		CHECK(SB::Decide(p, true) == SB::Action::Keep);
		p                  = stuck;
		p.readback_pending = true;
		CHECK(SB::Decide(p, true) == SB::Action::Keep);
		p                   = stuck;
		p.unbounded_pending = true;
		CHECK(SB::Decide(p, true) == SB::Action::Keep);
		p             = stuck;
		p.writer_done = false;
		CHECK(SB::Decide(p, true) == SB::Action::Keep);
		p            = stuck;
		p.image_over = true;
		CHECK(SB::Decide(p, true) == SB::Action::Keep);
		p             = stuck;
		p.dirty_bytes = false;
		CHECK(SB::Decide(p, true) == SB::Action::Keep);
		SB::Page orphan; // GPU-dirty marks on a page the CPU owns
		orphan.dirty_bytes = orphan.tracker_cpu = orphan.writer_done = orphan.written_since_last = true;
		CHECK(SB::Decide(orphan, false) == SB::Action::Drop && SB::Decide(orphan, true) == SB::Action::Drop);
		p                     = orphan;
		p.publication_pending = true; // its old bytes are still on their way to the backing
		CHECK(SB::Decide(p, true) == SB::Action::Keep);
		p             = orphan;
		p.tracker_cpu = false; // clean (neither CPU- nor GPU-owned): not "the CPU wrote it since"
		CHECK(SB::Decide(p, true) == SB::Action::Keep);
		p.written_since_last = false; // ... nor a GPU-owned page to publish, even when quiet
		CHECK(SB::Decide(p, true) == SB::Action::Keep);
		CHECK(std::strcmp(SB::ActionName(SB::Action::Publish), "publish") == 0);
		// StuckWatch: quiet only when the previous sweep watched the page and no GPU write registered over it since.
		SB::StuckWatch w;
		const uint64_t pages[] = {0x40'8002'1320u, 0x40'8002'1fffu, 0x40'8002'4000u};
		CHECK(!w.Quiet(0x40'8002'1000u)); // unwatched counts as written
		w.Reset(pages, 3, 0x1000);
		CHECK(w.Count() == 2 && w.Quiet(0x40'8002'1000u) && w.Quiet(0x40'8002'4000u));
		w.NoteWrite(0x40'8000'0000u, 0x2'0000u); // a write ending right below the pages
		CHECK(w.Quiet(0x40'8002'1000u));
		w.NoteWrite(0x40'8002'4ff0u, 0x20); // overlaps the second page only
		CHECK(w.Quiet(0x40'8002'1000u) && !w.Quiet(0x40'8002'4000u));
		w.NoteWrite(0x40'8000'0000u, 0x19'0000u); // the whole-buffer binding
		CHECK(!w.Quiet(0x40'8002'1000u));
		w.NoteWrite(UINT64_MAX - 8, 64); // wraps: never crashes, marks nothing new
		w.Reset(nullptr, 0, 0x1000);
		CHECK(w.Empty() && !w.Quiet(0x40'8002'1000u));
		std::vector<uint64_t> many;
		for (uint64_t i = 0; i < 100; i++) many.push_back(0x1000u * (i + 1u));
		w.Reset(many.data(), many.size(), 0x1000);
		CHECK(w.Count() == SB::StuckWatch::Capacity);
		// PublishQueue: bounded, no duplicates, Retry kept for MaxAttempts passes.
		SB::PublishQueue q;
		CHECK(q.Push(0x1000) && !q.Push(0x1000) && q.Push(0x2000) && q.Count() == 2);
		uint32_t offered = 0;
		CHECK(q.Offer([&](uint64_t page) {
			offered++;
			return page == 0x1000 ? SB::PublishQueue::Result::Issued : SB::PublishQueue::Result::Retry;
		}) == 1);
		CHECK(offered == 2 && q.Count() == 1);
		for (uint32_t i = 0; i < SB::PublishQueue::MaxAttempts; i++) {
			(void)q.Offer([](uint64_t) { return SB::PublishQueue::Result::Retry; });
		}
		CHECK(q.Empty() && q.Dropped() == 1);
		for (uint64_t i = 0; i < 100; i++) (void)q.Push(0x1000u * (i + 1u));
		CHECK(q.Count() == SB::PublishQueue::Capacity);
		(void)q.Offer([](uint64_t) { return SB::PublishQueue::Result::Drop; });
		CHECK(q.Empty());
		// The model. Control: no lean, D's read drains the window after W's last binding: clean after the movie.
		using BufModel::Run;
		using BufModel::Scenario;
		Scenario sc;
		sc.lean          = false;
		sc.buffers       = 0;
		const auto ctrl  = Run(sc);
		CHECK(ctrl.certunclean_after_exit == 0 && !ctrl.stale_read);
		// The bug: D dropped while lean, W kept: S stays GPU-dirty from W's last binding to the end of the run.
		sc.lean          = true;
		const auto bug   = Run(sc);
		CHECK(bug.certunclean_last_100 == 1000 && bug.certunclean_after_exit > 8000 && !bug.stale_read);
		// The fix: refused at the exit sweep (kept: the sweep before did not watch it), quiet for one interval, published
		// at the next sweep, clean once the copy lands (one interval + 2 frames after the exit).
		sc.buffers       = 2;
		const auto fix   = Run(sc);
		CHECK(fix.certunclean_last_100 == 0 && !fix.stale_read && !fix.overlap);
		CHECK(fix.certunclean_after_exit > 0 && fix.certunclean_after_exit <= 10u * (44u + 3u));
		CHECK(fix.queued == 1 && fix.copies == 1 && fix.drops == 0 && fix.clean_from <= 387u + 44u + 3u);
		// Mode 1 of the switch (drop only): GPU-owned bytes are never dropped, so the stuck page stays.
		sc.buffers       = 1;
		const auto drop1 = Run(sc);
		CHECK(drop1.certunclean_last_100 == 1000 && drop1.drops == 0 && drop1.copies == 0 && !drop1.stale_read);
		// The CPU owns the page since W's binding (its byte marks lag): dropped at the exit sweep.
		sc.orphan          = true;
		const auto orph1   = Run(sc);
		CHECK(orph1.drops == 1 && orph1.certunclean_after_exit <= 10u && orph1.certunclean_last_100 == 0);
		CHECK(!orph1.stale_read && orph1.copies == 0);
		sc.buffers         = 2;
		const auto orph2   = Run(sc);
		CHECK(orph2.drops == 1 && orph2.copies == 0 && !orph2.stale_read && orph2.certunclean_last_100 == 0);
		sc.buffers         = 0;
		const auto orph0   = Run(sc);
		CHECK(orph0.certunclean_last_100 == 1000 && !orph0.stale_read);
		// GPU-pending ranges are never touched: W keeps writing after the movie (every 20 frames) ...
		sc                 = Scenario {};
		sc.live_writer     = true;
		const auto live    = Run(sc);
		CHECK(live.copies == 0 && live.drops == 0 && !live.stale_read && live.certunclean_last_100 == 1000);
		// ... a publication of older bytes is in flight until 200 frames after the movie: kept until it lands, then
		// published (no second publication of the same bytes in flight).
		sc                 = Scenario {};
		sc.slow_pub        = true;
		const auto slow    = Run(sc);
		CHECK(!slow.overlap && !slow.stale_read && slow.copies == 1 && slow.certunclean_last_100 == 0);
		CHECK(slow.clean_from > 579u && slow.clean_from <= 579u + 44u + 3u);
		// ... the GPU runs 100 frames behind: not published before the writer completed.
		sc                 = Scenario {};
		sc.gpu_latency     = 100;
		const auto behind  = Run(sc);
		CHECK(!behind.stale_read && behind.copies == 1 && behind.clean_from > 380u + 100u);
		// Rule mutations, each caught by a property of the model.
		uint32_t caught = 0;
		{
			Scenario m;
			m.decide = BufModel::DropAnyTracker; // GPU-owned bytes dropped: the reads take the guest's old bytes
			caught += Run(m).stale_read ? 1u : 0u;
		}
		{
			Scenario m;
			m.live_writer = true;
			m.decide      = BufModel::PublishUnwatched; // no stuck interval: a page the title writes is copied anyway
			caught += Run(m).copies > 0 ? 1u : 0u;
		}
		{
			Scenario m;
			m.slow_pub = true;
			m.decide   = BufModel::IgnorePending; // a second publication of the same bytes while one is in flight
			caught += Run(m).overlap ? 1u : 0u;
		}
		{
			Scenario m;
			m.orphan = true;
			m.decide = BufModel::CpuPageAsGpu; // the GPU's old bytes published over the CPU's newer ones
			caught += Run(m).stale_read ? 1u : 0u;
		}
		CHECK(caught == 4);
		// The 10 s line: buffer part.
		Counters c;
		c.settle_sweeps        = 3;
		c.settle_buffer_pages  = 5;
		c.settle_buffer_drops  = 1;
		c.settle_buffer_bytes  = 8192;
		c.settle_buffer_queued = 2;
		c.settle_buffer_copies = 2;
		char line[1024];
		(void)FormatLine(line, sizeof(line), "10s", {}, Phase::Off, c);
		CHECK(std::strstr(line, "| buffers: refused pages 5, dropped 1 (8 KiB), queued 2, copied 2") != nullptr);
	}
	// ---- KYTY_CERT_UNCLEAN_DIAG tally (drawPrep/certUncleanDiag.h) ----
	{
		namespace D = Libs::Graphics::DrawPrep::CertUncleanDiag;
		D::Tally t;
		for (int i = 0; i < 50; i++) {
			t.Note(0x10'0001'0040u + static_cast<uint64_t>(i) * 64u, 64, D::Image, 1000);
		}
		for (int i = 0; i < 20; i++) {
			t.Note(0x20'0000'0000u, 256, D::Dirty | D::Publication, 2000);
		}
		t.Note(0x30'0000'0000u, 16, 0, 3000);
		CHECK(t.Failures() == 71);
		CHECK(t.ByReason(D::Image) == 50 && t.ByReason(D::Dirty | D::Publication) == 20 && t.ByReason(0) == 1);
		auto top = t.Top(2);
		CHECK(top.size() == 2 && t.Blocks() == 3);
		CHECK(top[0].block == (0x10'0001'0040u >> 16u) && top[0].count == 50 && top[0].reasons == D::Image &&
		      top[0].begin == 0x10'0001'0040u && top[0].size == 64 && top[0].first_seen == 1000);
		CHECK(top[1].count == 20 && std::strcmp(D::ReasonName(top[1].reasons), "dirty|pub") == 0);
		CHECK(std::strcmp(D::ReasonName(0), "clean-now") == 0);
		// a new window keeps the age of a block it sees again
		t.ResetWindow();
		CHECK(t.Failures() == 0 && t.Blocks() == 0);
		t.Note(0x10'0001'0000u, 8, D::Image, 9000);
		top = t.Top(8);
		CHECK(top.size() == 1 && top[0].first_seen == 1000 && top[0].count == 1);
	}
	std::printf("movie_lean_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
