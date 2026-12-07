// KYTY_CERT_SETTLE unit test (renderer/drawPrep/certSettle.h + cache/settleBufferBytes.h, header only; a synthetic
// buffer-ownership model, no GPU, no title data).
// Standalone:
//   clang++ -std=c++20 -O1 -g -fsanitize=address,undefined -Isrc tests/CertSettleTests.cpp -o /tmp/cert_settle_tests
// CMake target: cert_settle_tests.
//
// The model: one buffer of 8 tracker pages of per-draw constants (two 4-page drain windows). Draws read constants the
// CPU wrote at load and never rewrites (pages 0-2, window 0) and constants next to the CPU's per-frame writes (page 6,
// window 1). A compute shader W binds the whole buffer writable (every byte marked GPU-dirty, every tracker page
// GPU-owned) but writes only the pages of `w_writes`. The CPU writes page 5 every frame: its write fault drains
// (publishes) window 1. Nothing drains window 0, so without a settle its pages stay refused to the end of the run (the
// sticky certunclean mode). A read the predicates call clean while the guest bytes are not the newest is a stale read.
#include "graphics/host_gpu/renderer/cache/settleBufferBytes.h"
#include "graphics/host_gpu/renderer/drawPrep/certSettle.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace CS = Libs::Graphics::CertSettle;
namespace SB = Libs::Graphics::SettleBufferBytes;

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                                                   \
	do {                                                                                           \
		g_checks++;                                                                                \
		if (!(c)) {                                                                                \
			g_failed++;                                                                            \
			std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c);                              \
		}                                                                                          \
	} while (0)

static std::map<std::string, std::string> g_env;
static CS::Config                         Cfg(std::map<std::string, std::string> env) {
    g_env = std::move(env);
    return CS::ParseConfig([](const char* name) -> const char* {
        const auto it = g_env.find(name);
        return it == g_env.end() ? nullptr : it->second.c_str();
    });
}

namespace Model {
using DecideFn = SB::Action (*)(const SB::Page&, bool);
enum class Trk : uint8_t { Clean, Cpu, Gpu };
constexpr uint32_t Pages     = 8;
constexpr uint32_t Window    = 4; // pages per drain window
constexpr uint64_t Base      = 0x40'8000'0000ull;
constexpr uint64_t PageBytes = 0x1000;
constexpr uint64_t FrameNs   = 16'666'667;

struct Pub {
	uint32_t land = 0, ver = 0, issue_tick = 0;
};
struct PageM {
	Trk              trk   = Trk::Cpu;
	bool             dirty = false;
	uint32_t         write_tick = 0, done_frame = 0; // newest GPU write registration (frame + 1), its completion frame
	uint32_t         guest_ver = 1, gpu_ver = 1, newest_ver = 1;
	std::vector<Pub> flight; // publications in flight
};
struct Scenario {
	uint32_t              mode        = 2;
	uint32_t              period_ms   = 100;
	uint32_t              frames      = 1200;
	std::vector<uint32_t> w_frames    = {100}; // frames W binds the buffer
	uint32_t              w_every     = 0;     // and every N frames from w_from (0: no)
	uint32_t              w_from      = 0;
	uint32_t              w_writes    = 0x1;   // pages W really writes (bit mask)
	uint32_t              gpu_latency = 1;     // frames from a write's registration to its completion
	std::vector<uint32_t> reads       = {0, 1, 2, 6};
	uint32_t              orphan_page = UINT32_MAX; // the CPU rewrites it at orphan_frame through a path that keeps the marks
	uint32_t              orphan_frame = 0;
	uint32_t              slow_pub_frame = UINT32_MAX; // a CP readback of page 1 issued then, landing 100 frames later
	DecideFn              decide       = nullptr;
	uint32_t              min_quiet    = 1; // nps5 ryvx: KYTY_CERT_SETTLE_QUIET
	uint32_t              track_page   = UINT32_MAX; // copies of this page are counted in Out::track_copies
};
struct Out {
	uint64_t certunclean = 0, last_100 = 0, after_first_bind = 0, refused_frames_after_bind = 0;
	uint32_t clean_from = 0;        // first frame from which every read held to the end
	uint32_t copies = 0, drops = 0, sweeps = 0;
	uint32_t first_copy_frame = UINT32_MAX;
	uint32_t track_copies = 0;
	bool     stale_read = false, overlap = false, copy_before_done = false;
};
static SB::Action RealDecide(const SB::Page& p, bool publish) {
	return SB::Decide(p, publish);
}
static uint64_t Addr(uint32_t page) {
	return Base + uint64_t {page} * PageBytes;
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
}
static bool WBinds(const Scenario& sc, uint32_t f) {
	for (const auto w: sc.w_frames) {
		if (w == f) return true;
	}
	return sc.w_every != 0 && f >= sc.w_from && (f - sc.w_from) % sc.w_every == 0;
}
static Out Run(const Scenario& sc) {
	const auto decide = sc.decide != nullptr ? sc.decide : RealDecide;
	CS::Config cfg;
	cfg.mode      = sc.mode;
	cfg.period_ms = sc.period_ms;
	std::array<PageM, Pages> pg {};
	CS::RefusedPages        refused;
	CS::Schedule            schedule;
	SB::StuckWatch          watch;
	SB::PublishQueue        queue;
	Out                     out;
	uint64_t                now          = 0;
	uint32_t                last_unclean = 0;
	bool                    any_unclean  = false;
	uint32_t                first_bind   = UINT32_MAX;
	for (uint32_t f = 0; f < sc.frames; f++) {
		const uint32_t tick = f + 1;
		for (auto& p: pg) Land(p, f, false);
		// W: a writable binding of the whole buffer (CPU-dirty bytes uploaded first); it writes only w_writes.
		if (WBinds(sc, f)) {
			first_bind = first_bind == UINT32_MAX ? f : first_bind;
			for (uint32_t i = 0; i < Pages; i++) {
				auto& p = pg[i];
				if (p.trk == Trk::Cpu) p.gpu_ver = p.guest_ver;
				p.trk        = Trk::Gpu;
				p.dirty      = true;
				p.write_tick = tick;
				p.done_frame = f + sc.gpu_latency;
				if ((sc.w_writes >> i) & 1u) p.newest_ver = p.gpu_ver = p.newest_ver + 1;
			}
			watch.NoteWrite(Base, Pages * PageBytes);
		}
		// A command-processor readback of page 1 (an earlier reader), landing late.
		if (f == sc.slow_pub_frame && pg[1].dirty) {
			pg[1].flight.push_back({f + 100, pg[1].gpu_ver, tick});
			pg[1].dirty = false;
		}
		// The CPU's per-frame constants on page 5: a write fault on GPU-owned bytes drains window 1 first.
		{
			auto&      p5 = pg[5];
			const auto w0 = (5 / Window) * Window;
			if (p5.trk == Trk::Gpu || p5.dirty) {
				for (uint32_t i = w0; i < w0 + Window; i++) {
					auto& q = pg[i];
					Land(q, f, true);
					if (q.dirty) {
						q.guest_ver = q.gpu_ver;
						q.dirty     = false;
					}
					if (q.trk == Trk::Gpu) q.trk = Trk::Clean;
				}
			}
			p5.trk        = Trk::Cpu;
			p5.newest_ver = p5.guest_ver = p5.newest_ver + 1;
		}
		if (f == sc.orphan_frame && sc.orphan_page < Pages) { // new CPU bytes; the byte marks lag behind the tracker
			auto& p      = pg[sc.orphan_page];
			Land(p, f, true);
			p.trk        = Trk::Cpu;
			p.newest_ver = p.guest_ver = p.newest_ver + 1;
		}
		// The draws (one certified read each): a refused read takes the serial path and is noted.
		bool frame_unclean = false;
		for (const auto r: sc.reads) {
			const auto& p     = pg[r];
			const bool  clean = !p.dirty && p.flight.empty();
			if (clean && p.guest_ver != p.newest_ver) out.stale_read = true;
			if (!clean) {
				frame_unclean = true;
				out.certunclean++;
				if (f + 100 >= sc.frames) out.last_100++;
				if (f >= first_bind) out.after_first_bind++;
				if (cfg.On()) (void)refused.Add(Addr(r) + 0x40);
			}
		}
		if (frame_unclean) {
			last_unclean = f;
			any_unclean  = true;
			if (f >= first_bind) out.refused_frames_after_bind++;
		}
		// The submission: queued pages become eager readbacks (BufferCache::TryIssueEagerReadback's rules).
		out.copies += queue.Offer([&](uint64_t addr) {
			const auto i = static_cast<uint32_t>((addr - Base) / PageBytes);
			auto&      p = pg[i];
			if (!p.dirty) return SB::PublishQueue::Result::Drop;
			if (p.write_tick >= tick) return SB::PublishQueue::Result::Retry; // writer in this recording
			if (p.trk != Trk::Gpu) return SB::PublishQueue::Result::Drop;
			if (!p.flight.empty()) out.overlap = true; // a second publication of the same bytes in flight
			if (f < p.done_frame) out.copy_before_done = true;
			// Queued after the writer: lands once the writer and this copy completed.
			p.flight.push_back({(f > p.done_frame ? f : p.done_frame) + 1, p.gpu_ver, tick});
			p.dirty = false;
			if (i == sc.track_page) out.track_copies++;
			if (out.first_copy_frame == UINT32_MAX) out.first_copy_frame = f;
			return SB::PublishQueue::Result::Issued;
		});
		// The flip: the sweep (CommandProcessor::ExecFlip -> BufferCache::SettleRefusedPages).
		now += FrameNs;
		const auto due = schedule.OnFlip(cfg, now);
		if (due.buffers) {
			out.sweeps++;
			std::array<uint64_t, CS::RefusedPages::Capacity> pages {};
			const auto                                         count = refused.Take(pages);
			std::array<uint64_t, SB::StuckWatch::Capacity>     kept {};
			size_t                                             kept_count = 0;
			for (size_t k = 0; k < count; k++) {
				const auto page = pages[k];
				const auto i    = static_cast<uint32_t>((page - Base) / PageBytes);
				auto&      p    = pg[i];
				SB::Page   s;
				s.dirty_bytes         = p.dirty;
				s.tracker_gpu         = p.trk == Trk::Gpu;
				s.tracker_cpu         = p.trk == Trk::Cpu;
				s.publication_pending = !p.flight.empty();
				s.writer_done         = f >= p.done_frame;
				s.written_since_last  = watch.QuietStreak(page) < (sc.min_quiet < 1 ? 1u : sc.min_quiet);
				const auto a          = decide(s, cfg.mode == 2);
				if (a == SB::Action::Drop) {
					p.dirty = false;
					out.drops++;
				} else if (a == SB::Action::Publish) {
					(void)queue.Push(page);
				} else if (s.dirty_bytes) {
					kept[kept_count++] = page;
				}
			}
			watch.Reset(kept.data(), kept_count, PageBytes);
		}
	}
	out.clean_from = !any_unclean ? 0 : last_unclean + 1;
	return out;
}
// Rule mutations: each must break a property of the model.
static SB::Action DropAnyTracker(const SB::Page& p, bool publish) { // drops GPU-owned marks too (no copy)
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
static SB::Action IgnoreRunning(const SB::Page& p, bool publish) { // a running writer counts as done
	auto q        = p;
	q.writer_done = true;
	return SB::Decide(q, publish);
}
static SB::Action NeverPublish(const SB::Page& p, bool) { // the lean-only behaviour: steady state never copies
	return SB::Decide(p, false);
}
} // namespace Model

// ---- nps5 rylean3: the drain-window settle (KYTY_SETTLE_WINDOW_KB; settleBufferBytes.h SweepWindows) ----
// A second buffer-ownership model at drain-window scale: cache buffer A (200 pages = window 0 of 128 pages and most of
// window 1) holds per-draw constants; cache buffer B (56 pages) is A's neighbour inside A's second 512 KiB window. A
// compute shader binds A (and B) writable whole at `bind` and writes none of the constants: every page GPU-dirty and
// GPU-owned, nothing drains them (the lean movie dropped the readers whose drains would have). 100 draws read three
// constant pages each; a refused draw notes only its first refused read (FirstUncleanRead), at most 64 pages a sweep.
// The sweep runs every flip (KYTY_CERT_SETTLE_MS 10). Optional: a page a pass rewrites every other frame, a page a
// GPU-modified image covers, a page the CPU rewrites through a path that leaves the byte marks behind. Properties: no
// stale read, no overlapping publications, no copy before the writer completed, B never published through A's
// window, the every-other-frame page and the image page never published.
namespace WModel {
using Trk                    = Model::Trk;
constexpr uint64_t Base      = 0x40'8000'0000ull; // 512 KiB aligned
constexpr uint64_t PageBytes = 0x1000;
constexpr uint32_t APages    = 200;
constexpr uint32_t BPages    = 56;
constexpr uint32_t Pages     = APages + BPages;
struct Pg: Model::PageM {
	bool image = false; // a GPU-modified image covers the page
};
struct Sc {
	uint64_t window_kb      = 512;
	uint32_t win_quiet      = 2;
	uint32_t max_pages      = 256;
	uint32_t max_age        = 64;
	uint32_t min_quiet      = 1;
	uint32_t frames         = 260;
	uint32_t bind           = 100;
	uint32_t gpu_latency    = 1;
	uint32_t reads_per_draw = 3;
	uint32_t draws          = 100;
	uint32_t pingpong       = UINT32_MAX; // rewritten every other frame from `bind` (never read)
	uint32_t image_page     = UINT32_MAX; // a GPU-modified image covers it (never read)
	uint32_t cpu_page       = UINT32_MAX; // the CPU rewrites it at cpu_frame; the byte marks lag (never read)
	uint32_t cpu_frame      = 0;
	bool     bind_b         = true;
	// Mutations (each must break a property).
	bool owner_ignored = false; // the window is not clamped to the page's cache buffer
	bool quiet_ignored = false; // window pages need no quiet interval
	bool image_ignored = false; // a GPU-modified image over a window page is ignored
};
struct Out {
	uint64_t certunclean = 0;
	uint32_t refused_frames = 0, clean_from = 0, copies = 0, b_copies = 0, pp_copies = 0, img_copies = 0;
	uint64_t windows = 0, window_queued = 0, window_dropped = 0, window_pages = 0, capped = 0, max_watched = 0;
	bool     stale = false, overlap = false, before_done = false, cpu_page_clean = false;
};
static uint64_t Addr(uint32_t page) {
	return Base + uint64_t {page} * PageBytes;
}
static uint32_t Index(uint64_t addr) {
	return static_cast<uint32_t>((addr - Base) / PageBytes);
}
// The readable constant pages: A without the pages 120..127 and 190..199 (the special pages live there).
static std::vector<uint32_t> Readable() {
	std::vector<uint32_t> l;
	for (uint32_t i = 0; i < APages; i++) {
		if ((i < 120) || (i >= 128 && i < 190)) l.push_back(i);
	}
	return l;
}
static Out Run(const Sc& sc) {
	const auto            readable = Readable();
	std::array<Pg, Pages> pg {};
	CS::RefusedPages      refused;
	SB::StuckWatch        watch;
	SB::PublishQueue      queue;
	SB::WindowWatch       wwatch;
	SB::BasicPublishQueue<512> wqueue;
	SB::WindowConfig      wcfg;
	wcfg.window_bytes = sc.window_kb * 1024u;
	wcfg.quiet        = sc.win_quiet;
	wcfg.max_pages    = sc.max_pages;
	wcfg.max_age      = sc.max_age;
	if (sc.image_page < Pages) pg[sc.image_page].image = true;
	Out      out;
	uint32_t last_unclean = 0;
	bool     any          = false;
	const auto gpu_write  = [&](uint32_t i, uint32_t f, uint32_t tick, bool writes) {
		auto& p = pg[i];
		if (p.trk == Trk::Cpu) p.gpu_ver = p.guest_ver;
		p.trk        = Trk::Gpu;
		p.dirty      = true;
		p.write_tick = tick;
		p.done_frame = f + sc.gpu_latency;
		if (writes) p.newest_ver = p.gpu_ver = p.newest_ver + 1;
		watch.NoteWrite(Addr(i), PageBytes);
		wwatch.NoteWrite(Addr(i), PageBytes);
	};
	for (uint32_t f = 0; f < sc.frames; f++) {
		const uint32_t tick = f + 1;
		for (auto& p: pg) Model::Land(p, f, false);
		if (f == sc.bind) {
			for (uint32_t i = 0; i < (sc.bind_b ? Pages : APages); i++) gpu_write(i, f, tick, false);
		}
		if (sc.pingpong < Pages && f >= sc.bind && (f - sc.bind) % 2 == 0) gpu_write(sc.pingpong, f, tick, true);
		if (sc.cpu_page < Pages && f == sc.cpu_frame) {
			auto& p = pg[sc.cpu_page];
			Model::Land(p, f, true);
			p.trk        = Trk::Cpu;
			p.newest_ver = p.guest_ver = p.newest_ver + 1;
		}
		bool frame_unclean = false;
		for (uint32_t d = 0; d < sc.draws; d++) {
			bool noted = false;
			for (uint32_t k = 0; k < sc.reads_per_draw; k++) {
				const auto  i     = readable[(d * 2u + k * 61u) % readable.size()];
				const auto& p     = pg[i];
				const bool  clean = !p.dirty && p.flight.empty();
				if (clean && p.guest_ver != p.newest_ver) out.stale = true;
				if (!clean && !noted) {
					noted = true;
					(void)refused.Add(Addr(i) + 0x20);
				}
			}
			if (noted) {
				out.certunclean++;
				frame_unclean = true;
			}
		}
		if (frame_unclean) {
			out.refused_frames++;
			last_unclean = f;
			any          = true;
		}
		const auto issue = [&](uint64_t addr) {
			const auto i = Index(addr);
			auto&      p = pg[i];
			if (!p.dirty) return SB::PublishResult::Drop;
			if (p.write_tick >= tick) return SB::PublishResult::Retry;
			if (p.trk != Trk::Gpu) return SB::PublishResult::Drop;
			if (!p.flight.empty()) out.overlap = true;
			if (f < p.done_frame) out.before_done = true;
			p.flight.push_back({(f > p.done_frame ? f : p.done_frame) + 1, p.gpu_ver, tick});
			p.dirty = false;
			out.copies++;
			out.b_copies += i >= APages ? 1u : 0u;
			out.pp_copies += i == sc.pingpong ? 1u : 0u;
			out.img_copies += i == sc.image_page ? 1u : 0u;
			return SB::PublishResult::Issued;
		};
		(void)queue.Offer(issue);
		(void)wqueue.Offer(issue);
		// The sweep (BufferCache::SettleRefusedPages), every flip.
		std::array<uint64_t, CS::RefusedPages::Capacity> pages {};
		const auto                                         count = refused.Take(pages);
		std::array<uint64_t, SB::StuckWatch::Capacity>     kept {};
		size_t                                             kept_count = 0;
		std::vector<uint64_t>                              stuck_pages;
		const auto facts = [&](uint32_t i, bool written) {
			const auto& p = pg[i];
			SB::Page    s;
			s.dirty_bytes         = p.dirty;
			s.tracker_gpu         = p.trk == Trk::Gpu;
			s.tracker_cpu         = p.trk == Trk::Cpu;
			s.publication_pending = !p.flight.empty();
			s.writer_done         = f >= p.done_frame;
			s.written_since_last  = written;
			s.image_over          = p.image;
			return s;
		};
		for (size_t k = 0; k < count; k++) {
			const auto page = pages[k] & ~(PageBytes - 1);
			const auto i    = Index(page);
			const auto st   = facts(i, SB::RefusedQuietStreak(watch, wwatch, page) < sc.min_quiet);
			if (SB::ExpandsWindow(st)) stuck_pages.push_back(page);
			const auto a = SB::Decide(st, true);
			if (a == SB::Action::Drop) {
				pg[i].dirty = false;
			} else if (a == SB::Action::Publish) {
				(void)queue.Push(page);
			} else if (st.dirty_bytes) {
				kept[kept_count++] = page;
			}
		}
		watch.Reset(kept.data(), kept_count, PageBytes);
		std::vector<uint64_t> refused_list;
		for (size_t k = 0; k < count; k++) refused_list.push_back(pages[k] & ~(PageBytes - 1));
		const auto r = SB::SweepWindows(
		    wcfg, wwatch, std::span<const uint64_t> {refused_list.data(), refused_list.size()}, PageBytes,
		    [&](uint64_t page) { return std::find(stuck_pages.begin(), stuck_pages.end(), page) != stuck_pages.end(); },
		    [&](uint64_t page, SB::Span& span) {
			    const auto i = Index(page);
			    if (sc.owner_ignored) {
				    span = {Base, Base + Pages * PageBytes};
			    } else {
				    span = i < APages ? SB::Span {Base, Addr(APages)} : SB::Span {Addr(APages), Addr(Pages)};
			    }
			    return true;
		    },
		    [&](const SB::Span& span, auto&& fn) {
			    for (uint64_t a = span.begin; a < span.end; a += PageBytes) {
				    if (pg[Index(a)].dirty) fn(a);
			    }
		    },
		    [&](uint64_t page, bool written) {
			    auto st = facts(Index(page), sc.quiet_ignored ? false : written);
			    if (sc.image_ignored) st.image_over = false;
			    return st;
		    },
		    [&](uint64_t page, SB::Action a) {
			    if (a == SB::Action::Drop) {
				    pg[Index(page)].dirty = false;
				    return true;
			    }
			    return wqueue.Push(page);
		    });
		out.windows += r.windows;
		out.window_queued += r.queued;
		out.window_dropped += r.dropped;
		out.window_pages += r.pages;
		out.capped += r.capped;
		out.max_watched = std::max<uint64_t>(out.max_watched, wwatch.Count());
	}
	if (sc.cpu_page < Pages) {
		const auto& p      = pg[sc.cpu_page];
		out.cpu_page_clean = !p.dirty && p.guest_ver == p.newest_ver;
	}
	out.clean_from = any ? last_unclean + 1 : 0;
	return out;
}
static bool Sound(const Out& o) {
	return !o.stale && !o.overlap && !o.before_done && o.b_copies == 0 && o.pp_copies == 0 && o.img_copies == 0;
}
} // namespace WModel

int main() {
	// ---- switches ----
	{
		CHECK(!Cfg({}).On());
		CHECK(Cfg({}).period_ms == 10);
		CHECK(Cfg({{"KYTY_CERT_SETTLE", "1"}}).mode == 1);
		CHECK(Cfg({{"KYTY_CERT_SETTLE", "2"}}).mode == 2);
		CHECK(Cfg({{"KYTY_CERT_SETTLE", "2"}}).On());
		CHECK(Cfg({{"KYTY_CERT_SETTLE", "0"}}).mode == 0);
		CHECK(Cfg({{"KYTY_CERT_SETTLE", "3"}}).mode == 0);
		CHECK(Cfg({{"KYTY_CERT_SETTLE", "yes"}}).mode == 0);
		CHECK(Cfg({{"KYTY_CERT_SETTLE", "2"}, {"KYTY_CERT_SETTLE_MS", "250"}}).period_ms == 250);
		CHECK(Cfg({{"KYTY_CERT_SETTLE", "2"}, {"KYTY_CERT_SETTLE_MS", "1"}}).period_ms == CS::MinPeriodMs);
		CHECK(Cfg({{"KYTY_CERT_SETTLE", "2"}, {"KYTY_CERT_SETTLE_MS", "999999"}}).period_ms == CS::MaxPeriodMs);
		CHECK(Cfg({{"KYTY_CERT_SETTLE", "2"}, {"KYTY_CERT_SETTLE_MS", "x"}}).period_ms == 10);
		CHECK(!Cfg({{"KYTY_CERT_SETTLE", "2"}, {"KYTY_CERT_SETTLE_MS", "0"}}).On()); // 0 = off
		CHECK(Cfg({{"KYTY_CERT_SETTLE", "2"}}).ImagePeriodMs() == 1000);
		CHECK(Cfg({{"KYTY_CERT_SETTLE", "2"}, {"KYTY_CERT_SETTLE_MS", "4000"}}).ImagePeriodMs() == 4000);
	}
	// ---- schedule ----
	{
		const auto     cfg = Cfg({{"KYTY_CERT_SETTLE", "2"}, {"KYTY_CERT_SETTLE_MS", "100"}});
		CS::Schedule   s;
		const uint64_t ms = 1'000'000;
		auto           d  = s.OnFlip(cfg, 5 * ms); // arms
		CHECK(!d.buffers && !d.images);
		CHECK(!s.OnFlip(cfg, 104 * ms).buffers);
		d = s.OnFlip(cfg, 105 * ms);
		CHECK(d.buffers && !d.images);
		CHECK(!s.OnFlip(cfg, 150 * ms).buffers);
		uint32_t buffers = 0, images = 0;
		for (uint64_t t = 160; t <= 3005; t += 16) {
			const auto x = s.OnFlip(cfg, t * ms);
			buffers += x.buffers ? 1u : 0u;
			images += x.images ? 1u : 0u;
		}
		CHECK(buffers >= 24 && buffers <= 29); // ~every 100 ms of 16 ms flips
		CHECK(images == 2 || images == 3);     // every 1000 ms
		CS::Schedule off;
		const auto   none = Cfg({});
		for (uint64_t t = 0; t < 5000; t += 16) CHECK(!off.OnFlip(none, t * ms).buffers);
		// A stalled title: one late flip is one sweep.
		CS::Schedule late;
		(void)late.OnFlip(cfg, 0);
		d = late.OnFlip(cfg, 9000 * ms);
		CHECK(d.buffers && d.images);
		CHECK(!late.OnFlip(cfg, 9010 * ms).buffers);
	}
	// ---- refused-page set ----
	{
		CS::RefusedPages r;
		CHECK(r.Add(0x40'8005'36c0));
		CHECK(!r.Add(0x40'8005'3000)); // same page
		CHECK(r.Add(0x40'8005'4000));
		CHECK(r.Count() == 2);
		std::array<uint64_t, CS::RefusedPages::Capacity> out {};
		CHECK(r.Take(out) == 2);
		CHECK(out[0] == 0x40'8005'3000 && out[1] == 0x40'8005'4000);
		CHECK(r.Count() == 0 && !r.Full());
		for (uint64_t i = 0; i < 100; i++) (void)r.Add(i * 0x1000);
		CHECK(r.Full() && r.Count() == CS::RefusedPages::Capacity);
		CHECK(!r.Add(0x7777'0000));
		CHECK(r.Take(out) == CS::RefusedPages::Capacity && out[63] == 63 * 0x1000);
	}
	// ---- keep reasons agree with Decide (every page state) ----
	{
		uint32_t mismatches = 0, kinds[7] = {};
		for (uint32_t bits = 0; bits < (1u << 9u); bits++) {
			for (int pub = 0; pub < 2; pub++) {
				SB::Page p;
				p.dirty_bytes         = (bits & 1u) != 0;
				p.tracker_gpu         = (bits & 2u) != 0;
				p.tracker_cpu         = (bits & 4u) != 0;
				p.readback_pending    = (bits & 8u) != 0;
				p.publication_pending = (bits & 16u) != 0;
				p.unbounded_pending   = (bits & 32u) != 0;
				p.writer_done         = (bits & 64u) != 0;
				p.written_since_last  = (bits & 128u) != 0;
				p.image_over          = (bits & 256u) != 0;
				const auto a          = SB::Decide(p, pub != 0);
				const auto k          = SB::KeepReason(p, pub != 0);
				if ((a == SB::Action::Keep) != (k != SB::Kept::None)) mismatches++;
				kinds[static_cast<uint32_t>(k)]++;
			}
		}
		CHECK(mismatches == 0);
		for (uint32_t k = 0; k < 7; k++) CHECK(kinds[k] != 0); // every reason reachable
		SB::Page stuck;
		stuck.dirty_bytes = stuck.tracker_gpu = stuck.writer_done = true;
		CHECK(SB::KeepReason(stuck, true) == SB::Kept::None); // published
		stuck.written_since_last = true;
		CHECK(SB::KeepReason(stuck, true) == SB::Kept::Written);
		CHECK(SB::KeepReason(stuck, false) == SB::Kept::Other); // mode 1 never copies
	}
	// ---- the 10 s line ----
	{
		CS::Window w;
		w.fallbacks       = 123456;
		w.noted           = 40;
		w.sweeps          = 100;
		w.sweep_ns        = 2'500'000;
		w.pages           = 50;
		w.queued          = 12;
		w.copies          = 11;
		w.kept_written    = 3;
		w.images_released = 2;
		w.image_bytes     = 8192;
		char       line[768];
		const auto cfg = Cfg({{"KYTY_CERT_SETTLE", "2"}});
		const int  n   = CS::FormatLine(line, sizeof(line), cfg, w, 10.0);
		CHECK(n > 0 && static_cast<size_t>(n) < sizeof(line));
		CHECK(std::strstr(line, "CertSettle 10s: mode 2 period 10 ms | fallbacks 123456 noted 40 pages") != nullptr);
		CHECK(std::strstr(line, "sweeps 100 (25.0 us each) pages 50: dropped 0 (0 KiB) queued 12 copied 11") != nullptr);
		CHECK(std::strstr(line, "written 3") != nullptr);
		CHECK(std::strstr(line, "released 2 (8 KiB)") != nullptr);
	}
	// ---- model: the sticky mode (one whole-buffer binding in game, nothing drains window 0) ----
	{
		Model::Scenario sc;
		sc.mode   = 0;
		auto off  = Model::Run(sc);
		// Pages 0-2 stay refused from the binding to the end; page 6 is drained by the CPU's fault the same frame.
		CHECK(off.last_100 == 300);
		CHECK(off.after_first_bind == 3ull * (sc.frames - 100));
		CHECK(!off.stale_read && off.copies == 0);
		sc.mode  = 1; // drop only: GPU-owned pages are never dropped, so mode 1 does not fix this
		auto one = Model::Run(sc);
		CHECK(one.last_100 == 300 && one.drops == 0 && !one.stale_read);
		sc.mode  = 2;
		auto two = Model::Run(sc);
		CHECK(two.last_100 == 0);
		// Clean within two sweep periods (6 frames each) and the copy's landing.
		CHECK(two.clean_from <= 100 + 2 * 7 + 3);
		CHECK(two.after_first_bind <= 3ull * (2 * 7 + 3));
		CHECK(!two.stale_read && !two.overlap && !two.copy_before_done);
		CHECK(two.copies == 3); // one copy per stuck page, then quiet
		// Page 0 carries W's real write: the published bytes are W's (a stale read would show).
		sc.reads = {0};
		auto w0  = Model::Run(sc);
		CHECK(w0.last_100 == 0 && !w0.stale_read && w0.copies == 1);
		// Another period: still within two periods.
		sc.reads     = {0, 1, 2, 6};
		sc.period_ms = 250;
		auto p250    = Model::Run(sc);
		CHECK(p250.last_100 == 0 && p250.clean_from <= 100 + 2 * 16 + 3 && !p250.stale_read);
		// Every flip (the default): two sweeps and the copy, a handful of frames.
		sc.period_ms = 10;
		auto p10     = Model::Run(sc);
		CHECK(p10.last_100 == 0 && !p10.stale_read && !p10.overlap && !p10.copy_before_done);
		CHECK(p10.clean_from <= 100 + 5);
		CHECK(p10.copies == 3);
		// Mutation: the lean-only behaviour (no publication in steady state) keeps the sticky mode.
		sc.period_ms = 100;
		sc.decide    = Model::NeverPublish;
		CHECK(Model::Run(sc).last_100 == 300);
		// Mutation: dropping GPU-owned marks makes W's own bytes look clean in the backing: a stale read.
		sc.decide = Model::DropAnyTracker;
		CHECK(Model::Run(sc).stale_read);
	}
	// ---- model: W rebinding every second (the title scene) ----
	{
		Model::Scenario sc;
		sc.w_frames = {};
		sc.w_every  = 60;
		sc.w_from   = 30;
		sc.mode     = 0;
		const auto off = Model::Run(sc);
		sc.mode        = 2;
		const auto on  = Model::Run(sc);
		const double frames_after = static_cast<double>(sc.frames - 30);
		CHECK(off.refused_frames_after_bind == sc.frames - 30); // every frame after the first binding
		CHECK(static_cast<double>(on.refused_frames_after_bind) / frames_after < 0.35);
		CHECK(!on.stale_read && !on.overlap && !on.copy_before_done);
		const uint32_t binds = (sc.frames - 30 + 59) / 60;
		CHECK(on.copies <= 3 * binds); // at most one copy per stuck page and binding
		sc.period_ms     = 10; // every flip
		const auto flip  = Model::Run(sc);
		CHECK(static_cast<double>(flip.refused_frames_after_bind) / frames_after < 0.12);
		CHECK(flip.refused_frames_after_bind < on.refused_frames_after_bind);
		CHECK(!flip.stale_read && !flip.overlap && !flip.copy_before_done && flip.copies <= 3 * binds);
	}
	// ---- model: a live writer (W binds and writes page 1 every fourth frame): never copied, never dropped ----
	// (Every 4th, not 2nd/3rd: those coincide with the 6-frame sweeps, whose writer is then still running.)
	{
		Model::Scenario sc;
		sc.w_frames = {};
		sc.w_every  = 4;
		sc.w_writes = 0x2;
		sc.reads    = {1};
		sc.mode     = 2;
		const auto on = Model::Run(sc);
		CHECK(on.copies == 0 && on.drops == 0 && !on.stale_read);
		CHECK(on.last_100 == 100); // legitimately GPU-written all the time
		sc.decide = Model::PublishUnwatched; // mutation: no stuck interval -> copies of a page the GPU keeps writing
		CHECK(Model::Run(sc).copies > 50);
	}
	// ---- model: a writer still running when the page is first refused ----
	{
		Model::Scenario sc;
		sc.gpu_latency = 40;
		sc.mode        = 2;
		const auto on  = Model::Run(sc);
		CHECK(!on.copy_before_done && !on.stale_read && on.last_100 == 0);
		CHECK(on.first_copy_frame != UINT32_MAX && on.first_copy_frame >= 100 + 40);
		sc.decide = Model::IgnoreRunning; // mutation
		CHECK(Model::Run(sc).copy_before_done);
	}
	// ---- model: a publication still in flight when W binds again (the page is dirty and pending) ----
	{
		Model::Scenario sc;
		sc.w_frames       = {100, 110};
		sc.slow_pub_frame = 103;
		sc.mode           = 2;
		const auto on     = Model::Run(sc);
		CHECK(!on.overlap && !on.stale_read && on.last_100 == 0);
		sc.decide = Model::IgnorePending; // mutation: a second publication of the same bytes
		CHECK(Model::Run(sc).overlap);
	}
	// ---- model: lagging marks on a CPU-owned page (dropped in modes 1 and 2, never copied) ----
	{
		Model::Scenario sc;
		sc.reads        = {2};
		sc.orphan_page  = 2;
		sc.orphan_frame = 101;
		sc.mode         = 0;
		const auto off  = Model::Run(sc);
		CHECK(off.last_100 == 100 && !off.stale_read);
		sc.mode        = 1;
		const auto one = Model::Run(sc);
		CHECK(one.last_100 == 0 && one.drops == 1 && one.copies == 0 && !one.stale_read);
		CHECK(one.clean_from <= 101 + 7 + 1);
		sc.mode        = 2;
		const auto two = Model::Run(sc);
		CHECK(two.last_100 == 0 && two.copies == 0 && !two.stale_read);
	}
	// ---- nps5 ryvx: KYTY_CERT_SETTLE_QUIET / _LOG / _GUARD switches ----
	{
		CHECK(Cfg({{"KYTY_CERT_SETTLE", "2"}}).quiet_sweeps == 1);
		CHECK(Cfg({{"KYTY_CERT_SETTLE", "2"}, {"KYTY_CERT_SETTLE_QUIET", "3"}}).quiet_sweeps == 3);
		CHECK(Cfg({{"KYTY_CERT_SETTLE", "2"}, {"KYTY_CERT_SETTLE_QUIET", "0"}}).quiet_sweeps == 1);
		CHECK(Cfg({{"KYTY_CERT_SETTLE", "2"}, {"KYTY_CERT_SETTLE_QUIET", "999"}}).quiet_sweeps == CS::MaxQuietSweeps);
		CHECK(Cfg({{"KYTY_CERT_SETTLE", "2"}, {"KYTY_CERT_SETTLE_QUIET", "2x"}}).quiet_sweeps == 1);
		CHECK(Cfg({{"KYTY_CERT_SETTLE", "2"}}).log_lines == 0);
		CHECK(Cfg({{"KYTY_CERT_SETTLE", "2"}, {"KYTY_CERT_SETTLE_LOG", "200"}}).log_lines == 200);
		CHECK(Cfg({{"KYTY_CERT_SETTLE", "2"}, {"KYTY_CERT_SETTLE_LOG", "9999999"}}).log_lines == CS::MaxLogLines);
		CHECK(!Cfg({{"KYTY_CERT_SETTLE", "2"}}).guard);
		CHECK(Cfg({{"KYTY_CERT_SETTLE", "2"}, {"KYTY_CERT_SETTLE_GUARD", "1"}}).guard);
		CHECK(!Cfg({{"KYTY_CERT_SETTLE", "2"}, {"KYTY_CERT_SETTLE_GUARD", "0"}}).guard);
		char line[768];
		(void)CS::FormatLine(line, sizeof(line), Cfg({{"KYTY_CERT_SETTLE", "2"}}), CS::Window {}, 10.0);
		CHECK(std::string(line).rfind("CertSettle 10s: mode 2 period 10 ms | fallbacks", 0) == 0); // default line unchanged
		(void)CS::FormatLine(line, sizeof(line), Cfg({{"KYTY_CERT_SETTLE", "2"}, {"KYTY_CERT_SETTLE_QUIET", "3"}}),
		                     CS::Window {}, 10.0);
		CHECK(std::string(line).rfind("CertSettle 10s: mode 2 period 10 ms quiet 3 | fallbacks", 0) == 0);
	}
	// ---- nps5 ryvx: StuckWatch quiet streaks ----
	{
		SB::StuckWatch w;
		const uint64_t a = 0x1000, b = 0x2000, c = 0x3000;
		uint64_t       set[3] = {a, b, c};
		CHECK(w.QuietStreak(a) == 0); // not watched
		w.Reset(set, 3, 0x1000);
		CHECK(w.QuietStreak(a) == 1 && w.Quiet(a)); // one whole quiet interval
		w.NoteWrite(b + 8, 4);
		CHECK(w.QuietStreak(b) == 0 && !w.Quiet(b));
		w.Reset(set, 3, 0x1000);
		CHECK(w.QuietStreak(a) == 2 && w.QuietStreak(b) == 1 && w.QuietStreak(c) == 2);
		uint64_t only_a[1] = {a};
		w.Reset(only_a, 1, 0x1000); // b and c leave the watch
		CHECK(w.QuietStreak(a) == 3 && w.QuietStreak(b) == 0 && w.QuietStreak(c) == 0);
		w.Reset(set, 3, 0x1000); // c comes back: a new streak
		CHECK(w.QuietStreak(a) == 4 && w.QuietStreak(c) == 1);
		w.NoteWrite(0, 0x10000); // a write over all of them
		CHECK(w.QuietStreak(a) == 0 && w.QuietStreak(c) == 0);
		w.Reset(set, 3, 0x1000);
		CHECK(w.QuietStreak(a) == 1);
		// A page written every other interval never reaches a streak of 2.
		SB::StuckWatch p;
		uint32_t       best = 0;
		for (uint32_t i = 0; i < 40; i++) {
			if (i % 2 == 1) p.NoteWrite(a, 16);
			best = std::max(best, p.QuietStreak(a));
			p.Reset(only_a, 1, 0x1000);
		}
		CHECK(best == 1);
	}
	// ---- nps5 ryvx: model, a pass that rewrites page 0 every other frame (sweep every flip) ----
	{
		Model::Scenario sc;
		sc.period_ms  = 10;
		sc.w_frames   = {100};
		sc.w_every    = 2;
		sc.w_from     = 100;
		sc.w_writes   = 0x1;
		sc.reads      = {0, 1, 2, 6};
		sc.track_page = 0;
		sc.min_quiet  = 1;
		const auto one = Model::Run(sc);
		CHECK(!one.stale_read && !one.overlap && !one.copy_before_done);
		CHECK(one.track_copies > 100); // the every-other-frame page is published again and again
		sc.min_quiet   = 2;
		const auto two = Model::Run(sc);
		CHECK(!two.stale_read && !two.overlap && !two.copy_before_done);
		CHECK(two.track_copies == 0); // never quiet for two sweeps in a row
		// The stuck pages (1, 2: bound writable, never written) still settle once W stops.
		sc.w_every       = 0;
		sc.w_frames      = {100, 102, 104, 106};
		sc.track_page    = 1;
		const auto stuck = Model::Run(sc);
		CHECK(!stuck.stale_read && stuck.last_100 == 0 && stuck.track_copies == 1);
		CHECK(stuck.clean_from <= 106 + 6);
		sc.min_quiet      = 4;
		const auto four   = Model::Run(sc);
		CHECK(!four.stale_read && four.last_100 == 0 && four.clean_from <= 106 + 8);
		sc.min_quiet      = 1;
		const auto base1  = Model::Run(sc);
		CHECK(base1.clean_from <= stuck.clean_from); // the streak only delays, by about a frame per sweep
	}
	// ---- nps5 ryvx: byte-exact write-back (KYTY_CERT_SETTLE_GUARD) ----
	{
		std::vector<uint8_t> issue(64, 0x11), now(64, 0x11), staged(64, 0x22), backing;
		now[10] = 0x33; // a non-faulting writer changed byte 10 in flight
		now[40] = 0x44; // and byte 40, outside the publication's ranges
		const std::vector<std::pair<uint64_t, uint64_t>> ranges = {{0, 16}, {32, 4}};
		const auto apply = [&](bool guard) {
			backing = now;
			return SB::PublishRanges(issue.data(), now.data(), staged.data(), ranges, guard,
			                         [&](uint64_t off, uint64_t n) { std::memcpy(backing.data() + off, staged.data() + off, n); });
		};
		const auto off = apply(false);
		CHECK(off.ranged == 20 && off.written == 20 && off.moved == 1 && off.kept_newer == 0);
		CHECK(off.changes == 20 && off.first_change == 0 && off.first_moved == 10);
		CHECK(backing[10] == 0x22 && backing[40] == 0x44 && backing[0] == 0x22 && backing[32] == 0x22 && backing[20] == 0x11);
		const auto on = apply(true);
		CHECK(on.ranged == 20 && on.written == 19 && on.moved == 1 && on.kept_newer == 1 && on.changes == 19);
		CHECK(backing[10] == 0x33 && backing[9] == 0x22 && backing[11] == 0x22 && backing[35] == 0x22 && backing[36] == 0x11);
		// Nothing moved: the guard writes exactly what the old path writes.
		now = issue;
		const auto same_off = apply(false);
		const auto b_off    = backing;
		const auto same_on  = apply(true);
		CHECK(same_on.written == same_off.written && same_on.kept_newer == 0 && backing == b_off);
		// Staged equal to the backing: written, no changes.
		staged = now;
		const auto quiet = apply(true);
		CHECK(quiet.written == 20 && quiet.changes == 0 && quiet.first_change == UINT32_MAX);
	}
	// ---- nps5 rylean3: drain-window settle: switch parsing ----
	{
		const auto W = [](std::map<std::string, std::string> env) {
			g_env = std::move(env);
			return SB::ParseWindowConfig([](const char* name) -> const char* {
				const auto it = g_env.find(name);
				return it == g_env.end() ? nullptr : it->second.c_str();
			});
		};
		const auto off = W({});
		CHECK(!off.On() && off.quiet == 2 && off.max_pages == 256 && off.max_age == 64);
		CHECK(W({{"KYTY_SETTLE_WINDOW_KB", "512"}}).window_bytes == 512u * 1024u);
		CHECK(W({{"KYTY_SETTLE_WINDOW_KB", "4"}}).window_bytes == 4096u);
		CHECK(W({{"KYTY_SETTLE_WINDOW_KB", "4096"}}).window_bytes == 4096u * 1024u);
		CHECK(!W({{"KYTY_SETTLE_WINDOW_KB", "0"}}).On());
		CHECK(!W({{"KYTY_SETTLE_WINDOW_KB", "500"}}).On());  // not a power of two
		CHECK(!W({{"KYTY_SETTLE_WINDOW_KB", "2"}}).On());    // below a page
		CHECK(!W({{"KYTY_SETTLE_WINDOW_KB", "8192"}}).On()); // above 4 MiB
		CHECK(!W({{"KYTY_SETTLE_WINDOW_KB", "512k"}}).On());
		CHECK(!W({{"KYTY_SETTLE_WINDOW_KB", ""}}).On());
		const auto all = W({{"KYTY_SETTLE_WINDOW_KB", "256"}, {"KYTY_SETTLE_WINDOW_QUIET", "3"},
		                    {"KYTY_SETTLE_WINDOW_PAGES", "64"}, {"KYTY_SETTLE_WINDOW_AGE", "10"}});
		CHECK(all.window_bytes == 256u * 1024u && all.quiet == 3 && all.max_pages == 64 && all.max_age == 10);
		const auto bad = W({{"KYTY_SETTLE_WINDOW_KB", "512"}, {"KYTY_SETTLE_WINDOW_QUIET", "0"},
		                    {"KYTY_SETTLE_WINDOW_PAGES", "5000"}, {"KYTY_SETTLE_WINDOW_AGE", "x"}});
		CHECK(bad.On() && bad.quiet == 2 && bad.max_pages == 256 && bad.max_age == 64); // out of range: defaults
	}
	// ---- nps5 rylean3: the window span (whole pages of the aligned window inside the owner) ----
	{
		constexpr uint64_t P = 0x1000, Wn = 512 * 1024, B0 = 0x40'8000'0000ull;
		auto s = SB::WindowSpan(B0 + 5 * P, Wn, B0, B0 + 0x200000, P);
		CHECK(s.begin == B0 && s.end == B0 + Wn);
		s = SB::WindowSpan(B0 + Wn + 3 * P, Wn, B0, B0 + 0x200000, P);
		CHECK(s.begin == B0 + Wn && s.end == B0 + 2 * Wn);
		s = SB::WindowSpan(B0 + 0x180000 + P, Wn, B0, B0 + 0x190000, P); // owner ends inside the window
		CHECK(s.begin == B0 + 0x180000 && s.end == B0 + 0x190000);
		s = SB::WindowSpan(B0 + 0x23000, Wn, B0 + 0x22800, B0 + 0x40800, P); // owner starts/ends mid-page
		CHECK(s.begin == B0 + 0x23000 && s.end == B0 + 0x40000);
		CHECK(SB::WindowSpan(B0 - P, Wn, B0, B0 + Wn, P).Empty());  // page outside the owner
		CHECK(SB::WindowSpan(B0 + Wn, Wn, B0, B0 + Wn, P).Empty()); // at the owner's end
		CHECK(SB::WindowSpan(B0, 0, B0, B0 + Wn, P).Empty());       // off
		s = SB::WindowSpan(UINT64_MAX & ~(P - 1), Wn, UINT64_MAX - Wn, UINT64_MAX, P); // top of the address space
		CHECK(s.end <= UINT64_MAX && s.begin <= s.end);
	}
	// ---- nps5 rylean3: which refused pages take their window in ----
	{
		SB::Page p;
		p.dirty_bytes = p.tracker_gpu = p.writer_done = true;
		CHECK(SB::ExpandsWindow(p));
		p.written_since_last = true; // the quiet watch does not matter for the window
		CHECK(SB::ExpandsWindow(p));
		auto q = p;
		q.dirty_bytes = false;
		CHECK(!SB::ExpandsWindow(q));
		q = p, q.tracker_gpu = false, q.tracker_cpu = true;
		CHECK(!SB::ExpandsWindow(q));
		q = p, q.writer_done = false;
		CHECK(!SB::ExpandsWindow(q));
		q = p, q.readback_pending = true;
		CHECK(!SB::ExpandsWindow(q));
		q = p, q.publication_pending = true;
		CHECK(!SB::ExpandsWindow(q));
		q = p, q.unbounded_pending = true;
		CHECK(!SB::ExpandsWindow(q));
		q = p, q.image_over = true;
		CHECK(!SB::ExpandsWindow(q));
	}
	// ---- nps5 rylean3: WindowWatch ----
	{
		SB::WindowWatch w;
		const uint64_t  a = 0x1000, b = 0x2000, c = 0x3000;
		CHECK(w.Empty() && w.QuietStreak(a) == 0 && !w.Watched(a));
		SB::WindowWatch::Kept k3[3] = {{c, 5}, {a, 1}, {b, 2}}; // unsorted
		w.Reset(k3, 3, 0x1000);
		CHECK(w.Count() == 3 && w.QuietStreak(a) == 1 && w.Age(c) == 5 && w.Age(a) == 1);
		w.NoteWrite(b - 1, 1); // ends where b begins: not b
		CHECK(w.QuietStreak(b) == 1 && w.QuietStreak(a) == 0);
		w.NoteWrite(c + 0xfff, 1); // the last byte of c
		CHECK(w.QuietStreak(c) == 0);
		w.Reset(k3, 3, 0x1000);
		CHECK(w.QuietStreak(a) == 1 && w.QuietStreak(b) == 2 && w.QuietStreak(c) == 1);
		w.NoteWrite(UINT64_MAX - 8, 100); // wraps: clamped, touches nothing here
		CHECK(w.QuietStreak(b) == 2);
		SB::WindowWatch::Kept dup[3] = {{a + 8, 7}, {a, 3}, {b, 0}}; // a twice (unaligned too): smallest age kept
		w.Reset(dup, 3, 0x1000);
		CHECK(w.Count() == 2 && w.Age(a) == 3 && w.QuietStreak(a) == 2);
		w.NoteWrite(0, 0x100000);
		CHECK(w.QuietStreak(a) == 0 && w.QuietStreak(b) == 0);
		std::vector<SB::WindowWatch::Kept> many;
		for (uint64_t i = 0; i < 3000; i++) many.push_back({0x10'0000'0000ull + i * 0x1000, 0});
		w.Reset(many.data(), many.size(), 0x1000);
		CHECK(w.Count() == SB::MaxWindowPages);
		w.NoteWrite(0x10'0000'0000ull + 10 * 0x1000, 3 * 0x1000); // pages 10..12 only
		uint32_t written = 0;
		w.ForEach([&](uint64_t page, uint32_t) { written += w.QuietStreak(page) == 0 ? 1u : 0u; });
		CHECK(written == 3);
		// A page written every other interval never reaches a streak of 2.
		SB::WindowWatch p;
		SB::WindowWatch::Kept one[1] = {{a, 0}};
		uint32_t best = 0;
		for (uint32_t i = 0; i < 40; i++) {
			if (i % 2 == 1) p.NoteWrite(a, 16);
			best = std::max(best, p.QuietStreak(a));
			p.Reset(one, 1, 0x1000);
		}
		CHECK(best == 1);
		// The refused pages' streak takes the window watch's when it is longer.
		SB::StuckWatch s;
		CHECK(SB::RefusedQuietStreak(s, p, a) == p.QuietStreak(a));
		uint64_t only_a[1] = {a};
		s.Reset(only_a, 1, 0x1000);
		s.Reset(only_a, 1, 0x1000);
		SB::WindowWatch empty;
		CHECK(SB::RefusedQuietStreak(s, empty, a) == 2);
	}
	// ---- nps5 rylean3: the window queue (capacity 512, same rules as the refused pages' queue) ----
	{
		SB::BasicPublishQueue<512> q;
		for (uint64_t i = 0; i < 600; i++) (void)q.Push(i * 0x1000);
		CHECK(q.Count() == 512 && !q.Push(0) && !q.Push(0x1000'0000));
		uint32_t offered = 0;
		CHECK(q.Offer([&](uint64_t) { offered++; return SB::PublishResult::Issued; }) == 512 && offered == 512 && q.Empty());
		static_assert(SB::PublishQueue::Capacity == 64);
	}
	// ---- nps5 rylean3: SweepWindows on synthetic facts (caps, ages, refused pages left to their own sweep) ----
	{
		SB::WindowConfig cfg;
		cfg.window_bytes = 64 * 0x1000; // 64 pages
		cfg.max_pages    = 16;
		cfg.max_age      = 3;
		SB::WindowWatch w;
		const uint64_t  B0      = 0x40'0000'0000ull;
		uint64_t        refused[1] = {B0 + 5 * 0x1000};
		const auto      sweep   = [&](bool with_refusal, bool written) {
            return SB::SweepWindows(
                cfg, w, std::span<const uint64_t> {refused, with_refusal ? 1u : 0u}, 0x1000, [](uint64_t) { return true; },
                [&](uint64_t, SB::Span& s) {
                    s = {B0, B0 + 0x100000};
                    return true;
                },
                [&](const SB::Span& s, auto&& fn) {
                    for (uint64_t a = s.begin; a < s.end; a += 0x1000) fn(a);
                },
                [&](uint64_t, bool w_since) {
                    SB::Page p;
                    p.dirty_bytes = p.tracker_gpu = p.writer_done = true;
                    p.written_since_last = written || w_since;
                    return p;
                },
                [](uint64_t, SB::Action) { return true; });
		};
		auto r = sweep(true, true);
		CHECK(r.windows == 1 && r.pages == 16 && r.capped == 63 - 16 && r.kept == 16 && r.queued == 0);
		CHECK(!w.Watched(refused[0])); // the refused page is its own sweep's
		r = sweep(false, true); // no refusal: watched pages age
		CHECK(r.windows == 0 && r.pages == 16 && w.Age(B0) == 1);
		r = sweep(false, true);
		r = sweep(false, true);
		CHECK(w.Age(B0) == 3);
		r = sweep(false, true); // age 4 > 3: out
		CHECK(r.aged_out == 16 && w.Empty());
		r = sweep(true, false); // a refusal again: fresh pages, not watched yet = not quiet
		CHECK(r.queued == 0 && r.kept == 16);
		r = sweep(true, false); // one quiet interval: quiet 2 still keeps them
		CHECK(r.queued == 0 && w.Age(B0) == 0); // re-taken in: age restarts
		r = sweep(true, false);
		CHECK(r.queued == 16 && w.Empty()); // two quiet intervals: published
		cfg.window_bytes = 0;
		SB::WindowWatch::Kept k[1] = {{B0, 0}};
		w.Reset(k, 1, 0x1000);
		r = sweep(true, false);
		CHECK(r.pages == 0 && w.Empty()); // off: nothing, the watch is cleared
	}
	// ---- nps5 rylean3: the model (stuck constants after a whole-buffer binding, multi-page draws) ----
	{
		WModel::Sc sc;
		sc.window_kb   = 0; // off: the settle as it is
		const auto off = WModel::Run(sc);
		sc.window_kb   = 512;
		const auto on  = WModel::Run(sc);
		std::printf("  window model: off certunclean %llu refused frames %u clean from %u copies %u | on %llu / %u / %u "
		            "copies %u (window queued %llu, windows %llu, max watched %llu)\n",
		            static_cast<unsigned long long>(off.certunclean), off.refused_frames, off.clean_from, off.copies,
		            static_cast<unsigned long long>(on.certunclean), on.refused_frames, on.clean_from, on.copies,
		            static_cast<unsigned long long>(on.window_queued), static_cast<unsigned long long>(on.windows),
		            static_cast<unsigned long long>(on.max_watched));
		CHECK(WModel::Sound(off) && WModel::Sound(on));
		CHECK(off.window_queued == 0 && off.max_watched == 0); // off: no window state at all
		CHECK(on.clean_from != 0 && on.clean_from < off.clean_from);
		CHECK(on.certunclean < off.certunclean && on.refused_frames < off.refused_frames);
		CHECK(on.clean_from <= sc.bind + 8);
		CHECK(on.window_queued > 0 && on.windows > 0);
		// One read per draw: the window still takes the unread stuck pages in, the reads clean no later.
		sc.reads_per_draw = 1;
		sc.window_kb      = 0;
		const auto off1   = WModel::Run(sc);
		sc.window_kb      = 512;
		const auto on1    = WModel::Run(sc);
		CHECK(WModel::Sound(off1) && WModel::Sound(on1) && on1.clean_from <= off1.clean_from);
		// A page rewritten every other frame in a taken-in window, an image page, a CPU-rewritten page with lagging
		// marks; B (stuck, in A's second window, never read) is never published through A's windows.
		sc                = {};
		sc.pingpong       = 122;
		sc.image_page     = 123;
		sc.cpu_page       = 124;
		sc.cpu_frame      = 101; // after the binding, before any publication
		const auto mixed  = WModel::Run(sc);
		CHECK(WModel::Sound(mixed) && mixed.clean_from <= sc.bind + 8);
		CHECK(mixed.window_dropped >= 1 && mixed.cpu_page_clean); // the CPU page's marks dropped, its bytes current
		// The writer still running for 6 frames: nothing copied before it completed.
		sc.gpu_latency    = 6;
		const auto slow   = WModel::Run(sc);
		CHECK(WModel::Sound(slow) && slow.clean_from <= sc.bind + 6 + 8);
		sc.gpu_latency    = 1;
		// Every window page decided through a cap of 8 pages a sweep: still sound, still settles.
		sc.max_pages      = 8;
		const auto capped = WModel::Run(sc);
		CHECK(WModel::Sound(capped) && capped.capped > 0 && capped.clean_from <= sc.bind + 20);
		sc.max_pages      = 256;
		// Mutations: each breaks a property.
		auto m            = sc;
		m.owner_ignored   = true;
		CHECK(WModel::Run(m).b_copies > 0); // B's pages published through A's window
		m                 = sc;
		m.quiet_ignored   = true;
		CHECK(WModel::Run(m).pp_copies > 0); // the every-other-frame page published
		m                 = sc;
		m.win_quiet       = 1;
		CHECK(WModel::Run(m).pp_copies > 0); // quiet 1 publishes it as well (why the default is 2)
		m                 = sc;
		m.image_ignored   = true;
		CHECK(WModel::Run(m).img_copies > 0); // the image page published
	}
	std::printf("CertSettleTests: %d checks, %d failed\n", g_checks, g_failed);
	if (g_failed != 0) {
		std::printf("Tests: failed: %d\n", g_failed);
		return 1;
	}
	std::printf("Tests: all passed\n");
	return 0;
}
