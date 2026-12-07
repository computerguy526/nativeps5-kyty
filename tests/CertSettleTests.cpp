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
	std::printf("CertSettleTests: %d checks, %d failed\n", g_checks, g_failed);
	if (g_failed != 0) {
		std::printf("Tests: failed: %d\n", g_failed);
		return 1;
	}
	std::printf("Tests: all passed\n");
	return 0;
}
