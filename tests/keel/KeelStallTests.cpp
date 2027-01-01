// SPDX-License-Identifier: GPL-2.0-only
// Keel stall supervisor (keel/stall.h, src/keel/diag/stall.cpp): every row of the decision table on synthetic inputs with a fake
// clock, shutdown edges, the negative controls (a progressing prepare, a late label, a long load), the registry under 8 threads
// and when full, the injection words, and the monitor end to end (report file, message sink). Synthetic data only.
//   clang++ -std=c++20 -O1 -Isrc -Isrc/keel/include tests/keel/KeelStallTests.cpp src/keel/diag/stall.cpp   (-fsanitize=thread)
#include "check.h"
#include "keel/stall.h"
#include "keel/stall_monitor.h"

#include <atomic>
#include <chrono>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace Keel::Stall;

namespace {

std::string ReadFile(const std::string& p) {
	std::ifstream      f(p, std::ios::binary);
	std::ostringstream s;
	s << f.rdbuf();
	return s.str();
}

WaitView W(Site s, uint64_t age_ms, uint64_t a = 0, uint64_t owed = 0) {
	WaitView w;
	w.site   = s;
	w.age_ms = age_ms;
	w.a      = a;
	w.owed   = owed;
	return w;
}

// A run of steps of 500 ms; `at` the time of each step.
struct Run {
	Model                 m;
	Inputs                in;
	std::vector<WaitView> waits;
	explicit Run(Config c = {}) : m(c) {}
	Decision At(uint64_t ms) {
		in.now_ms = ms;
		in.waits  = waits.data();
		in.n      = waits.size();
		return m.Step(in);
	}
	// steps from..to every 500 ms; returns the first verdict that is not None/Working/Late (or the last one) and its time
	Decision Until(uint64_t from, uint64_t to, uint64_t* when = nullptr, uint64_t age_from = UINT64_MAX) {
		Decision d;
		for (uint64_t t = from; t <= to; t += 500) {
			if (age_from != UINT64_MAX) for (auto& w: waits) w.age_ms = t - age_from;
			d = At(t);
			if (d.verdict != Verdict::None && d.verdict != Verdict::Working && d.verdict != Verdict::Late) {
				if (when != nullptr) *when = t;
				return d;
			}
		}
		if (when != nullptr) *when = to;
		return d;
	}
};

void ModelRows() {
	// no flips, nothing waits, short: nothing
	{
		Run r;
		CHECK(r.At(1000).verdict == Verdict::None);
		CHECK(r.At(7999).verdict == Verdict::None);
	}
	// Label (Keel CP), GPU idle, nobody owes: OrphanLabel at the limit, not before
	{
		Run r;
		r.waits = {W(Site::Label, 0, 0x1000)};
		uint64_t when = 0;
		const auto d  = r.Until(0, 20000, &when, 0);
		CHECK(d.verdict == Verdict::OrphanLabel);
		CHECK(when >= 8000 && when <= 8500);
		CHECK(d.changed);
		CHECK(d.wait.a == 0x1000);
	}
	// the c6 class on the Kyty CP: same verdict
	{
		Run r;
		r.waits = {W(Site::LabelKyty, 0, 0x2000)};
		CHECK(r.Until(0, 20000, nullptr, 0).verdict == Verdict::OrphanLabel);
	}
	// negative control: a Late label (owed by a tick the GPU has not completed) never becomes OrphanLabel, however long
	{
		Run r;
		r.in.gpu_tick_done = 10;
		r.waits            = {W(Site::Label, 0, 0x1000, 11)};
		for (uint64_t t = 0; t <= 120000; t += 500) {
			r.waits[0].age_ms = t;
			const auto d      = r.At(t);
			CHECK(d.verdict == Verdict::None || d.verdict == Verdict::Late);
		}
	}
	// rcreview 12-15: owed by the open tick (never committed) with the GPU idle: nothing will run it, OrphanLabel. Negative controls:
	// the owed tick committed (open tick past it), the open tick unknown, the GPU busy: Late.
	{
		Run r;
		r.in.gpu_tick_done = 10;
		r.in.open_tick     = 11;
		r.waits            = {W(Site::Label, 0, 0x1000, 11)};
		CHECK(r.Until(0, 20000, nullptr, 0).verdict == Verdict::OrphanLabel);
	}
	for (int k = 0; k < 3; k++) {
		Run r;
		r.in.gpu_tick_done = 10;
		r.in.open_tick     = k == 0 ? 12 : k == 1 ? 0 : 11;
		if (k == 2) r.in.gpu_committed = 5; // busy: completed stays 0, the GPU never finishes inside 8 s here
		r.waits = {W(Site::Label, 0, 0x1000, 11)};
		for (uint64_t t = 0; t <= 20000; t += 500) {
			r.waits[0].age_ms = t;
			const auto d      = r.At(t);
			CHECK(d.verdict != Verdict::OrphanLabel);
		}
	}
	// a label wait while the GPU works (committed != completed, completing): Late, not orphan
	{
		Run r;
		r.waits = {W(Site::Label, 0, 0x1000)};
		for (uint64_t t = 0; t <= 30000; t += 500) {
			r.in.gpu_committed = t / 500 + 2;
			r.in.gpu_completed = t / 500; // moving
			r.waits[0].age_ms  = t;
			const auto d       = r.At(t);
			CHECK(d.verdict != Verdict::OrphanLabel && d.verdict != Verdict::Gpu);
		}
	}
	// GPU in flight and not completing: Gpu (the guard's), no message
	{
		Run r;
		r.in.gpu_committed = 5;
		r.in.gpu_completed = 4;
		r.waits            = {W(Site::GpuTick, 0, 5)};
		const auto d       = r.Until(0, 20000, nullptr, 0);
		CHECK(d.verdict == Verdict::Gpu);
		CHECK(!Says(Verdict::Gpu));
	}
	// Prepare with progress: Working for ever (the prepare card), never a message
	{
		Run r;
		r.waits = {W(Site::Prepare, 0)};
		for (uint64_t t = 0; t <= 600000; t += 500) {
			r.in.work         = t / 5000; // a step every 5 s
			r.waits[0].age_ms = t;
			const auto d      = r.At(t);
			CHECK(d.verdict == Verdict::None || d.verdict == Verdict::Working);
		}
	}
	// Prepare without progress: Working until KEEL_STALL_WORK_S, then PrepareStuck (its own words)
	{
		Run      r;
		uint64_t when = 0;
		r.waits       = {W(Site::Prepare, 0)};
		const auto d  = r.Until(0, 60000, &when, 0);
		CHECK(d.verdict == Verdict::PrepareStuck);
		CHECK(when >= 30000 && when <= 30500);
		CHECK(std::string(VerdictWords(d.verdict)) == "Shader preparation is not progressing.");
		CHECK(Says(d.verdict));
	}
	// First-start prepare card (12-15 night, Rayman): the game's label waits are older than the prepare wait and the GPU is idle.
	// While the prepare progresses: no verdict at all, over ten minutes; the labels are not an orphan.
	{
		Run r;
		r.waits = {W(Site::Label, 0, 0x4088000000), W(Site::Label, 0, 0x4088000040), W(Site::Prepare, 0)};
		r.in.preparing = true;
		for (uint64_t t = 0; t <= 600000; t += 500) {
			r.in.work         = t / 2000;
			r.waits[0].age_ms = t;
			r.waits[1].age_ms = t > 100 ? t - 100 : 0;
			r.waits[2].age_ms = t > 160 ? t - 160 : 0;
			const auto d      = r.At(t);
			CHECK(d.verdict == Verdict::None || d.verdict == Verdict::Working);
			CHECK(!d.changed || !Says(d.verdict));
		}
	}
	// ... also when only the preparing flag says so (no prepare wait registered) and when only the prepare wait does (no flag)
	{
		Run r;
		r.waits        = {W(Site::Label, 0, 1)};
		r.in.preparing = true;
		for (uint64_t t = 0; t <= 120000; t += 500) {
			r.in.work         = t / 2000;
			r.waits[0].age_ms = t;
			CHECK(!Says(r.At(t).verdict));
		}
		Run q;
		q.waits = {W(Site::Label, 0, 1), W(Site::Prepare, 0)};
		for (uint64_t t = 0; t <= 120000; t += 500) {
			q.in.work         = t / 2000;
			q.waits[0].age_ms = t;
			q.waits[1].age_ms = t > 50 ? t - 50 : 0;
			CHECK(!Says(q.At(t).verdict));
		}
	}
	// Prepare stuck behind label waits: PrepareStuck at KEEL_STALL_WORK_S, never OrphanLabel (the flag alone, no waits either)
	{
		Run      r;
		uint64_t when  = 0;
		r.waits        = {W(Site::Label, 0, 1)};
		r.in.preparing = true;
		const auto d   = r.Until(0, 60000, &when, 0);
		CHECK(d.verdict == Verdict::PrepareStuck);
		CHECK(when >= 30000 && when <= 30500);
		Run q;
		q.in.preparing = true;
		CHECK(q.Until(0, 60000, &when, 0).verdict == Verdict::PrepareStuck);
	}
	// Gameplay (the prepare is over: no flag, no prepare wait): the orphan label still fires with the same label waits
	{
		Run      r;
		uint64_t when = 0;
		r.waits       = {W(Site::Label, 0, 0x4088000000), W(Site::Label, 0, 0x4088000040)};
		r.in.work     = 7;
		CHECK(r.Until(0, 20000, &when, 0).verdict == Verdict::OrphanLabel);
		CHECK(when >= 8000 && when <= 8500);
		// a young build wait does not hide it
		Run q;
		q.waits = {W(Site::Label, 0, 1), W(Site::Build, 0, 2)};
		for (uint64_t t = 0; t <= 9000; t += 500) {
			q.waits[0].age_ms = t;
			q.waits[1].age_ms = 100;
			(void)q.At(t);
		}
		CHECK(q.At(9500).verdict == Verdict::OrphanLabel);
	}
	// Build: shorter work limit (as the tests set it)
	{
		Config c;
		c.work_ms = 3000;
		Run      r(c);
		uint64_t when = 0;
		r.waits       = {W(Site::Build, 0, 0xabc)};
		CHECK(r.Until(0, 20000, &when, 0).verdict == Verdict::BuildStuck);
		CHECK(when >= 8000 && when <= 8500); // never before the flip limit
	}
	// FlipSlot: Present
	{
		Run r;
		r.waits = {W(Site::FlipSlot, 0, 1)};
		CHECK(r.Until(0, 20000, nullptr, 0).verdict == Verdict::Present);
	}
	// Priority / Drain / Staging / FrameDone with the GPU idle: Blocked; with the GPU working: Late
	for (Site s: {Site::Priority, Site::Drain, Site::Staging, Site::FrameDone, Site::GpuTick}) {
		Run r;
		r.waits = {W(s, 0)};
		CHECK(r.Until(0, 20000, nullptr, 0).verdict == Verdict::Blocked);
	}
	// Park alone never decides (its sleeps are short; in the report only)
	{
		Run r;
		r.waits = {W(Site::Park, 0)};
		for (uint64_t t = 0; t <= 20000; t += 500) {
			r.waits[0].age_ms = t;
			CHECK(r.At(t).verdict == Verdict::None);
		}
	}
	// the oldest of several decides
	{
		Run r;
		r.waits = {W(Site::FlipSlot, 0), W(Site::Label, 0)};
		for (uint64_t t = 0; t <= 9000; t += 500) {
			r.waits[0].age_ms = t / 2;
			r.waits[1].age_ms = t;
			(void)r.At(t);
		}
		CHECK(r.At(9500).verdict == Verdict::OrphanLabel);
	}
	// a flip ends it: None, changed (the message goes)
	{
		Run r;
		r.waits = {W(Site::Label, 0)};
		CHECK(r.Until(0, 10000, nullptr, 0).verdict == Verdict::OrphanLabel);
		r.waits.clear();
		r.in.flips = 1;
		const auto d = r.At(10500);
		CHECK(d.verdict == Verdict::None);
		CHECK(d.changed);
	}
	// LostLabel: a pending label whose tick completed, never written, nobody waits on the CP (the game's CPU polls it)
	{
		Run r;
		r.in.gpu_tick_done = 20;
		uint64_t when      = 0;
		Decision d;
		for (uint64_t t = 0; t <= 20000; t += 500) {
			if (t >= 1000) r.in.debt = {7, 19, 0x3000}; // asked once frames stopped for 1 s
			d = r.At(t);
			if (d.verdict != Verdict::None) {
				when = t;
				break;
			}
		}
		CHECK(d.verdict == Verdict::LostLabel);
		CHECK(when >= 8000 && when <= 8500);
		CHECK(d.debt.address == 0x3000);
	}
	// ... but not while its tick still runs, and not when the debt moves on (labels completing, one after the other)
	{
		Run r;
		r.in.gpu_tick_done = 18;
		for (uint64_t t = 0; t <= 30000; t += 500) {
			r.in.debt = {7, 19, 0x3000};
			CHECK(r.At(t).verdict != Verdict::LostLabel);
		}
		Run q;
		q.in.gpu_tick_done = 1000;
		for (uint64_t t = 0; t <= 30000; t += 500) {
			q.in.debt = {t / 500 + 1, t / 500, 0x3000};
			CHECK(q.At(t).verdict != Verdict::LostLabel);
		}
	}
	// Guest: nothing registered, nothing submitted, no flips: a report after 30 s, never a message; a long load that submits: nothing
	{
		Run      r;
		uint64_t when = 0;
		const auto d  = r.Until(0, 60000, &when);
		CHECK(d.verdict == Verdict::Guest);
		CHECK(when >= 30000 && when <= 30500);
		CHECK(!Says(Verdict::Guest) && Reports(Verdict::Guest));
		Run l;
		for (uint64_t t = 0; t <= 120000; t += 500) {
			l.in.gpu_committed = l.in.gpu_completed = t / 1000; // a loading screen that renders but does not flip
			CHECK(l.At(t).verdict == Verdict::None);
		}
	}
	// FenceLoop: 3 timeouts in 10 s, even while flips go on (0.5 fps); 2 do not
	{
		Run r;
		for (uint64_t t = 0; t <= 6000; t += 500) {
			r.in.flips          = t;
			r.in.fence_timeouts = t / 2000;
			(void)r.At(t);
		}
		CHECK(r.At(6500).verdict == Verdict::FenceLoop);
		Run q;
		for (uint64_t t = 0; t <= 30000; t += 500) {
			q.in.flips          = t;
			q.in.fence_timeouts = t / 6000; // one every 6 s: at most 2 in a window
			CHECK(q.At(t).verdict == Verdict::None);
		}
	}
	// the close line: once, KEEL_STALL_CLOSE_S after the verdict
	{
		Run r;
		r.waits    = {W(Site::FlipSlot, 0)};
		int closes = 0;
		uint64_t at = 0;
		for (uint64_t t = 0; t <= 200000; t += 500) {
			r.waits[0].age_ms = t;
			const auto d      = r.At(t);
			if (d.close_now) {
				closes++;
				at = t;
			}
		}
		CHECK_EQ(closes, 1);
		CHECK(at >= 68000 && at <= 69000);
	}
	// shutdown: no verdict however old the waits (WaitIdle at exit)
	{
		Run r;
		r.waits       = {W(Site::GpuTick, 0)};
		r.in.stopping = true;
		for (uint64_t t = 0; t <= 30000; t += 500) {
			r.waits[0].age_ms = t;
			CHECK(r.At(t).verdict == Verdict::None);
		}
		// a stall in progress ends at shutdown: None, changed
		Run q;
		q.waits = {W(Site::Label, 0)};
		CHECK(q.Until(0, 10000, nullptr, 0).verdict == Verdict::OrphanLabel);
		q.in.stopping = true;
		const auto d  = q.At(10500);
		CHECK(d.verdict == Verdict::None && d.changed);
	}
	// flips keep coming: a long wait elsewhere (a background build) says nothing
	{
		Run r;
		r.waits = {W(Site::Build, 0)};
		for (uint64_t t = 0; t <= 120000; t += 500) {
			r.in.flips        = t / 16;
			r.waits[0].age_ms = t;
			CHECK(r.At(t).verdict == Verdict::None);
		}
	}
}

void RegistryTests() {
	g_level.store(1);
	// begin/end, snapshot
	{
		const int a = Begin(Site::Label, 0x10, 3);
		CHECK(a >= 0);
		SetOwed(a, 42);
		WaitView v[kSlots];
		size_t   n = Snapshot(v, kSlots, NowNs());
		bool     found = false;
		for (size_t i = 0; i < n; i++) found |= v[i].site == Site::Label && v[i].a == 0x10 && v[i].b == 3 && v[i].owed == 42;
		CHECK(found);
		End(a);
		n = Snapshot(v, kSlots, NowNs());
		CHECK_EQ(n, 0u);
		End(-1); // no-op
		End(1000);
	}
	// scope: taken on every path, left at the end
	{
		{
			Scope s(Site::GpuTick, 1, 2);
			WaitView v[kSlots];
			CHECK_EQ(Snapshot(v, kSlots, NowNs()), 1u);
		}
		WaitView v[kSlots];
		CHECK_EQ(Snapshot(v, kSlots, NowNs()), 0u);
	}
	// off: nothing taken
	{
		g_level.store(0);
		const auto taken = Taken();
		{ Scope s(Site::GpuTick); }
		CHECK_EQ(Taken(), taken);
		g_level.store(1);
	}
	// full: counted, nothing waits
	{
		std::vector<int> held;
		for (uint32_t i = 0; i < kSlots; i++) held.push_back(Begin(Site::Build, i));
		for (int h: held) CHECK(h >= 0);
		const auto over = g_registry.overflow.load();
		CHECK_EQ(Begin(Site::Build), -1);
		CHECK_EQ(g_registry.overflow.load(), over + 1);
		for (int h: held) End(h);
		WaitView v[kSlots];
		CHECK_EQ(Snapshot(v, kSlots, NowNs()), 0u);
	}
	// 8 threads take and leave while a reader snapshots: every view it reads is consistent (a == b), none left over
	{
		std::atomic<bool> stop {false};
		std::atomic<uint64_t> bad {0}, seen {0};
		std::thread reader([&] {
			WaitView v[kSlots];
			while (!stop.load()) {
				const size_t n = Snapshot(v, kSlots, NowNs());
				for (size_t i = 0; i < n; i++) {
					seen++;
					if (v[i].a != v[i].b || v[i].site != Site::Drain) bad++;
				}
			}
		});
		std::vector<std::thread> ts;
		for (int t = 0; t < 8; t++) {
			ts.emplace_back([t] {
				for (uint64_t i = 0; i < 200000; i++) {
					const uint64_t x = (uint64_t(t) << 32) | i;
					Scope s(Site::Drain, x, x);
				}
			});
		}
		for (auto& t: ts) t.join();
		stop = true;
		reader.join();
		CHECK_EQ(bad.load(), 0u);
		CHECK(seen.load() > 0);
		WaitView v[kSlots];
		CHECK_EQ(Snapshot(v, kSlots, NowNs()), 0u);
	}
	g_level.store(0);
}

void InjectWords() {
	using namespace Inject;
	auto p = Parse("label:0", "1");
	CHECK(p.where == Where::Label && p.after_flips == 0 && p.refused == nullptr);
	p = Parse("labellate:120:2500", "1");
	CHECK(p.where == Where::LabelLate && p.after_flips == 120 && p.ms == 2500);
	p = Parse("labellate:3", "1");
	CHECK(p.ms == 1000);
	p = Parse("prepare", "1");
	CHECK(p.where == Where::Prepare && p.after_flips == 0);
	for (const char* s: {"build:1", "eop:2", "flipslot:3"}) CHECK(Parse(s, "1").where != Where::None);
	// refused without the test word (a release preset never carries it), and for an unknown site
	p = Parse("label:0", nullptr);
	CHECK(p.where == Where::None && p.refused != nullptr);
	p = Parse("label:0", "0");
	CHECK(p.where == Where::None && p.refused != nullptr);
	p = Parse("label:0", "1", "1"); // the release bundle: refused even with the test word
	CHECK(p.where == Where::None && p.refused != nullptr);
	p = Parse("label:0", "1", "0");
	CHECK(p.where == Where::Label && p.refused == nullptr);
	p = Parse("labelx:0", "1");
	CHECK(p.where == Where::None && p.refused != nullptr);
	p = Parse("0", "1");
	CHECK(p.where == Where::None && p.refused == nullptr);
	p = Parse(nullptr, "1");
	CHECK(p.where == Where::None && p.refused == nullptr);
	// once, after its flips
	std::atomic<uint64_t> flips {0};
	SetFlipCounter(&flips);
	Arm(Parse("build:3", "1"));
	CHECK(!Take(Where::Label));
	CHECK(!Take(Where::Build));
	flips = 3;
	CHECK(Take(Where::Build));
	CHECK(!Take(Where::Build));
	Arm(Plan {});
	CHECK(!Take(Where::Build));
	SetFlipCounter(nullptr);
	// Hold returns at shutdown, and after its limit
	g_stopping = false;
	auto t0    = NowNs();
	Hold(100);
	CHECK(NowNs() - t0 >= 100'000'000ull);
	std::thread h([] { Hold(); });
	usleep(50'000);
	g_stopping = true;
	h.join();
	g_stopping = false;
}

void Words() {
	std::map<std::string, std::string> env;
	static std::map<std::string, std::string>* e = nullptr;
	e = &env;
	const auto get = +[](const char* n) -> const char* {
		const auto it = e->find(n);
		return it == e->end() ? nullptr : it->second.c_str();
	};
	auto s = SettingsFromEnvironment(get, "/x");
	CHECK(s.level == 1); // default on (v2.0)
	CHECK(s.model.limit_ms == 8000 && s.model.work_ms == 30000);
	CHECK(s.report == "/x/stall.txt");
	env = {{"KEEL_STALL_WATCH", "1"}, {"KEEL_STALL_WATCH_S", "3"}, {"KEEL_STALL_WORK_S", "5"}, {"KEEL_STALL_REPORT", "/y/s.txt"}};
	s = SettingsFromEnvironment(get, "/x");
	CHECK(s.level == 1 && s.model.limit_ms == 3000 && s.model.work_ms == 5000 && s.report == "/y/s.txt");
	env = {{"KEEL_STALL_WATCH", "9"}, {"KEEL_STALL_WATCH_S", "0"}, {"KEEL_STALL_REPORT", "0"}};
	s = SettingsFromEnvironment(get, "/x");
	CHECK(s.level == 2 && s.model.limit_ms == 1000 && s.report.empty());
	env = {{"KEEL_STALL_WATCH", "0"}};
	s   = SettingsFromEnvironment(get, "/x");
	CHECK(s.level == 0); // the opt-out stays
	env = {{"KEEL_STALL_WATCH", ""}};
	s   = SettingsFromEnvironment(get, "/x");
	CHECK(s.level == 1);
}

// The monitor end to end on a fake clock: an orphan label wait, the report, the message; then a flip takes it away.
struct Fake {
	uint64_t flips = 0, committed = 0, completed = 0, work = 0;
	int      says = 0, clears = 0;
	std::string line2;
};
void MonitorEndToEnd() {
	TempDir  dir;
	Fake     f;
	Settings s;
	s.level          = 1;
	s.model.limit_ms = 3000;
	s.report         = dir.path + "/stall.txt";
	Providers p;
	p.ctx    = &f;
	p.sample = [](void* c, Inputs& in) {
		auto* x          = static_cast<Fake*>(c);
		in.flips         = x->flips;
		in.gpu_committed = x->committed;
		in.gpu_completed = x->completed;
		in.work          = x->work;
	};
	p.say = [](void* c, const char* l1, const char* l2, const char*) {
		auto* x = static_cast<Fake*>(c);
		if (l1 == nullptr) {
			x->clears++;
			return;
		}
		x->says++;
		x->line2 = l2;
	};
	p.extra = [](void*) { return std::string("renderer lines here"); };
	Monitor m;
	CHECK(m.Configure(s, p));
	static uint64_t clock_ns = 0;
	g_clock.store(+[] { return clock_ns; });
	g_level.store(1);
	clock_ns    = 1'000'000'000ull;
	const int w = Begin(Site::Label, 0xdead0, 1);
	for (int i = 0; i < 12; i++) {
		(void)m.Step(clock_ns);
		clock_ns += 500'000'000ull;
	}
	CHECK_EQ(f.says, 1);
	CHECK(f.line2 == VerdictWords(Verdict::OrphanLabel));
	CHECK(m.Said());
	CHECK(m.MessageMs() >= 3000 && m.MessageMs() <= 3500);
	const auto text = ReadFile(s.report);
	CHECK(text.find("verdict orphan-label") != std::string::npos);
	CHECK(text.find("label") != std::string::npos && text.find("0xdead0") != std::string::npos);
	CHECK(text.find("renderer lines here") != std::string::npos);
	// over: a flip, the message goes
	End(w);
	f.flips = 1;
	(void)m.Step(clock_ns);
	CHECK_EQ(f.clears, 1);
	CHECK(!m.Said());
	// value 1 changed nothing: the registry is empty again, and the monitor wrote one report
	WaitView v[kSlots];
	CHECK_EQ(Snapshot(v, kSlots, clock_ns), 0u);
	g_clock.store(nullptr);
	g_level.store(0);
	// rcreview 12-15: the closing line claims a saved report only when one is on disk
	Decision d;
	d.verdict = Verdict::OrphanLabel;
	char lines[3][128];
	Lines(d, true, lines, true);
	CHECK(std::string(lines[2]).find("report was saved") != std::string::npos);
	Lines(d, true, lines, false);
	CHECK(std::string(lines[2]) == "You can close the window.");
	// a monitor without a report path: the close line (KEEL_STALL_CLOSE_S) does not claim one
	Fake     g;
	Settings s2   = s;
	s2.report     = "";
	s2.model.close_ms = 1000;
	Providers p2  = p;
	p2.ctx        = &g;
	static std::string last3;
	p2.say = [](void*, const char* l1, const char*, const char* l3) { if (l1 != nullptr && l3 != nullptr) last3 = l3; };
	Monitor m2;
	CHECK(m2.Configure(s2, p2));
	g_clock.store(+[] { return clock_ns; });
	g_level.store(1);
	const int w2 = Begin(Site::Label, 0xbeef0, 1);
	for (int i = 0; i < 20; i++) {
		(void)m2.Step(clock_ns);
		clock_ns += 500'000'000ull;
	}
	End(w2);
	CHECK(last3 == "You can close the window.");
	g_clock.store(nullptr);
	g_level.store(0);
}

// Micro-benchmark of the on-path cost (ns per Scope, watch off and on, one thread and 4 threads on distinct work). Prints the
// numbers; the checks are loose bounds that catch a regression to a contended or fenced path, not a stopwatch of the machine.
double NsPerScope(int level, int threads, uint32_t iters) {
	g_level.store(level);
	std::atomic<int> ready {0};
	std::atomic<bool> go {false};
	std::vector<std::thread> ts;
	std::atomic<uint64_t> sink {0}, cpu_ns {0};
	for (int t = 0; t < threads; t++) {
		ts.emplace_back([&, t] {
			ready.fetch_add(1);
			while (!go.load()) {}
			uint64_t acc = 0;
			const uint64_t c0 = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID); // CPU time of this thread: a busy machine does not count
			for (uint32_t i = 0; i < iters; i++) {
				Scope s(Site::GpuTick, i, static_cast<uint64_t>(t));
				acc += i;
			}
			cpu_ns.fetch_add(clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - c0);
			sink.fetch_add(acc);
		});
	}
	while (ready.load() < threads) {}
	go.store(true);
	for (auto& t: ts) t.join();
	g_level.store(1);
	return static_cast<double>(cpu_ns.load()) / static_cast<double>(iters) / threads; // CPU ns per Scope
}
void Bench() {
	constexpr uint32_t kN = 2'000'000;
	(void)NsPerScope(1, 1, 100000); // warm
	const double off1 = NsPerScope(0, 1, kN), on1 = NsPerScope(1, 1, kN);
	const double off4 = NsPerScope(0, 4, kN), on4 = NsPerScope(1, 4, kN);
	std::printf("bench ns/scope: off 1t %.2f, on 1t %.2f; off 4t %.2f, on 4t %.2f\n", off1, on1, off4, on4);
#if defined(__SANITIZE_THREAD__) || (defined(__has_feature) && __has_feature(thread_sanitizer))
	constexpr bool kTimed = false; // instrumented: the numbers say nothing about the real cost
#else
	constexpr bool kTimed = true;
#endif
	CHECK(!kTimed || off1 < 3.0);
	CHECK(!kTimed || on1 < 25.0);
	CHECK(!kTimed || on4 < 120.0);
	WaitView v[kSlots];
	CHECK_EQ(Snapshot(v, kSlots, NowNs()), 0u);
}

} // namespace

// rcreview 12-15: ClearDebtProvider returns only after a running question has left the provider (its owner is destroyed next: the
// Kyty GuestGpu at ShutdownGpu, the Keel EngineCore); after it no question reaches the provider. Negative control: without the wait
// in ClearDebtProvider `left` is false when it returns.
std::atomic<bool> g_in_provider {false}, g_left {false};
std::atomic<int>  g_provider_calls {0};
bool SlowProvider(void*, Debt& out) {
	g_provider_calls.fetch_add(1);
	g_in_provider.store(true);
	std::this_thread::sleep_for(std::chrono::milliseconds(50));
	out = {7, 3, 0x1000};
	g_left.store(true);
	return true;
}
void DebtProviderShutdown() {
	int owner = 0;
	SetDebtProvider(1, &SlowProvider, &owner);
	Debt        got;
	std::thread asker([&] { (void)AskDebt(1, got); });
	while (!g_in_provider.load()) std::this_thread::yield();
	ClearDebtProvider(1, &owner);
	CHECK(g_left.load()); // the running question had finished
	asker.join();
	CHECK(got.id == 7);
	Debt after;
	CHECK(!AskDebt(1, after) && after.id == 0); // gone
	CHECK(g_provider_calls.load() == 1);
	// another owner's clear leaves it (and still returns)
	SetDebtProvider(1, &SlowProvider, &owner);
	int other = 0;
	ClearDebtProvider(1, &other);
	CHECK(AskDebt(1, after) && after.id == 7);
	ClearDebtProvider(1, &owner);
}

int main() {
	DebtProviderShutdown();
	ModelRows();
	RegistryTests();
	InjectWords();
	Words();
	MonitorEndToEnd();
	Bench();
	return Finish("KeelStallTests");
}
