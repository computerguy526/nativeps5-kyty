// KYTY_LIMITER unit test (renderer/limiterLogic.h, header only). Standalone:
//   clang++ -std=c++20 -O2 -Isrc tests/LimiterTests.cpp -o /tmp/limiter_tests && /tmp/limiter_tests
// CMake target: limiter_tests.
#include "graphics/host_gpu/renderer/limiterLogic.h"

#include <cstdio>
#include <cstring>

using namespace Libs::Graphics::LimiterLogic;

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

static Frame Make(double window_ms) {
	Frame f;
	f.window_ns = static_cast<uint64_t>(window_ms * 1e6);
	return f;
}
static void Set(Frame& f, Bucket b, double ms) {
	f.ns[static_cast<size_t>(b)] = static_cast<uint64_t>(ms * 1e6);
}
static Verdict V(const Frame& f, uint64_t median_ms = 0, size_t samples = 0) {
	return Classify(f, median_ms * kMs, samples);
}

int main() {
	// buckets plus work always add up to the window
	{
		Frame f = Make(50);
		Set(f, Bucket::WaitDrain, 9);
		Set(f, Bucket::Idle, 5);
		Set(f, Bucket::HeadWait, 3);
		CHECK(f.Accounted() + f.Work() == f.window_ns);
		CHECK(f.Work() == 33 * kMs);
		Set(f, Bucket::Blocked, 100); // an overrun is clamped, never negative
		CHECK(f.Work() == 0);
	}
	// each verdict rule from a hand-made frame
	{
		Frame f = Make(20);
		f.gpu_busy_ns = 19 * kMs;
		CHECK(V(f).kind == Kind::Gpu);
		f.gpu_busy_ns = 17 * kMs; // 0.85 W: not GPU
		Set(f, Bucket::WaitUnmap, 2);
		CHECK(V(f).kind != Kind::Gpu);

		Frame s = Make(50);
		Set(s, Bucket::WaitDrain, 6);
		Set(s, Bucket::WaitUnmap, 5);
		auto v = V(s);
		CHECK(v.kind == Kind::Sync && v.reason == static_cast<uint8_t>(Bucket::WaitDrain));
		Set(s, Bucket::WaitUnmap, 12);
		v = V(s);
		CHECK(v.kind == Kind::Sync && v.reason == static_cast<uint8_t>(Bucket::WaitUnmap));

		Frame c = Make(50);
		Set(c, Bucket::WaitDrain, 3);
		Set(c, Bucket::Idle, 2);
		CHECK(V(c).kind == Kind::Cp); // work 45 >= 0.8 W
		Frame c2 = Make(50);
		Set(c2, Bucket::HeadWait, 20);
		Set(c2, Bucket::RecWait, 10);
		Set(c2, Bucket::Idle, 10);
		CHECK(V(c2).kind == Kind::Cp); // work 10 + headwait 20 + recwait 10 = 40 = 0.8 W

		Frame g = Make(50);
		Set(g, Bucket::Idle, 15);
		Set(g, Bucket::WaitDrain, 3);
		CHECK(V(g).kind == Kind::Guest);
		Frame m = Make(50);
		Set(m, Bucket::Idle, 8);
		Set(m, Bucket::WaitDrain, 6);
		Set(m, Bucket::Compile, 10);
		CHECK(V(m).kind == Kind::Mixed);

		Frame cap = Make(33);
		cap.hold_ns = 6 * kMs; // 0.18 W
		cap.gpu_busy_ns = 32 * kMs;
		CHECK(V(cap).kind == Kind::Cap); // CAP before GPU
		CHECK(V(Make(0)).kind == Kind::Mixed);
	}
	// the lead bound is GPU evidence, never SYNC
	{
		Frame f = Make(20);
		Set(f, Bucket::WaitLead, 10);
		CHECK(f.GpuWaits() == 0);
		CHECK(V(f).kind != Kind::Sync);
	}
	// section 1.2 fixtures (ms per frame)
	{
		Frame cine = Make(49.9); // ic_b cinematic: drain 9.0, other 4.1 + 2.1 (waits 0.31 W), GPU 0.54
		Set(cine, Bucket::WaitDrain, 9.0);
		Set(cine, Bucket::WaitOther, 6.2);
		Set(cine, Bucket::Starved, 0.6);
		cine.gpu_busy_ns = static_cast<uint64_t>(0.54 * 49.9 * 1e6);
		auto v = V(cine);
		CHECK(v.kind == Kind::Sync && v.reason == static_cast<uint8_t>(Bucket::WaitDrain));
		Frame logos = Make(35.3);
		Set(logos, Bucket::WaitDrain, 8.2);
		Set(logos, Bucket::WaitOther, 10.3);
		Set(logos, Bucket::Idle, 4.0);
		logos.gpu_busy_ns = static_cast<uint64_t>(0.72 * 35.3 * 1e6);
		CHECK(V(logos).kind == Kind::Sync);
		Frame r1b = Make(63); // r1b cinematic: SYNC with work 0.72
		Set(r1b, Bucket::WaitDrain, 9.5);
		Set(r1b, Bucket::WaitOther, 6.2);
		Set(r1b, Bucket::HeadWait, 0.5);
		CHECK(V(r1b).kind == Kind::Sync);
		Frame astro = Make(19.2); // ASTRO B1: GPU spans 99 %
		Set(astro, Bucket::Idle, 6.0);
		Set(astro, Bucket::WaitOther, 2.5);
		astro.gpu_busy_ns = static_cast<uint64_t>(0.99 * 19.2 * 1e6);
		CHECK(V(astro).kind == Kind::Gpu);
		Frame load = Make(102.6); // p8b w6: load + unmap drains
		Set(load, Bucket::WaitUnmap, 17.8);
		Set(load, Bucket::WaitDrain, 4.9);
		Set(load, Bucket::WaitOther, 8.9);
		Set(load, Bucket::Idle, 36.0);
		v = V(load);
		CHECK(v.kind == Kind::Sync && v.reason == static_cast<uint8_t>(Bucket::WaitUnmap));
	}
	// hitch: warm-up shorter than 120 frames, thresholds, largest bucket
	{
		RunningMedian med;
		for (int i = 0; i < 20; i++) {
			med.Add(20 * kMs);
		}
		CHECK(med.Size() == 20 && med.Median() == 20 * kMs);
		Frame h = Make(70); // > max(40, 45)
		Set(h, Bucket::Compile, 40);
		auto v = Classify(h, med.Median(), med.Size());
		CHECK(v.kind == Kind::Hitch && v.reason == static_cast<uint8_t>(Bucket::Compile));
		Frame near = Make(44); // above 2x but below median + 25
		CHECK(Classify(near, med.Median(), med.Size()).kind != Kind::Hitch);
		Frame work = Make(80);
		CHECK(Classify(work, med.Median(), med.Size()).reason == BucketCount); // largest bucket is work
		CHECK(Classify(h, med.Median(), 15).kind != Kind::Hitch);              // too few frames: no hitch yet
		Frame none = Make(500);
		CHECK(Classify(none, 0, 0).kind != Kind::Hitch);
	}
	// running median: slides over the last 120 windows
	{
		RunningMedian med;
		for (int i = 0; i < 200; i++) {
			med.Add(static_cast<uint64_t>(i < 100 ? 10 : 30) * kMs);
		}
		CHECK(med.Size() == kMedianFrames);
		CHECK(med.Median() == 30 * kMs); // the 10 ms frames (first 100) have mostly left the window
		RunningMedian small;
		small.Add(5);
		small.Add(1);
		small.Add(9);
		CHECK(small.Median() == 5);
	}
	// GPU-interval clipping: a span over two windows is split, never double counted
	{
		GpuIntervals g;
		g.Push(5 * kMs, 15 * kMs);
		CHECK(g.Busy(0, 10 * kMs) == 5 * kMs);
		CHECK(g.Busy(10 * kMs, 20 * kMs) == 5 * kMs);
		CHECK(g.Busy(0, 20 * kMs) == 10 * kMs);
		g.Push(12 * kMs, 18 * kMs); // overlap is merged
		CHECK(g.Busy(0, 20 * kMs) == 13 * kMs);
		g.Push(30 * kMs, 30 * kMs); // empty: ignored
		CHECK(g.Busy(25 * kMs, 40 * kMs) == 0);
		CHECK(g.Busy(10, 10) == 0);
		GpuIntervals w;
		for (uint64_t i = 0; i < 3000; i++) { // wraps the ring
			w.Push(i * 10 * kMs, i * 10 * kMs + 5 * kMs);
		}
		CHECK(w.Busy(2990 * 10 * kMs, 3000 * 10 * kMs) == 50 * kMs);
	}
	// event packing round trips
	{
		Event1 e;
		e.frame = 123456789;
		e.verdict = 3;
		e.reason = 5;
		e.hitch = 11;
		e.window_us = 66070;
		e.work_us = 13500;
		e.wait_us = 18800;
		e.guest_us = 33800;
		e.gpu_us = 23500;
		e.hold_us = 4000;
		const auto u = Unpack1(Pack(e));
		CHECK(u.frame == e.frame && u.verdict == 3 && u.reason == 5 && u.hitch == 11);
		CHECK(u.window_us == 66070 && u.work_us == 13500 && u.wait_us == 18800 && u.guest_us == 33800);
		CHECK(u.gpu_us == 23500 && u.hold_us == 4000);
		Event2 d;
		d.top_wait_us = 9000;
		d.full_drains = 7;
		d.unmaps = 3;
		d.compile_us = 120;
		d.lock_us = 40;
		d.queue_age_us = 800;
		d.guest_cpu_us = 5000;
		d.present_us = 50000;
		d.draws = 1234;
		const auto w = Unpack2(Pack(d));
		CHECK(w.top_wait_us == 9000 && w.full_drains == 7 && w.unmaps == 3 && w.compile_us == 120 && w.lock_us == 40);
		CHECK(w.queue_age_us == 800 && w.guest_cpu_us == 5000 && w.present_us == 50000 && w.draws == 1234);
		Event1 big;
		big.window_us = 1ull << 40; // saturates, never spills into the neighbour
		big.work_us   = 5;
		const auto b = Unpack1(Pack(big));
		CHECK(b.window_us == 0xFFFFFFFFull && b.work_us == 5);
		// Pack1/Pack2 from a frame
		Frame f = Make(50);
		Set(f, Bucket::WaitDrain, 9);
		Set(f, Bucket::Compile, 2);
		f.full_drains = 1;
		const auto v = V(f);
		const auto p = Unpack1(Pack1(f, v));
		CHECK(p.window_us == 50000 && p.wait_us == 9000);
		const auto q = Unpack2(Pack2(f));
		CHECK(q.top_wait_us == 9000 && q.compile_us == 2000 && q.full_drains == 1);
	}
	// summary line and CSV
	{
		Summary s;
		Frame f = Make(50);
		Set(f, Bucket::WaitDrain, 10);
		f.gpu_busy_ns = 27 * kMs;
		s.gpu_source = true;
		for (int i = 0; i < 4; i++) {
			s.Add(f, V(f));
		}
		for (int i = 0; i < 8; i++) { // several presents per frame all count
			s.AddInterval(50 * kMs);
		}
		CHECK(s.n_intervals == 8);
		char line[1024];
		FormatSummary(s, line, sizeof(line));
		CHECK(std::strncmp(line, "Limiter 10s: frames 4 wall 50.00 ms/frame", 41) == 0);
		CHECK(std::strstr(line, "SYNC 100% (drain 100 other 0 unmap 0 bda 0)") != nullptr);
		CHECK(std::strstr(line, "interval p50 50.00") != nullptr);
		CHECK(std::strstr(line, "gpu 6.75 (14%)") != nullptr || std::strstr(line, "gpu 27.00 (54%)") != nullptr);
		s.gpu_source = false;
		FormatSummary(s, line, sizeof(line));
		CHECK(std::strstr(line, "gpu n/a ms/frame") != nullptr);
		char csv[512];
		CHECK(FormatCsv(f, V(f), csv, sizeof(csv)) > 20);
		CHECK(std::strstr(csv, ",SYNC,drain,") != nullptr);
		Summary empty;
		FormatSummary(empty, line, sizeof(line));
		CHECK(std::strcmp(line, "Limiter 10s: frames 0") == 0);
		const double us[] = {10000, 20000, 10000, 20000};
		const auto st = Stats(us, 4);
		CHECK(st.judder > 9.99 && st.judder < 10.01);
	}
	// nps5 lazyset P0: BDA write settles are their own SYNC reason (the PPSA34056-like in-game frame:
	// 2.3 settles per frame, every one a full drain, used to land in "other")
	{
		CHECK(kWaitReasons == 7 && IsGpuWait(Bucket::WaitBda) && !IsGpuWait(Bucket::WaitLead));
		CHECK(std::strcmp(BucketName(static_cast<size_t>(Bucket::WaitBda)), "bda") == 0);
		CHECK(std::strcmp(BucketName(static_cast<size_t>(Bucket::WaitLead)), "lead") == 0);
		CHECK(std::strcmp(BucketName(BucketCount), "work") == 0);
		Frame f = Make(32.8);
		Set(f, Bucket::WaitBda, 11.3);
		Set(f, Bucket::WaitOther, 0.4);
		Set(f, Bucket::Starved, 1.0);
		f.gpu_busy_ns = static_cast<uint64_t>(22.2 * 1e6);
		auto v = V(f);
		CHECK(v.kind == Kind::Sync && v.reason == static_cast<uint8_t>(Bucket::WaitBda));
		CHECK(f.GpuWaits() == static_cast<uint64_t>(11.3 * 1e6) + static_cast<uint64_t>(0.4 * 1e6));
		Summary s;
		f.full_drains = 2;
		for (int i = 0; i < 4; i++) {
			s.Add(f, V(f));
		}
		char line[1024];
		FormatSummary(s, line, sizeof(line));
		CHECK(std::strstr(line, "SYNC 100% (drain 0 other 0 unmap 0 bda 100)") != nullptr);
		CHECK(std::strstr(line, "full drains/f 2.00") != nullptr);
		char csv[512];
		CHECK(FormatCsv(f, v, csv, sizeof(csv)) > 20);
		CHECK(std::strstr(csv, ",SYNC,bda,") != nullptr);
		CHECK(std::strstr(CsvHeader(), "wait_other_us,wait_bda_us,wait_lead_us,") != nullptr);
		// one column per bucket: header and row have the same number of fields
		size_t header_fields = 1, row_fields = 1;
		for (const char* c = CsvHeader(); *c != 0; c++) header_fields += *c == ',' ? 1u : 0u;
		for (const char* c = csv; *c != 0; c++) row_fields += *c == ',' ? 1u : 0u;
		CHECK(header_fields == row_fields && header_fields == 5 + BucketCount + 6);
		// other 400 us, then the bda column (11300 us), then lead 0
		CHECK(std::strstr(csv, ",400,11300,0,") != nullptr);
		const auto e = Unpack1(Pack1(f, v));
		CHECK(e.reason == static_cast<uint8_t>(Bucket::WaitBda) && e.wait_us == 11700);
	}
	// BucketStack: exclusive nesting, clock passed in
	{
		BucketStack st;
		st.Enter(Bucket::WaitOther, 100);
		st.Enter(Bucket::WaitLead, 110); // nested: its 30 ns leave the parent
		st.Exit(140);
		st.Exit(160);
		CHECK(st.ns[static_cast<size_t>(Bucket::WaitLead)] == 30);
		CHECK(st.ns[static_cast<size_t>(Bucket::WaitOther)] == 30); // 60 total - 30 nested
		CHECK(st.Depth() == 0 && st.calls[static_cast<size_t>(Bucket::WaitLead)] == 1);
		// a frame boundary inside open scopes: charged up to the boundary, then restarted
		BucketStack f;
		f.Enter(Bucket::Idle, 0);
		f.Enter(Bucket::Starved, 10);
		f.Flush(50); // starved 40, idle 10
		CHECK(f.ns[static_cast<size_t>(Bucket::Starved)] == 40 && f.ns[static_cast<size_t>(Bucket::Idle)] == 10);
		f.ResetCounts();
		f.Exit(70); // starved 20 more
		f.Exit(90); // idle: (90-50) - 20 nested = 20
		CHECK(f.ns[static_cast<size_t>(Bucket::Starved)] == 20 && f.ns[static_cast<size_t>(Bucket::Idle)] == 20);
		// buckets plus the rest add up to the wall time
		BucketStack w;
		w.Enter(Bucket::WaitDrain, 5);
		w.Exit(25);
		w.Enter(Bucket::Blocked, 30);
		w.Exit(40);
		uint64_t sum = 0;
		for (const auto v: w.ns) {
			sum += v;
		}
		CHECK(sum == 30 && sum <= 40);
		// overflow past the depth limit never corrupts, Exit with nothing open is ignored
		BucketStack o;
		for (uint32_t i = 0; i < BucketStack::kMaxDepth + 3; i++) {
			o.Enter(Bucket::HeadWait, 10 + i);
		}
		for (uint32_t i = 0; i < BucketStack::kMaxDepth + 3; i++) {
			o.Exit(100 + i);
		}
		CHECK(o.Depth() == 0);
		o.Exit(500);
		CHECK(o.Depth() == 0);
	}
	// PendingQueue: a frame waits for the GPU intervals of its window, timeout for an idle GPU
	{
		PendingQueue q;
		int          done = 0;
		uint64_t     last_end = 0;
		const auto   fin = [&](PendingFrame& p) { done++; last_end = p.end; };
		PendingFrame a;
		a.end = 100;
		q.Push(a, 50, fin); // newest GPU end 50 < 100: held
		CHECK(done == 0 && q.Size() == 1);
		PendingFrame b;
		b.end = 200;
		q.Push(b, 120, fin); // 120 >= 100: a released; b held
		CHECK(done == 1 && last_end == 100 && q.Size() == 1);
		PendingFrame c;
		c.end = 300;
		q.Push(c, 120, fin);
		q.Push(c, 120, fin);
		CHECK(done == 1);
		q.Push(c, 120, fin); // b is now 3 boundaries old: timeout releases it, in order
		CHECK(done >= 2 && last_end >= 200);
		PendingQueue idle; // a GPU that never pushes: every frame is released after the timeout
		int          n = 0;
		for (int i = 0; i < 20; i++) {
			PendingFrame p;
			p.end = 1000 + static_cast<uint64_t>(i);
			idle.Push(p, 0, [&](PendingFrame&) { n++; });
		}
		CHECK(n >= 20 - static_cast<int>(kFinalizeTimeoutFrames) - 1 && idle.Size() <= kFinalizeTimeoutFrames + 1);
	}
	// GpuIntervals: newest end, newest-to-oldest scan with an old interval left of the window
	{
		GpuIntervals g;
		CHECK(g.NewestEnd() == 0);
		g.Push(0, 5 * kMs);
		g.Push(20 * kMs, 30 * kMs);
		CHECK(g.NewestEnd() == 30 * kMs);
		CHECK(g.Busy(10 * kMs, 40 * kMs) == 10 * kMs);
		CHECK(g.Busy(0, 40 * kMs) == 15 * kMs);
	}
	// KYTY_LIMITER value parsing
	{
		CHECK(ParseSwitch(nullptr) == -1 && ParseSwitch("") == -1);
		CHECK(ParseSwitch("0") == 0 && ParseSwitch("off") == 0 && ParseSwitch("OFF") == 0 && ParseSwitch("False") == 0 &&
		      ParseSwitch("no") == 0);
		CHECK(ParseSwitch("1") == 1 && ParseSwitch("on") == 1 && ParseSwitch("offx") == 1);
	}
	std::printf("limiter_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
