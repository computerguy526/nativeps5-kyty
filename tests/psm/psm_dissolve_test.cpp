// The opt-in particle cap and low-resolution path (psm_dissolve.h). Synthetic passes and GPU completions, CPU only.

#include "graphics/psm/psm_dissolve.h"
#if __has_include("psm_test.h")
#include "psm_test.h"
#else
// Also runnable in the standalone renderer extract.
#include <cstdio>
#define PSM_CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #expr); std::abort(); } } while (false)
#define PSM_EQ(a, b) PSM_CHECK((a) == (b))
#define PSM_TEST(name) static void name(); static int run_##name = (std::puts(#name), name(), 0); static void name()
#define PSM_TEST_MAIN() int main() { return 0; }
#endif

#include <initializer_list>
#include <limits>

using namespace Libs::Graphics::Psm::Dissolve;

namespace {

constexpr Draw Glow {Vertex, Pixel, 1280, 720, 115, 1, 7, 1, 1, 16894,
                     true, 4, 0, 1, true, true, false, 3, false};

// Like the encoder, decide first. The GPU result is available only to subsequent draws.
Decision Frame(Governor& g, uint64_t frame, double ms) {
	const Decision d = g.Plan(frame, frame + 1, 1);
	g.Complete({frame, frame + 1, d.cap}, ms);
	return d;
}

} // namespace

PSM_TEST(dissolve_default_off) {
	PSM_CHECK(Threshold(nullptr, nullptr) == 0 && Threshold(nullptr, "1") == 0);
	PSM_CHECK(Threshold("0", "10") == 0 && Threshold("1", nullptr) == 12);
	PSM_CHECK(Threshold("1", "9.5") == 9.5 && Threshold("1", "12ms") == 0);
	PSM_CHECK(Threshold("1", "-1") == 0 && Threshold("1", "0") == 0);
	PSM_CHECK(Threshold("1", "inf") == 0 && Threshold("1", "nan") == 0);
	Governor g;
	for (uint64_t i = 0; i < 10; i++) PSM_CHECK(!Frame(g, i, 50).cap);
}

PSM_TEST(dissolve_only_the_additive_depth_draw) {
	PSM_CHECK(Matches(Glow));
	auto d = Glow;
	d.blend = false;
	PSM_CHECK(!Matches(d)); // opaque, stale blend factors
	d = Glow;
	d.dst = 5;
	PSM_CHECK(!Matches(d)); // src alpha, one minus src alpha
	d = Glow;
	d.op = 1;
	PSM_CHECK(!Matches(d));
	d = Glow;
	d.src = 1;
	PSM_CHECK(!Matches(d));
	d = Glow;
	d.test = false;
	PSM_CHECK(!Matches(d));
	d = Glow;
	d.write = false;
	PSM_CHECK(!Matches(d));
	d = Glow;
	d.stencil = true;
	PSM_CHECK(!Matches(d));
	d = Glow;
	d.instances = 1;
	PSM_CHECK(!Matches(d));
	d = Glow;
	d.side_effects = true;
	PSM_CHECK(!Matches(d));
	d = Glow;
	d.ps ^= 1;
	PSM_CHECK(!Matches(d));
	d = Glow;
	d.vs ^= 1;
	PSM_CHECK(!Matches(d));
	d = Glow;
	d.samples = 4;
	PSM_CHECK(!Matches(d));
	d = Glow;
	d.format = 71;
	PSM_CHECK(!Matches(d));
	d = Glow;
	d.width = 640;
	PSM_CHECK(!Matches(d));
}

PSM_TEST(dissolve_only_fragment_time_counts) {
	const Clocks before {100, 500}, after {40000100, 2500};
	// A 40 ms command buffer, of which these 500 GPU ticks cost only 10 ms.
	PSM_CHECK(FragmentMs(before, after, 1000, 1500) == 10);
	PSM_CHECK(FragmentMs(before, after, 1500, 1000) == 0);
	PSM_CHECK(FragmentMs(before, after, 0, 1500) == 0);
	PSM_CHECK(FragmentMs(before, after, 1000, UINT64_MAX) == 0);
	PSM_CHECK(FragmentMs(before, before, 1000, 1500) == 0);
}

PSM_TEST(dissolve_threshold_and_hysteresis) {
	Governor g(10);
	PSM_CHECK(!Frame(g, 0, 11).cap);
	PSM_CHECK(!Frame(g, 1, 10).cap); // equality breaks the streak
	PSM_CHECK(!Frame(g, 2, 11).cap);
	PSM_CHECK(!Frame(g, 3, 12).cap);
	const auto first = Frame(g, 4, 5);
	PSM_CHECK(first.cap && first.engaged && first.ms == 12);
	PSM_EQ(first.Instances(Glow.instances), 8447u);
	const auto next = Frame(g, 5, 4);
	PSM_CHECK(next.cap && !next.engaged); // cap's own reduction must not cause flapping
	PSM_CHECK(Frame(g, 6, 3.99).cap);
	PSM_CHECK(!Frame(g, 7, 15).cap);
	PSM_CHECK(!Frame(g, 8, 15).cap);
	PSM_CHECK(Frame(g, 9, 8).engaged);
}

PSM_TEST(dissolve_single_draw_and_fresh_history) {
	Governor g(10);
	Frame(g, 0, 19);
	Frame(g, 1, 19);
	PSM_EQ(g.Plan(2, 3, 2).Instances(Glow.instances), Glow.instances); // continuation, even when hot
	PSM_CHECK(!Frame(g, 3, 20).cap);
	PSM_CHECK(!Frame(g, 4, 20).cap);
	PSM_CHECK(!Frame(g, 6, 20).cap); // effect absent for one present
	PSM_CHECK(!Frame(g, 7, 20).cap);
	PSM_CHECK(Frame(g, 8, std::numeric_limits<double>::quiet_NaN()).cap);
	PSM_CHECK(!Frame(g, 9, 20).cap);
	PSM_CHECK(!Frame(g, 10, 0).cap);
	PSM_CHECK(!Frame(g, 11, 20).cap);
	PSM_CHECK(!Frame(g, 12, 20).cap);
	PSM_CHECK(!g.Plan(13, 14, 0).cap); // failed pipeline, no draw
}

PSM_TEST(dissolve_delayed_completions) {
	Governor g(10);
	PSM_CHECK(!g.Plan(0, 10, 1).cap);
	PSM_CHECK(!g.Plan(1, 11, 1).cap);
	g.Complete({0, 10, false}, 13);
	PSM_CHECK(!g.Plan(2, 12, 1).cap);
	g.Complete({1, 11, false}, 13);
	g.Complete({0, 10, false}, 1); // old result cannot supersede the latest
	PSM_CHECK(g.Plan(3, 13, 1).cap);
	g.Complete({2, 12, false}, 7.99); // still a full-cost sample, release below 8
	PSM_CHECK(!g.Plan(4, 14, 1).cap);
	g.Complete({3, 13, true}, 17); // late capped result cannot re-arm
	g.Complete({4, 14, false}, 17);
	PSM_CHECK(!g.Plan(5, 15, 1).cap);
	g.Complete({5, 15, false}, 17);
	for (uint64_t f = 6; f <= 9; f++) PSM_CHECK(g.Plan(f, f + 10, 1).cap);
	PSM_CHECK(!g.Plan(10, 20, 1).cap); // callbacks stalled
	g.Complete({8, 18, false}, 18);
	g.Complete({9, 19, false}, 18);
	PSM_CHECK(!g.Plan(11, 21, 1).cap);
}

PSM_TEST(dissolve_lowres_selection) {
	PSM_CHECK(Select(nullptr, nullptr, nullptr).ms == 0);
	PSM_CHECK(Select(nullptr, "1", nullptr).ms == 0 && Select(nullptr, "3", "12").ms == 0);
	PSM_CHECK(Select("0", "2x", "5").ms == 0 && Select("0", "4", "nan").ms == 0);
	PSM_CHECK(Select("0", "2", nullptr).ms == 12 && Select("0", "2", nullptr).divisor == 2);
	PSM_CHECK(Select(nullptr, "4", "7.5").ms == 7.5 && Select(nullptr, "4", "7.5").divisor == 4);
	PSM_CHECK(Select("1", "0", "9").ms == 9 && Select("1", "0", "9").divisor == 0);
	PSM_CHECK(Select("1", "4", "9").divisor == 4);
}

PSM_TEST(dissolve_lowres_sizes_and_scissors) {
	PSM_EQ(Reduced(1280, 0), 1280u);
	PSM_EQ(ReduceSpan(7, 0, 0).origin, 7u);
	PSM_EQ(Reduced(1280, 2), 640u);
	PSM_EQ(Reduced(720, 2), 360u);
	PSM_EQ(Reduced(1280, 4), 320u);
	PSM_EQ(Reduced(720, 4), 180u);
	PSM_EQ(Reduced(721, 4), 181u);
	PSM_EQ(Reduced(1, 4), 1u);
	PSM_EQ(Reduced(0, 2), 0u);
	const auto x = ReduceSpan(7, 2, 4);
	PSM_CHECK(x.origin == 1 && x.length == 2);
	const auto y = ReduceSpan(717, 3, 2);
	PSM_CHECK(y.origin == 358 && y.length == 2);
	PSM_EQ(ReduceSpan(7, 0, 4).length, 0u);
}

PSM_TEST(dissolve_lowres_timing) {
	for (const auto scale: {2u, 4u}) {
		Governor g(12);
		const auto frame = [&](uint64_t f, double ms) {
			auto plan = g.Plan(f, f + 1, 1, scale);
			PSM_CHECK(!plan.cap && plan.Instances(16894) == 16894);
			g.Complete({f, f + 1, plan.cap, plan.divisor}, ms);
			return plan;
		};
		PSM_CHECK(!frame(0, 14).divisor);
		PSM_CHECK(!frame(1, 12).divisor); // strictly greater
		PSM_CHECK(!frame(2, 13.6).divisor);
		PSM_CHECK(!frame(3, 14.1).divisor);
		const auto first = frame(4, 16.0 / (scale * scale));
		PSM_CHECK(first.engaged && first.divisor == scale && first.ms == 14.1);
		PSM_CHECK(frame(5, 9.0 / (scale * scale)).divisor == scale);
		PSM_CHECK(!frame(6, 20).divisor); // below scaled release threshold
		PSM_CHECK(!frame(7, 20).divisor);
		PSM_CHECK(g.Plan(8, 9, 1, scale).divisor == scale);
		const auto continuation = g.Plan(8, 9, 2);
		PSM_CHECK(!continuation.cap && !continuation.divisor);
		g.Complete({8, 9, false, scale}, 20);
		PSM_CHECK(!frame(9, 20).divisor && !frame(10, 20).divisor);
		PSM_CHECK(!frame(12, 20).divisor); // missed present
	}
}

PSM_TEST(dissolve_all_unset_original_behaviour) {
	const auto opt = Select(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
	PSM_CHECK(opt.ms == 0 && opt.divisor == 0 && opt.stride == 1 && opt.skip == 1 && opt.passes == 2 && !opt.always);
	// Tuning flags alone never opt in.
	PSM_CHECK(Select(nullptr, nullptr, "8", nullptr, nullptr, "1", "1").ms == 0);
	PSM_CHECK(Select(nullptr, nullptr, nullptr, "9", "4", "1", "1").ms == 0);
	PSM_CHECK(Select(nullptr, nullptr, "nan", "4", "2", "1", "1").ms == 0);
	Governor g(opt);
	for (uint64_t f = 0; f < 10; ++f) {
		const auto d = g.Plan(f, f + 1, 1);
		PSM_CHECK(!d.cap && !d.engaged && d.divisor == 0 && d.stride == 1 && !d.skip);
		PSM_EQ(d.Instances(Glow.instances), Glow.instances);
		uint32_t calls = 0;
		d.IssueRanges(Glow.instances, [&](uint32_t start, uint32_t count) {
			PSM_CHECK(start == 0 && count == Glow.instances);
			++calls;
		});
		PSM_EQ(calls, 1u);
		g.Complete({f, f + 1, d.cap, d.divisor, d.stride}, 50);
	}
}

PSM_TEST(dissolve_stride_skip_selection) {
	const auto s4 = Select(nullptr, nullptr, "8", "4", nullptr, "1", nullptr);
	PSM_CHECK(s4.ms == 8 && s4.divisor == 0 && s4.stride == 4 && s4.skip == 1 && s4.passes == 1 && !s4.always);
	const auto s8 = Select(nullptr, nullptr, "8", "8", nullptr, "1", nullptr);
	PSM_CHECK(s8.ms == 8 && s8.stride == 8 && s8.passes == 1);
	const auto sk = Select(nullptr, nullptr, nullptr, nullptr, "3", "2", nullptr);
	PSM_CHECK(sk.ms == 12 && sk.stride == 1 && sk.skip == 3 && sk.passes == 2);
	const auto both = Select(nullptr, nullptr, "11.5", "4", "3", "bad", "1");
	PSM_CHECK(both.ms == 11.5 && both.stride == 4 && both.skip == 3 && both.passes == 2 && both.always);
	// Lowres takes precedence over stride/skip; never stack them.
	const auto lr = Select("1", "2", "10", "4", "3", "1", "1");
	PSM_CHECK(lr.ms == 10 && lr.divisor == 2 && lr.stride == 1 && lr.skip == 1 && lr.passes == 1 && lr.always);
}

PSM_TEST(dissolve_stride_ranges) {
	for (uint32_t n = 2; n <= 8; ++n) {
		Decision d {false, true, 20, 0, n, false};
		auto check = [&](uint32_t total) {
			uint32_t sum = 0, calls = 0, last = 0;
			const auto kept = (uint64_t(total) + n - 1) / n;
			const auto bins = std::min<uint64_t>(16, kept);
			d.IssueRanges(total, [&](uint32_t start, uint32_t count) {
				PSM_CHECK(count && start >= last);
				PSM_CHECK(start >= uint64_t(total) * calls / bins);
				PSM_CHECK(uint64_t(start) + count <= uint64_t(total) * (calls + 1) / bins);
				last = start + count;
				sum += count;
				++calls;
			});
			PSM_CHECK(sum == kept && calls == bins);
		};
		for (uint32_t i = 0; i < 1024; ++i) check(i);
		check(16894);
		check(UINT32_MAX);
	}
	// Skip emits zero ranges; cap emits a single range from 0 of total/2.
	Decision skipped {false, false, 20, 0, 4, true};
	uint32_t skip_calls = 0;
	skipped.IssueRanges(16894, [&](uint32_t, uint32_t) { ++skip_calls; });
	PSM_EQ(skip_calls, 0u);
	Decision capped {true, true, 20, 0, 1, false};
	uint32_t cap_calls = 0;
	capped.IssueRanges(16894, [&](uint32_t start, uint32_t count) {
		PSM_CHECK(start == 0 && count == 8447);
		++cap_calls;
	});
	PSM_EQ(cap_calls, 1u);
}

PSM_TEST(dissolve_stride_and_skip_governor) {
	// Skip cadence (period 2 and 3)
	for (uint32_t period : {2u, 3u}) {
		Governor g(Options {12, 0, 1, period, 2, false});
		for (uint64_t f = 10; f <= 11; ++f) {
			PSM_EQ(g.Plan(f, f, 1).Instances(16894), 16894u);
			g.Complete({f, f, false, 0, 1}, 13);
		}
		for (uint64_t f = 12; f < 27; ++f) {
			const auto d = g.Plan(f, f, 1);
			PSM_CHECK(d.engaged == (f == 12));
			uint32_t calls = 0;
			d.IssueRanges(16894, [&](uint32_t start, uint32_t count) {
				PSM_CHECK(start == 0 && count == 16894);
				++calls;
			});
			PSM_EQ(calls, (f - 12) % period == 0 ? 1u : 0u);
			if (calls) g.Complete({f, f, d.cap, d.divisor, d.stride}, 10);
		}
		PSM_EQ(g.Plan(28, 28, 1).Instances(16894), 16894u); // frame gap resets
	}

	// Stride + skip combined with scaled release floor (12 * 0.8 / 4 = 2.4 ms)
	Governor g(Options {12, 0, 4, 3, 2, false});
	for (uint64_t f = 10; f <= 11; ++f) {
		PSM_EQ(g.Plan(f, f, 1).Instances(16894), 16894u);
		g.Complete({f, f, false, 0, 1}, 13);
	}
	const auto d12 = g.Plan(12, 12, 1);
	PSM_CHECK(d12.engaged && d12.stride == 4 && !d12.skip && !d12.cap);
	PSM_EQ(d12.Instances(16894), 4224u);
	PSM_CHECK(g.Plan(13, 13, 1).skip);
	g.Complete({12, 12, false, 0, 4}, 2.5); // above 2.4 -> stays hot
	PSM_CHECK(g.Plan(14, 14, 1).skip);
	const auto d15 = g.Plan(15, 15, 1);
	PSM_CHECK(!d15.skip && d15.stride == 4);
	g.Complete({15, 15, false, 0, 4}, 2.0); // below 2.4 -> releases
	const auto d16 = g.Plan(16, 16, 1);
	PSM_CHECK(!d16.skip && d16.stride == 1 && d16.Instances(16894) == 16894);

	// Continuation invalidates stride
	Governor merged(Options {12, 0, 4, 1, 2, false});
	for (uint64_t f = 10; f <= 11; ++f) {
		PSM_EQ(merged.Plan(f, f, 1).stride, 1u);
		merged.Complete({f, f, false, 0, 1}, 13);
	}
	PSM_EQ(merged.Plan(12, 12, 2).stride, 1u);
	PSM_EQ(merged.Plan(13, 13, 1).stride, 1u);
}

PSM_TEST(dissolve_passes_one_trigger) {
	// Cap with passes=1, ms=8
	Governor cap(Select("1", nullptr, "8", nullptr, nullptr, "1", nullptr));
	PSM_CHECK(!cap.Plan(0, 1, 1).cap);
	cap.Complete({0, 1, false, 0, 1}, 8.0); // equality does not arm
	PSM_CHECK(!cap.Plan(1, 2, 1).cap);
	cap.Complete({1, 2, false, 0, 1}, 8.5); // single pass over threshold arms
	const auto c2 = cap.Plan(2, 3, 1);
	PSM_CHECK(c2.cap && c2.engaged && c2.ms == 8.5);
	PSM_EQ(c2.Instances(Glow.instances), 8447u);
	cap.Complete({2, 3, true, 0, 1}, 3.1); // below 8 * 0.8 * 0.5 = 3.2 -> releases
	PSM_CHECK(!cap.Plan(3, 4, 1).cap);
	cap.Complete({3, 4, false, 0, 1}, 9.0); // re-arms in 1 pass
	PSM_CHECK(cap.Plan(4, 5, 1).engaged);

	// Stride=4 with passes=1, ms=8
	Governor st4(Select(nullptr, nullptr, "8", "4", nullptr, "1", nullptr));
	PSM_EQ(st4.Plan(0, 1, 1).stride, 1u);
	st4.Complete({0, 1, false, 0, 1}, 9.2);
	const auto s1 = st4.Plan(1, 2, 1);
	PSM_CHECK(s1.engaged && !s1.cap && s1.stride == 4 && s1.ms == 9.2);
	PSM_EQ(s1.Instances(16894), 4224u);
	st4.Complete({1, 2, false, 0, 4}, 1.7); // above 8 * 0.8 / 4 = 1.6 -> stays hot
	const auto s2 = st4.Plan(2, 3, 1);
	PSM_CHECK(!s2.engaged && s2.stride == 4);
	st4.Complete({2, 3, false, 0, 4}, 1.5); // below 1.6 -> releases
	PSM_EQ(st4.Plan(3, 4, 1).stride, 1u);
}

PSM_TEST(dissolve_always_mode) {
	// STRIDE=4 ALWAYS=1: applies on the very first qualifying pass regardless of GPU time
	Governor st4(Select(nullptr, nullptr, nullptr, "4", nullptr, nullptr, "1"));
	const auto a0 = st4.Plan(0, 1, 1);
	PSM_CHECK(a0.engaged && !a0.cap && a0.stride == 4 && !a0.skip);
	PSM_EQ(a0.Instances(16894), 4224u);
	// Tiny or invalid GPU times never disarm always mode
	st4.Complete({0, 1, false, 0, 4}, 0.01);
	const auto a1 = st4.Plan(1, 2, 1);
	PSM_CHECK(!a1.engaged && a1.stride == 4);
	st4.Complete({1, 2, false, 0, 4}, 0);
	st4.Complete({1, 2, false, 0, 4}, std::numeric_limits<double>::quiet_NaN());
	// No callbacks at all for >4 frames still stays active
	for (uint64_t f = 2; f <= 8; ++f) PSM_EQ(st4.Plan(f, f + 1, 1).stride, 4u);
	// Frame gap still applies immediately on the next qualifying pass
	const auto gap = st4.Plan(20, 21, 1);
	PSM_CHECK(gap.engaged && gap.stride == 4);
	// Non-single-draw pass (continuation or 0 draws) still falls back to full draw
	PSM_EQ(st4.Plan(21, 22, 2).stride, 1u);
	PSM_EQ(st4.Plan(22, 23, 0).stride, 1u);
	PSM_EQ(st4.Plan(23, 24, 1).stride, 4u);

	// Cap ALWAYS=1: halves every qualifying pass immediately
	Governor cap(Select("1", nullptr, nullptr, nullptr, nullptr, nullptr, "1"));
	const auto c0 = cap.Plan(0, 1, 1);
	PSM_CHECK(c0.cap && c0.engaged && c0.stride == 1);
	PSM_EQ(c0.Instances(Glow.instances), 8447u);
	cap.Complete({0, 1, true, 0, 1}, 0.1);
	PSM_CHECK(cap.Plan(1, 2, 1).cap);

	// ALWAYS=1 alone with no reduction word selected does nothing
	Governor none(Select(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, "1"));
	for (uint64_t f = 0; f < 5; ++f) {
		const auto d = none.Plan(f, f + 1, 1);
		PSM_CHECK(!d.cap && d.stride == 1 && !d.skip && d.divisor == 0);
	}
}

PSM_TEST(dissolve_tail_opt_in) {
	PSM_EQ(TailBudget(nullptr, "2500"), 0u);
	PSM_EQ(TailBudget("01", "2500"), 0u);
	PSM_EQ(TailBudget("1", "2500"), 2500u);
	for (auto word : {"", "-1", "0", "15", "8193", "1234x", "999999999999"})
		PSM_EQ(TailBudget("1", word), 3000u);
	PSM_EQ(Select(nullptr, "2", nullptr, "4", nullptr, nullptr, "1", "1").tail_budget, 0u);
	PSM_EQ(Select("1", nullptr, nullptr, nullptr, nullptr, nullptr, "1", "1").tail_budget, 0u);
	auto d = Glow;
	d.instances = 8191;
	PSM_CHECK(!Matches(d) && Matches(d, 3000));
	d.side_effects = true;
	PSM_CHECK(!Matches(d, 3000));
}

PSM_TEST_MAIN()
