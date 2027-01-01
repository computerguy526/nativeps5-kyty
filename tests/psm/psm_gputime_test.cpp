// psm_gputime.h: the GPU-time capture's limits (USER 12-13: 1 capture / 4 s, at most 40, small pool) and attribution.
#include "graphics/psm/psm_gputime.h"
#include "psm_test.h"

#include <algorithm>
#include <vector>

using namespace Libs::Graphics::Psm::GpuTime;

PSM_TEST(clamp_enforces_the_user_limits_whatever_the_words_ask) {
	const auto l = Clamp(1, 1000, 1'000'000, 0); // every 1 ms, 1000 captures, a huge pool
	PSM_CHECK(l.interval_ns == MinIntervalNs);
	PSM_CHECK(l.captures == MaxCaptures);
	PSM_CHECK(l.samples == MaxSamples);
	const auto m = Clamp(10'000, 5, 63, 3); // stricter than the limits: kept, odd pool made even
	PSM_CHECK(m.interval_ns == 10'000'000'000ull && m.captures == 5 && m.samples == 62 && m.from_ns == 3'000'000'000ull);
	const auto n = Clamp(-5, -1, -1, -1);
	PSM_CHECK(n.interval_ns == MinIntervalNs && n.captures == 0 && n.samples == 2 && n.from_ns == 0);
}

PSM_TEST(schedule_one_capture_every_4_s_at_most_40) {
	Schedule s(Clamp(0, 1000, 2048, 0));
	uint64_t taken = 0;
	// 600 s of frames at 60 fps
	for (uint64_t f = 0; f < 36000; f++) {
		taken += s.Begin(1'000'000'000ull + f * 16'666'667ull, true) ? 1 : 0;
	}
	PSM_CHECK(taken == 40 && s.Taken() == 40);
	// never two within 4 s
	Schedule t(Clamp(0, 40, 2048, 0));
	uint64_t last = 0;
	bool     close = false;
	for (uint64_t f = 0; f < 3000; f++) {
		const uint64_t now = 1 + f * 16'666'667ull;
		if (t.Begin(now, true)) {
			close = close || (last != 0 && now - last < MinIntervalNs);
			last  = now;
		}
	}
	PSM_CHECK(!close);
	// negative control: a schedule built without Clamp from a too-short interval would capture far more often
	Limits raw;
	raw.interval_ns = 1'000'000; // what NPS5_PSM_GPU_TS_EVERY_MS=1 would mean unclamped
	raw.from_ns     = 0;
	Schedule u(raw);
	uint64_t many = 0;
	for (uint64_t f = 0; f < 600; f++) {
		many += u.Begin(1 + f * 16'666'667ull, true) ? 1 : 0;
	}
	PSM_CHECK(many > 30); // ...which is why every capture path goes through Clamp
}

PSM_TEST(schedule_waits_for_the_start_delay_and_a_free_buffer) {
	Schedule s(Clamp(4000, 40, 2048, 20));
	PSM_CHECK(!s.Begin(1'000'000'000ull, true));           // first frame
	PSM_CHECK(!s.Begin(15'000'000'000ull, true));          // before 20 s
	PSM_CHECK(!s.Begin(22'000'000'000ull, false));         // buffer still busy
	PSM_CHECK(s.Begin(22'000'000'001ull, true));
	PSM_CHECK(!s.Begin(25'000'000'000ull, true));          // inside 4 s
	PSM_CHECK(s.Begin(26'000'000'001ull, true));
}

PSM_TEST(frame_hands_out_pairs_until_full) {
	Frame f(6);
	PSM_CHECK(f.Add(Kind::Render, "render 1 p1 320x180 c0fmt 115 z 0") == 0);
	f.Note("metalfx");
	PSM_CHECK(f.Add(Kind::Compute, "compute 1 p1") == 2);
	PSM_CHECK(f.Add(Kind::Blit, "blit") == 4);
	PSM_CHECK(f.Add(Kind::Blit, "blit") == NoSample);
	PSM_CHECK(f.Used() == 6 && f.Unsampled() == 1);
	PSM_CHECK(f.Encoders()[1].note == "metalfx" && f.Encoders()[2].note.empty());
}

PSM_TEST(skip_samples_the_middle_of_a_long_frame) {
	// Wolverine prologue: ~3,000 encoders a frame, 2,048 samples = 1,024 pairs. SKIP=1024 must sample 1024..2047.
	const auto l = Clamp(4000, 40, 2048, 70, 1024);
	PSM_CHECK(l.skip == 1024 && l.samples == 2048);
	Frame f(l.samples, l.skip);
	for (uint32_t i = 0; i < 3000; i++) {
		f.Add(i % 2 == 0 ? Kind::Compute : Kind::Render, "compute");
	}
	const auto& e = f.Encoders();
	uint32_t first_sampled = NoSample, last_sampled = 0, sampled = 0;
	for (uint32_t i = 0; i < e.size(); i++) {
		if (e[i].first != NoSample) {
			first_sampled = std::min(first_sampled, i);
			last_sampled  = i;
			sampled++;
		}
	}
	PSM_CHECK(e.size() == 3000); // the index stays absolute: every encoder is listed
	PSM_CHECK(first_sampled == 1024 && last_sampled == 2047 && sampled == 1024);
	PSM_CHECK(e[1024].first == 0 && e[1025].first == 2 && e[2047].first == 2046); // slots from 0, in order
	PSM_CHECK(f.Used() == 2048 && f.Skipped() == 1024 && f.Unsampled() == 3000 - 1024);
	// SKIP=2048: 2048..2999 sampled (the tail is shorter than the pool)
	Frame g(2048, 2048);
	for (uint32_t i = 0; i < 3000; i++) {
		g.Add(Kind::Compute, "compute");
	}
	PSM_CHECK(g.Encoders()[2047].first == NoSample && g.Encoders()[2048].first == 0 && g.Encoders()[2999].first == 1902);
	PSM_CHECK(g.Used() == 952 * 2 && g.Skipped() == 2048 && g.Unsampled() == 2048);
	// negative control: no skip = the old behaviour, encoders 0..1023
	Frame h(2048);
	for (uint32_t i = 0; i < 3000; i++) {
		h.Add(Kind::Compute, "compute");
	}
	PSM_CHECK(h.Encoders()[0].first == 0 && h.Encoders()[1023].first == 2046 && h.Encoders()[1024].first == NoSample);
	PSM_CHECK(h.Skipped() == 0 && h.Unsampled() == 3000 - 1024);
	// a skip past the frame end samples nothing; negative words mean 0
	Frame k(2048, 5000);
	for (uint32_t i = 0; i < 3000; i++) {
		k.Add(Kind::Compute, "compute");
	}
	PSM_CHECK(k.Used() == 0 && k.Skipped() == 3000);
	PSM_CHECK(Clamp(4000, 40, 2048, 0, -7).skip == 0 && Clamp(4000, 40, 2048, 0).skip == 0);
}

PSM_TEST(skip_list_is_used_in_turn_one_entry_a_capture) {
	Limits l = Clamp(4000, 40, 4096, 70);
	SetSkips(l, "0,2048");
	PSM_CHECK(l.skip_count == 2 && l.skip == 0);
	PSM_CHECK(l.SkipFor(1) == 0 && l.SkipFor(2) == 2048 && l.SkipFor(3) == 0 && l.SkipFor(40) == 2048);
	// one capture pair covers a 3,377-encoder frame (Wolverine prologue, 4096 samples = 2048 pairs)
	std::vector<bool> seen(3377, false);
	for (uint32_t n = 1; n <= 2; n++) {
		Frame f(l.samples, l.SkipFor(n));
		for (uint32_t i = 0; i < 3377; i++) {
			f.Add(Kind::Compute, "compute");
		}
		for (uint32_t i = 0; i < 3377; i++) {
			seen[i] = seen[i] || f.Encoders()[i].first != NoSample;
		}
	}
	PSM_CHECK(std::count(seen.begin(), seen.end(), true) == 3377);
	SetSkips(l, "1024");
	PSM_CHECK(l.skip_count == 1 && l.SkipFor(1) == 1024 && l.SkipFor(7) == 1024);
	SetSkips(l, "1,2,3,4,5");
	PSM_CHECK(l.skip_count == 4 && l.SkipFor(5) == 1);
	SetSkips(l, "-5,x,7");
	PSM_CHECK(l.skip_count == 3 && l.SkipFor(1) == 0 && l.SkipFor(2) == 0 && l.SkipFor(3) == 7);
	SetSkips(l, nullptr);
	PSM_CHECK(l.skip_count == 1 && l.SkipFor(9) == 0);
	SetSkips(l, "");
	PSM_CHECK(l.skip == 0 && l.SkipFor(1) == 0);
}

PSM_TEST(attribute_starts_at_the_first_sampled_encoder_after_a_skip) {
	Frame f(4, 2);
	f.Add(Kind::Compute, "compute 1"); // skipped
	f.Add(Kind::Compute, "compute 2"); // skipped
	f.Add(Kind::Compute, "compute 3"); // 0..1
	f.Add(Kind::Compute, "compute 4"); // 2..3
	std::vector<uint64_t> t = {5000, 6000, 6500, 7000};
	const auto r = Attribute(f, t, 1000.0);
	PSM_CHECK(r.lines.size() == 4 && !r.lines[0].sampled && !r.lines[1].sampled && r.lines[2].sampled && r.lines[3].sampled);
	PSM_NEAR(r.lines[2].start_ms, 0.0, 1e-9);
	PSM_NEAR(r.lines[2].gap_ms, 0.0, 1e-9);
	PSM_NEAR(r.lines[3].gap_ms, 0.5, 1e-9);
	PSM_NEAR(r.span_ms, 2.0, 1e-9);
	PSM_NEAR(r.busy_ms, 1.5, 1e-9);
}

PSM_TEST(family_groups_passes_by_size_and_attachments) {
	PSM_CHECK(Family("render 812 p3002 320x180 c0fmt 115 z 0") == "render 320x180 c");
	PSM_CHECK(Family("render 9 p3002 2048x2048 c0fmt 0 z 1") == "render 2048x2048 z");
	PSM_CHECK(Family("render 9 p3002 1280x720 c0fmt 71 z 1") == "render 1280x720 c z");
	PSM_CHECK(Family("compute 77 p3") == "compute");
	PSM_CHECK(Family("present 3840x2160") == "present");
}

PSM_TEST(attribute_takes_overlap_once_and_counts_gaps) {
	Frame f(16);
	f.Add(Kind::Render, "render 1 p1 320x180 c0fmt 115 z 0");  // 0..1000
	f.Add(Kind::Render, "render 2 p1 320x180 c0fmt 115 z 0");  // 800..1500 (overlaps 200)
	f.Note("metalfx");
	f.Add(Kind::Compute, "compute 3 p1");                       // 2500..3000 (gap 1000: MetalFX)
	f.Add(Kind::Blit, "blit");                                  // error value
	std::vector<uint64_t> t = {100000, 101000, 100800, 101500, 102500, 103000, BadValue, 5};
	const auto r = Attribute(f, t, 1000.0); // 1 tick = 1 us: 1000 ticks = 1 ms
	PSM_CHECK(r.lines.size() == 4 && r.bad == 1);
	PSM_NEAR(r.lines[0].alone_ms, 1.0, 1e-9);
	PSM_NEAR(r.lines[1].took_ms, 0.7, 1e-9);
	PSM_NEAR(r.lines[1].alone_ms, 0.5, 1e-9);
	PSM_NEAR(r.lines[2].gap_ms, 1.0, 1e-9);
	PSM_NEAR(r.span_ms, 3.0, 1e-9);
	PSM_NEAR(r.busy_ms, 2.0, 1e-9);
	PSM_NEAR(r.gaps_ms, 1.0, 1e-9);
	PSM_CHECK(r.families.at("render 320x180 c").second == 2);
	PSM_NEAR(r.families.at("render 320x180 c").first, 1.5, 1e-9);
	PSM_CHECK(!r.lines[3].sampled);
}

PSM_TEST(dispatches_join_the_newest_compute_encoder) {
	Frame f(16);
	f.Dispatch(7, 5); // no encoder yet: ignored
	f.Add(Kind::Render, "render 1");
	f.Dispatch(7, 5); // newest is a render pass: ignored
	f.Add(Kind::Compute, "compute 2");
	f.Dispatch(0xa1, 10);
	f.Dispatch(0xb2, 0);
	f.Dispatch(0xa1, 6);
	const auto& e = f.Encoders();
	PSM_CHECK(e[0].progs.empty());
	PSM_CHECK(e[1].progs.size() == 2);
	PSM_CHECK(e[1].progs[0][0] == 0xa1 && e[1].progs[0][1] == 2 && e[1].progs[0][2] == 16);
	PSM_CHECK(e[1].progs[1][0] == 0xb2 && e[1].progs[1][1] == 1);
}

PSM_TEST(ns_per_tick_from_two_clock_pairs) {
	PSM_NEAR(NsPerTick(1'000, 10, 2'001'000, 1'000'010), 2.0, 1e-9);
	PSM_CHECK(NsPerTick(5, 10, 5, 20) == 0 && NsPerTick(5, 10, 6, 10) == 0);
}

PSM_TEST(vertex_fragment_split_takes_four_samples_a_render_pass) {
	Frame f(10, 0, true); // NPS5_PSM_GPU_TS_VF: render passes 4 samples, the others 2
	PSM_CHECK(f.Add(Kind::Render, "render 1 p1 1280x720 c0fmt 55 z 1") == 0);
	PSM_CHECK(f.Add(Kind::Compute, "compute 2") == 4);
	PSM_CHECK(f.Add(Kind::Render, "render 3 p1 1280x720 c0fmt 55 z 1") == 6);
	PSM_CHECK(f.Add(Kind::Render, "render 4 p1 1280x720 c0fmt 55 z 1") == NoSample); // 10 - 10 = none left
	PSM_CHECK(f.Used() == 10 && f.Unsampled() == 1);
	// one tick = 1 us. enc 0: vertex 100..110 (10 us), fragment starts 104 (overlaps 6 us), ends 140; compute 150..160
	// enc 2: vertex 200..220, fragment 220..260 (no overlap)
	std::vector<uint64_t> t = {100, 140, 110, 104, 150, 160, 200, 260, 220, 220};
	const auto r = Attribute(f, t, 1000.0);
	PSM_CHECK(r.lines.size() == 4 && r.lines[0].vf && !r.lines[1].vf && r.lines[2].vf && !r.lines[3].sampled);
	PSM_NEAR(r.lines[0].vert_ms, 0.010, 1e-9);
	PSM_NEAR(r.lines[0].frag_ms, 0.036, 1e-9);
	PSM_NEAR(r.lines[0].overlap_ms, 0.006, 1e-9);
	PSM_NEAR(r.lines[2].vert_ms, 0.020, 1e-9);
	PSM_NEAR(r.lines[2].frag_ms, 0.040, 1e-9);
	PSM_NEAR(r.lines[2].overlap_ms, 0.0, 1e-9);
	const auto& v = r.vf_families.at("render 1280x720 c z");
	PSM_CHECK(v.n == 2);
	PSM_NEAR(v.vert_ms, 0.030, 1e-9);
	PSM_NEAR(v.frag_ms, 0.076, 1e-9);
	// a broken order (end of vertex after the end of the pass) is not split; the pass itself still counts
	std::vector<uint64_t> bad = {100, 140, 900, 104, 150, 160, 200, 260, 220, 220};
	const auto rb = Attribute(f, bad, 1000.0);
	PSM_CHECK(rb.lines[0].sampled && !rb.lines[0].vf && rb.lines[2].vf);
	// without the word the layout is unchanged: two samples a pass
	Frame g(8);
	PSM_CHECK(g.Add(Kind::Render, "render 1") == 0 && g.Add(Kind::Render, "render 2") == 2 && g.Used() == 4);
	PSM_CHECK(!g.Encoders()[0].vf);
}

PSM_TEST(relabel_renames_the_newest_encoder_and_keeps_the_family) {
	Frame f(16);
	f.Relabel("none"); // no encoder: ignored
	f.Add(Kind::Render, "render 1 p5 1280x720 c0fmt 55 z 1");
	f.Add(Kind::Render, "render 2 p5 1280x720 c0fmt 55 z 1");
	f.Relabel("render 2 p5 1280x720 c0fmt 55 z 1 | vs 1 ps 2 k0 n 6 x 1 ib 0 args 0 ec=eligible");
	PSM_CHECK(f.Encoders()[0].label.find("ec=") == std::string::npos);
	PSM_CHECK(f.Encoders()[1].label.find(" ec=eligible") != std::string::npos);
	PSM_CHECK(Family(f.Encoders()[1].label) == Family(f.Encoders()[0].label));
	PSM_CHECK(Family(f.Encoders()[1].label) == "render 1280x720 c z");
}

PSM_TEST_MAIN()
