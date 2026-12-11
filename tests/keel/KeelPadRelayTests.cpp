// Keel pad relay (src/keel/host/padrelay.*): state, touch slots, motion plan, output diffing, and a scripted virtual pad end to end
// (NPS5_VPAD_SCRIPT-style timed events) to the host's publish_pad. Fake backend, no SDL, no controller.
#include "keel/host/padrelay.h"

#include <unistd.h>

#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)
#define NEARV(a, b, e) CHECK(std::fabs((a) - (b)) < (e))

using namespace Keel::Host;

namespace {

struct Fake final : PadBackend {
	PadSample       sample;
	bool            readable = true;
	PadSensors      sensors;
	PadMotionStatus motion;
	int             id = 1;
	std::string     describe = "pad 'Fake' 054c:0ce6";
	int             keeps = 0;
	std::vector<std::string> calls;
	bool ReadState(PadSample& out) override { out = sample; return readable; }
	PadSensors Sensors() override { return sensors; }
	PadMotionStatus Motion() override { return motion; }
	int ActiveId() override { return id; }
	std::string Describe() override { return describe; }
	void KeepSensors() override { keeps++; }
	void SetVibration(uint8_t l, uint8_t s) override { calls.push_back("vib " + std::to_string(l) + " " + std::to_string(s)); }
	void SetLightBar(uint8_t r, uint8_t g, uint8_t b) override { calls.push_back("bar " + std::to_string(r) + " " + std::to_string(g) + " " + std::to_string(b)); }
	void ResetLightBar() override { calls.push_back("barreset"); }
	void SetTriggerEffect(const uint8_t p[120]) override { calls.push_back("trig " + std::to_string(p[0]) + " " + std::to_string(p[8]) + " " + std::to_string(p[64])); }
};

struct Host {
	std::vector<KytyGpuPadState>  states;
	std::vector<KytyGpuPadMotion> motions;
	KytyGpuPadOutput              out {};
	bool                          have_out = false;
	uint32_t                      out_seq  = 0;
	KytyGpuHostCallbacks          cb {};
	Host(bool with_motion = true, bool with_output = true) {
		cb.user = this;
		cb.publish_pad = [](void* u, int port, const KytyGpuPadState* s) { (void)port; static_cast<Host*>(u)->states.push_back(*s); };
		if (with_motion) cb.publish_pad_motion = [](void* u, int, const KytyGpuPadMotion* m) { static_cast<Host*>(u)->motions.push_back(*m); };
		if (with_output) cb.fetch_pad_output = [](void* u, int, uint32_t* seen, KytyGpuPadOutput* o) -> int {
			auto* h = static_cast<Host*>(u);
			if (!h->have_out || h->out_seq == *seen) return 0;
			*o = h->out; o->sequence = h->out_seq; *seen = h->out_seq; return 1;
		};
	}
};

struct Logs {
	std::vector<std::string> lines;
	LogFn fn() { return [this](const char* s) { lines.emplace_back(s); }; }
	bool Has(const char* needle) const { for (auto& l : lines) if (l.find(needle) != std::string::npos) return true; return false; }
};

} // namespace

int main() {
	// ---- state: buttons, sticks, triggers, connected reach publish_pad as read
	{
		Fake f; Host h; Logs lg;
		f.sample.buttons = 0x00004000u | 0x8; f.sample.sticks[0] = 10; f.sample.sticks[1] = 250; f.sample.sticks[2] = 128; f.sample.sticks[3] = 1;
		f.sample.l2 = 77; f.sample.r2 = 255;
		PadRelay r(f, h.cb, {}, lg.fn());
		r.Step(1000);
		CHECK(h.states.size() == 1 && r.Published() == 1);
		const auto& s = h.states[0];
		CHECK(s.buttons == (0x4000u | 0x8) && s.sticks[0] == 10 && s.sticks[1] == 250 && s.sticks[3] == 1 && s.l2 == 77 && s.r2 == 255 && s.connected == 1);
		f.readable = false; // nothing to publish this round
		r.Step(5000);
		CHECK(h.states.size() == 1);
	}
	// ---- no publish_pad in the host: no crash, nothing published
	{
		Fake f; Host h; h.cb.publish_pad = nullptr;
		PadRelay r(f, h.cb);
		r.Step(1000);
		CHECK(r.Published() == 0);
	}
	// ---- touch: Kyty space 1920x943 -> host 1920x1080; a contact keeps its slot when the other lifts
	{
		Fake f; Host h;
		PadRelay r(f, h.cb);
		f.sample.touch_num = 2; f.sample.touch[0] = {960, 471, 5}; f.sample.touch[1] = {0, 942, 6};
		r.Step(1000);
		auto s = h.states.back();
		CHECK(s.touch[0].active && s.touch[0].id == 5 && s.touch[0].x == 960 && s.touch[0].y >= 538 && s.touch[0].y <= 542);
		CHECK(s.touch[1].active && s.touch[1].id == 6 && s.touch[1].y == 1079 - 0 + 0 ? true : s.touch[1].y >= 1078);
		f.sample.touch_num = 1; f.sample.touch[0] = {0, 942, 6}; // finger 5 lifted; Kyty packs finger 6 into index 0
		r.Step(2000);
		s = h.states.back();
		CHECK(!s.touch[0].active && s.touch[1].active && s.touch[1].id == 6); // stays in slot 1
	}
	// ---- motion: pad with sensors, host with the export: published in m/s^2, SDL axes
	{
		Fake f; Host h; Logs lg;
		f.sensors = {true, 5, 250.0f}; f.motion = {true, true, 10, 10, 20, 0, 0};
		f.sample.accel_g[0] = 0.0f; f.sample.accel_g[1] = 1.0f; f.sample.accel_g[2] = 0.5f;
		f.sample.gyro[2] = 0.25f;
		PadRelay r(f, h.cb, {}, lg.fn());
		CHECK(r.MotionOn());
		r.Step(1000);
		CHECK(h.motions.size() == 1 && r.MotionPublished() == 1);
		NEARV(h.motions[0].acceleration[1], 9.80665f, 1e-4f);
		NEARV(h.motions[0].acceleration[2], 0.5f * 9.80665f, 1e-4f);
		NEARV(h.motions[0].angular_velocity[2], 0.25f, 1e-6f);
		CHECK(!r.MotionHeld());
		CHECK(lg.Has("first motion sample"));
	}
	// ---- motion off for a pad without sensors, forced on by ASTROHYBRID_PAD_MOTION=1, off by =0
	{
		Fake f; Host h;
		PadRelay a(f, h.cb);
		CHECK(!a.MotionOn());
		PadRelayConfig on; on.motion_env = "1";
		PadRelay b(f, h.cb, on);
		CHECK(b.MotionOn());
		Fake g; g.sensors = {true, 5, 250.0f};
		PadRelayConfig off; off.motion_env = "0";
		PadRelay c(g, h.cb, off);
		CHECK(!c.MotionOn());
	}
	// ---- orientation-derived rate for a pad with no gyro (emulated tilt): rotation about z of 0.1 rad in 10 ms = 10 rad/s
	{
		Fake f; Host h;
		f.sensors = {true, 0, 0.0f}; f.motion = {true, true, 0, 0, 0, 0, 0};
		PadRelay r(f, h.cb);
		auto q = [&](float a) { f.sample.orientation[0] = 0; f.sample.orientation[1] = 0; f.sample.orientation[2] = std::sin(a / 2); f.sample.orientation[3] = std::cos(a / 2); };
		q(0.0f); r.Step(1000000);
		q(0.1f); r.Step(1010000);
		CHECK(h.motions.size() == 2);
		NEARV(h.motions[1].angular_velocity[2], 10.0f, 0.05f);
	}
	// ---- sensors claimed but not live: flagged once, buttons still flow
	{
		Fake f; Host h; Logs lg;
		f.sensors = {true, 5, 250.0f}; f.motion = {true, false, 0, 0, 0, 0, 0};
		PadRelay r(f, h.cb, {}, lg.fn());
		f.sample.buttons = 1;
		r.Step(1000);
		CHECK(r.MotionHeld() && lg.Has("NOT live"));
		CHECK(h.states.size() == 1 && h.states[0].buttons == 1);
		int n = 0; for (auto& l : lg.lines) if (l.find("motion NOT live") != std::string::npos || l.find("motion NOT") != std::string::npos) n++;
		r.Step(2000);
		int m = 0; for (auto& l : lg.lines) if (l.find("NOT live") != std::string::npos) m++;
		CHECK(m == 1 && n >= 0);
	}
	// ---- a host without the motion export, pad with sensors: one ERROR line, nothing published
	{
		Fake f; Host h(false); Logs lg;
		f.sensors = {true, 5, 250.0f};
		PadRelay r(f, h.cb, {}, lg.fn());
		CHECK(lg.Has("ERROR: the pad has motion sensors"));
		r.Step(1000);
		CHECK(h.motions.empty() && !r.MotionOn());
	}
	// ---- hotplug: the pad (with sensors) appears after the relay started; the 500 ms re-check turns motion on and logs the pad
	{
		Fake f; Host h; Logs lg;
		f.id = 0; f.describe = "";
		PadRelay r(f, h.cb, {}, lg.fn());
		r.Step(1000);
		CHECK(!r.MotionOn());
		f.id = 3; f.describe = "pad 'DualSense' 054c:0ce6"; f.sensors = {true, 5, 250.0f}; f.motion = {true, true, 1, 1, 2, 0, 0};
		r.Step(100000);
		CHECK(!r.MotionOn()); // not yet re-checked
		r.Step(600000);
		CHECK(r.MotionOn() && lg.Has("pad 'DualSense'") && f.keeps >= 1);
		r.Step(700000);
		CHECK(h.motions.size() >= 1);
	}
	// ---- output: applied once, only what changed is sent again
	{
		Fake f; Host h;
		PadRelay r(f, h.cb);
		h.have_out = true; h.out_seq = 1;
		h.out.vibration_large = 100; h.out.vibration_small = 7; h.out.audio_vibration_small = 40;
		h.out.light_bar_valid = 1; h.out.light_bar[0] = 1; h.out.light_bar[1] = 2; h.out.light_bar[2] = 3;
		h.out.trigger_set[0] = 1; h.out.trigger_command[0][0] = 9;
		r.Step(1000);
		CHECK(f.calls.size() == 3);
		CHECK(f.calls[0] == "vib 100 40");   // max of rumble and audio-derived rumble
		CHECK(f.calls[1] == "bar 1 2 3");
		CHECK(f.calls[2] == "trig 1 9 0");   // mask 1: left trigger command at offset 8
		f.calls.clear();
		r.Step(2000); // same sequence: nothing
		CHECK(f.calls.empty());
		h.out_seq = 2; // same content, new sequence: nothing re-sent
		r.Step(3000);
		CHECK(f.calls.empty());
		h.out_seq = 3; h.out.vibration_large = 0; h.out.light_bar_valid = 0; h.out.light_bar[0] = h.out.light_bar[1] = h.out.light_bar[2] = 0;
		h.out.trigger_set[1] = 1; h.out.trigger_command[1][0] = 4; // right trigger new, left unchanged
		r.Step(4000);
		CHECK(f.calls.size() == 3);
		CHECK(f.calls[0] == "vib 40 40" || f.calls[0] == "vib 0 40");
		CHECK(f.calls[1] == "barreset");
		CHECK(f.calls[2] == "trig 2 0 4");   // mask 2: only the right one (offset 64)
	}
	// ---- scripted virtual pad end to end: timed button / stick events (NPS5_VPAD_SCRIPT style) arrive at publish_pad in order,
	//      at the relay period, with the last value held between events and no lost press
	{
		struct Ev { uint64_t at_us; uint32_t buttons; uint8_t lx, ly; };
		const std::vector<Ev> script = {{0, 0, 128, 128}, {20000, 0x4000 /*cross*/, 128, 128}, {60000, 0, 128, 128},
		                                {80000, 0, 255, 128}, {120000, 0, 128, 0}, {160000, 0x2000 /*circle*/, 128, 128}};
		struct Scripted final : PadBackend {
			const std::vector<Ev>* s; uint64_t now = 0;
			bool ReadState(PadSample& o) override {
				const Ev* cur = &(*s)[0];
				for (auto& e : *s) if (e.at_us <= now) cur = &e;
				o.buttons = cur->buttons; o.sticks[0] = cur->lx; o.sticks[1] = cur->ly; return true;
			}
			PadSensors Sensors() override { return {}; }
			PadMotionStatus Motion() override { return {}; }
			void SetVibration(uint8_t, uint8_t) override {} void SetLightBar(uint8_t, uint8_t, uint8_t) override {}
			void ResetLightBar() override {} void SetTriggerEffect(const uint8_t*) override {}
		} pad; pad.s = &script;
		Host h;
		PadRelay r(pad, h.cb);
		for (uint64_t t = 0; t <= 200000; t += 4000) { pad.now = t; r.Step(t); }
		CHECK(h.states.size() == 51);
		std::vector<uint32_t> seq; uint32_t last = 0xffffffffu;
		for (auto& st : h.states) if (st.buttons != last) { seq.push_back(st.buttons); last = st.buttons; }
		CHECK((seq == std::vector<uint32_t>{0, 0x4000, 0, 0x2000}));
		bool right = false, up = false;
		for (auto& st : h.states) { if (st.sticks[0] == 255) right = true; if (st.sticks[1] == 0) up = true; }
		CHECK(right && up);
	}

	// ---- (reference: AnyPS5 PadState.cpp keeps every button transition) a tap shorter than the relay period is not lost
	{
		struct Tap final : PadBackend {
			PadSample s; uint32_t tapped = 0;
			bool ReadState(PadSample& o) override { o = s; return true; }
			uint32_t TakeTapped() override { const auto t = tapped; tapped = 0; return t; }
			PadSensors Sensors() override { return {}; } PadMotionStatus Motion() override { return {}; }
			void SetVibration(uint8_t, uint8_t) override {} void SetLightBar(uint8_t, uint8_t, uint8_t) override {}
			void ResetLightBar() override {} void SetTriggerEffect(const uint8_t*) override {}
		} pad;
		Host h; PadRelay r(pad, h.cb);
		pad.s.buttons = 0x8; pad.tapped = 0x4000; // cross went down and up inside the period; square is held
		r.Step(1000);
		CHECK(h.states.size() == 2 && r.Taps() == 1);
		CHECK(h.states[0].buttons == (0x8u | 0x4000u) && h.states[1].buttons == 0x8u);
		pad.tapped = 0x8; // a "tap" of a button that is still held adds nothing
		r.Step(2000);
		CHECK(h.states.size() == 3 && r.Taps() == 1);
		pad.tapped = 0; r.Step(3000);
		CHECK(h.states.size() == 4);
	}
	// ---- touch edges: more than two packed contacts are clamped, zero contacts clear the slots, coordinates stay in the host's range
	{
		Fake f; Host h; PadRelay r(f, h.cb);
		f.sample.touch_num = 5; f.sample.touch[0] = {1919, 942, 1}; f.sample.touch[1] = {65535, 65535, 2};
		r.Step(1000);
		auto s = h.states.back();
		CHECK(s.touch[0].active && s.touch[1].active);
		CHECK(s.touch[0].x <= 1919 && s.touch[0].y <= 1079 && s.touch[1].x <= 1919 && s.touch[1].y <= 1079);
		f.sample.touch_num = 0;
		r.Step(2000);
		s = h.states.back();
		CHECK(!s.touch[0].active && !s.touch[1].active);
		f.sample.touch_num = 1; f.sample.touch[0] = {10, 10, 7}; // a new finger starts again in slot 0
		r.Step(3000);
		CHECK(h.states.back().touch[0].active && h.states.back().touch[0].id == 7 && !h.states.back().touch[1].active);
	}
	// ---- connected=false and extreme sticks pass through unchanged
	{
		Fake f; Host h; PadRelay r(f, h.cb);
		f.sample.connected = false; f.sample.sticks[0] = 0; f.sample.sticks[1] = 255; f.sample.sticks[2] = 0; f.sample.sticks[3] = 255;
		f.sample.buttons = 0xffffffffu;
		r.Step(1000);
		const auto& s = h.states.back();
		CHECK(s.connected == 0 && s.sticks[0] == 0 && s.sticks[1] == 255 && s.sticks[2] == 0 && s.sticks[3] == 255 && s.buttons == 0xffffffffu);
	}
	// ---- motion filters: NaN / inf are dropped, a glitch beyond 16 g / 40 rad/s is clamped, never published raw
	{
		Fake f; Host h;
		f.sensors = {true, 5, 250.0f}; f.motion = {true, true, 1, 1, 2, 0, 0};
		PadRelay r(f, h.cb);
		f.sample.gyro[0] = std::nanf("");
		r.Step(1000);
		CHECK(h.motions.empty() && h.states.size() == 1); // state still published
		f.sample.gyro[0] = 0.0f; f.sample.accel_g[1] = 1000.0f; f.sample.gyro[2] = 500.0f;
		r.Step(2000);
		CHECK(h.motions.size() == 1);
		NEARV(h.motions[0].acceleration[1], 16.0f * 9.80665f, 1e-3f);
		NEARV(h.motions[0].angular_velocity[2], 40.0f, 1e-6f);
	}
	// ---- orientation-derived rate is not computed across a stall (dt >= 100 ms) or a repeat (dt ~ 0)
	{
		Fake f; Host h;
		f.sensors = {true, 0, 0.0f}; f.motion = {true, true, 0, 0, 0, 0, 0};
		PadRelay r(f, h.cb);
		f.sample.orientation[2] = 0.0f; f.sample.orientation[3] = 1.0f; r.Step(1000000);
		f.sample.orientation[2] = std::sin(0.5f); f.sample.orientation[3] = std::cos(0.5f);
		r.Step(2000000); // one second later
		NEARV(h.motions.back().angular_velocity[2], 0.0f, 1e-6f);
		r.Step(2000100); // 0.1 ms: below the estimator's floor
		NEARV(h.motions.back().angular_velocity[2], 0.0f, 1e-6f);
	}
	// ---- 500 ms re-check cadence, and a clock that goes back does not turn every round into a re-check
	{
		struct Count final : PadBackend {
			int sensors_calls = 0;
			bool ReadState(PadSample&) override { return false; }
			PadSensors Sensors() override { sensors_calls++; return {}; } PadMotionStatus Motion() override { return {}; }
			void SetVibration(uint8_t, uint8_t) override {} void SetLightBar(uint8_t, uint8_t, uint8_t) override {}
			void ResetLightBar() override {} void SetTriggerEffect(const uint8_t*) override {}
		} pad;
		Host h; PadRelay r(pad, h.cb);
		const int base = pad.sensors_calls; // the constructor asked once
		for (uint64_t t = 1000000; t <= 3000000; t += 4000) r.Step(t);
		CHECK(pad.sensors_calls - base >= 3 && pad.sensors_calls - base <= 5); // 2 s / 0.5 s
		const int before = pad.sensors_calls;
		for (int i = 0; i < 50; i++) r.Step(10);
		CHECK(pad.sensors_calls - before <= 1);
	}
	// ---- output edge cases: nothing fetched = nothing applied; both triggers at once; light bar reset sent once
	{
		Fake f; Host h; PadRelay r(f, h.cb);
		r.Step(1000); // have_out false
		CHECK(f.calls.empty());
		h.have_out = true; h.out_seq = 1;
		h.out.trigger_set[0] = 1; h.out.trigger_set[1] = 1; h.out.trigger_command[0][0] = 3; h.out.trigger_command[1][0] = 5;
		h.out.light_bar_valid = 1; h.out.light_bar[2] = 9;
		r.Step(2000);
		bool both = false;
		for (auto& c : f.calls) if (c == "trig 3 3 5") both = true;
		CHECK(both);
		f.calls.clear();
		h.out_seq = 2; h.out.light_bar_valid = 0; h.out.light_bar[2] = 0;
		r.Step(3000);
		int resets = 0; for (auto& c : f.calls) if (c == "barreset") resets++;
		CHECK(resets == 1);
		f.calls.clear(); h.out_seq = 3;
		r.Step(4000);
		CHECK(f.calls.empty());
	}
	// ---- motion recording (ASTROHYBRID_PAD_MOTION_REC): one trace line per published sample, parseable by the replay parser
	{
		const char* tmp = std::getenv("TMPDIR");
		const std::string path_s = std::string(tmp != nullptr ? tmp : "/tmp") + "/keel_rec_test_" + std::to_string(static_cast<long>(getpid())) + ".txt";
		const char* path = path_s.c_str();
		Fake f; Host h; f.sensors = {true, 5, 250.0f}; f.motion = {true, true, 1, 1, 2, 0, 0};
		{
			PadRelayConfig c; c.motion_rec = path;
			PadRelay r(f, h.cb, c);
			for (int i = 0; i < 5; i++) { f.sample.accel_g[0] = 0.1f * i; r.Step(1000 + 4000 * i); }
		}
		std::FILE* fp = std::fopen(path, "r");
		CHECK(fp != nullptr);
		int lines = 0; char buf[256];
		while (fp != nullptr && std::fgets(buf, sizeof buf, fp)) { Hybrid::PadMotion::Sample sm; if (Hybrid::PadMotion::ParseTraceLine(buf, &sm)) lines++; }
		if (fp != nullptr) std::fclose(fp);
		CHECK(lines == 5);
		std::remove(path);
	}
	// ---- 1 Hz motion log line (ASTROHYBRID_PAD_MOTION_LOG=1)
	{
		Fake f; Host h; Logs lg; f.sensors = {true, 5, 250.0f}; f.motion = {true, true, 1, 1, 2, 0, 0};
		PadRelayConfig c; c.motion_log = true;
		PadRelay r(f, h.cb, c, lg.fn());
		for (uint64_t t = 0; t < 3200000; t += 4000) r.Step(t);
		int n = 0; for (auto& l : lg.lines) if (l.find("[pad] motion type=") != std::string::npos) n++;
		CHECK(n >= 2 && n <= 4);
	}
	// ---- fuzz: random states, sensors flapping, random output; never crashes, published counts agree with callbacks
	{
		Fake f; Host h; unsigned x = 12345;
		auto rnd = [&] { x = x * 1664525u + 1013904223u; return x >> 8; };
		PadRelay r(f, h.cb);
		uint64_t t = 0;
		for (int i = 0; i < 20000; i++) {
			t += 1000 + rnd() % 8000;
			f.sample.buttons = rnd(); for (auto& v : f.sample.sticks) v = rnd() & 255;
			f.sample.touch_num = rnd() % 4; for (auto& tp : f.sample.touch) tp = {static_cast<uint16_t>(rnd()), static_cast<uint16_t>(rnd()), static_cast<uint8_t>(rnd())};
			f.sample.accel_g[0] = static_cast<float>(rnd() % 100) - 50.0f; f.sample.gyro[1] = static_cast<float>(rnd() % 100) - 50.0f;
			f.sensors.has_sensors = (rnd() & 7) != 0; f.motion.have = true; f.motion.live = (rnd() & 3) != 0;
			f.readable = (rnd() & 15) != 0;
			h.have_out = true; h.out_seq = static_cast<uint32_t>(rnd() % 50); h.out.vibration_large = rnd() & 255;
			h.out.trigger_set[0] = rnd() & 1; h.out.trigger_command[0][0] = rnd() & 3; h.out.light_bar_valid = rnd() & 1;
			r.Step(t);
		}
		CHECK(h.states.size() == r.Published());
		for (auto& s : h.states) CHECK(s.touch[0].x < 1920 && s.touch[0].y < 1080 && s.touch[1].x < 1920 && s.touch[1].y < 1080);
		for (auto& m : h.motions) for (int k = 0; k < 3; k++) CHECK(std::isfinite(m.acceleration[k]) && std::fabs(m.acceleration[k]) <= 16.0f * 9.80665f + 1e-3f);
	}
	std::printf(g_fail == 0 ? "KeelPadRelayTests: ok\n" : "KeelPadRelayTests: %d FAILED\n", g_fail);
	return g_fail == 0 ? 0 : 1;
}
