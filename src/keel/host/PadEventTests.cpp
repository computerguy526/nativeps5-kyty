// SPDX-License-Identifier: GPL-2.0-only
// c++ -std=c++20 -I. keel/host/{PadEventTests,padrelay}.cpp -o pad-events
#include "keel/host/padrelay.h"
#include <cstdlib>

using namespace Keel::Host;

namespace {
void Check(bool ok) {
	if (!ok) std::abort();
}

struct Backend final : PadBackend {
	bool ReadState(PadSample&) override { std::abort(); } // no polling, even during recheck
	PadSensors Sensors() override { return {true}; }
	PadMotionStatus Motion() override { return {}; }
	void SetVibration(uint8_t l, uint8_t s) override { Check(l == 12 && s == 7); ++outputs; }
	void SetLightBar(uint8_t, uint8_t, uint8_t) override {}
	void ResetLightBar() override {}
	void SetTriggerEffect(const uint8_t*) override {}
	int outputs = 0;
};

struct Host {
	KytyGpuPadState state{};
	KytyGpuPadMotion motion{};
	int events = 0, motions = 0;
};
} // namespace

int main() {
	Backend pad;
	Host host;
	KytyGpuHostCallbacks cb{};
	cb.user = &host;
	cb.publish_pad_motion = [](void* ctx, int port, const KytyGpuPadMotion* m) {
		auto& h = *static_cast<Host*>(ctx);
		Check(port == 0);
		h.motion = *m;
		++h.motions;
	};
	cb.publish_pad = [](void* ctx, int port, const KytyGpuPadState* state) {
		auto& h = *static_cast<Host*>(ctx);
		Check(port == 0 && h.motions == h.events + 1);
		h.state = *state;
		++h.events;
	};
	cb.fetch_pad_output = [](void*, int, uint32_t* seen, KytyGpuPadOutput* out) {
		if (*seen) return 0;
		out->sequence = *seen = 1;
		out->vibration_large = 12;
		out->vibration_small = 7;
		return 1;
	};
	PadRelay relay(pad, cb);
	PadSample sample;
	sample.buttons = 0x4000;
	sample.sticks[2] = 9;
	sample.l2 = 23;
	sample.r2 = 78;
	sample.gyro[1] = 1.5f;
	sample.touch_num = 2;
	sample.touch[0] = {23, 33, 5};
	sample.touch[1] = {1200, 942, 7};
	relay.PublishEvent(sample, true, 100);
	Check(host.events == 1 && host.state.buttons == sample.buttons && host.state.sticks[2] == 9);
	Check(host.state.l2 == 23 && host.state.r2 == 78 && host.motion.angular_velocity[1] == 1.5f);
	Check(host.motion.acceleration[1] == Hybrid::PadMotion::kGravity);
	sample.buttons = 0;
	sample.touch_num = 1;
	sample.touch[0] = sample.touch[1];
	relay.PublishEvent(sample, true, 120);
	Check(host.events == 2 && !host.state.buttons && !host.state.touch[0].active);
	Check(host.state.touch[1].id == 7 && host.state.touch[1].y == Hybrid::PadTouch::ToHostY(942));
	Check(pad.outputs == 0);
	relay.Step(4000, true);
	relay.Step(600000, true);
	Check(host.events == 2 && host.motions == 2 && pad.outputs == 1);
	relay.PublishEvent(PadSample{}, false, 610000);
	Check(host.events == 3 && host.motion.angular_velocity[1] == 0);
}
