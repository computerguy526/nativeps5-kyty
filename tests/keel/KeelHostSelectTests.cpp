// KEEL_HOST word (src/keel/include/keel/host.h): only "1" selects Keel's shell.
#include "keel/host.h"

#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

int main() {
	int fail = 0;
	using Keel::Host::Impl;
	using Keel::Host::ParseSelected;
	if (ParseSelected(nullptr) != Impl::Kyty) fail++;
	if (ParseSelected("") != Impl::Kyty) fail++;
	if (ParseSelected("0") != Impl::Kyty) fail++;
	if (ParseSelected("1") != Impl::Keel) fail++;
	if (ParseSelected("11") != Impl::Kyty) fail++;
	if (ParseSelected("on") != Impl::Kyty) fail++;
	{
		const auto d = Keel::Host::CurrentPlan(); // default: unpaced, two drawables
		if (d.throttle_s != 0.0 || d.min_duration_s != 0.0 || d.drawables != 2) fail++;
		Keel::Host::PublishPlan({1.0 / 30.0, 0.029, 3});
		const auto p = Keel::Host::CurrentPlan();
		if (p.throttle_s != 1.0 / 30.0 || p.min_duration_s != 0.029 || p.drawables != 3) fail++;
		// a writer and readers on other threads: every read is one of the two published plans' fields
		std::atomic<bool> stop {false};
		std::atomic<int>  bad {0};
		std::vector<std::thread> rd;
		for (int i = 0; i < 3; i++) rd.emplace_back([&] { while (!stop) { const auto c = Keel::Host::CurrentPlan();
			if (!((c.drawables == 3 || c.drawables == 2) && (c.min_duration_s == 0.029 || c.min_duration_s == 0.0))) bad++; } });
		for (int i = 0; i < 20000; i++) Keel::Host::PublishPlan(i & 1 ? Keel::Host::PlanSnapshot {1.0 / 30.0, 0.029, 3} : Keel::Host::PlanSnapshot {});
		stop = true;
		for (auto& t : rd) t.join();
		if (bad != 0) fail++;
	}
	{
		// window cell and capture handler
		if (Keel::Host::CurrentWindow() != nullptr || Keel::Host::CaptureHandler() != nullptr) fail++;
		Keel::HostWindow w; w.pixel_w = 1600; w.pixel_h = 900; w.refresh_hz = 120.0; w.adaptive = true;
		Keel::Host::PublishWindow(w);
		const auto* cw = Keel::Host::CurrentWindow();
		if (cw == nullptr || cw->pixel_w != 1600 || cw->pixel_h != 900 || !cw->adaptive || cw->refresh_hz != 120.0) fail++;
		static int hits = 0;
		Keel::Host::SetCaptureHandler([] { hits++; });
		if (Keel::Host::CaptureHandler() == nullptr) fail++;
		Keel::Host::CaptureHandler()();
		if (hits != 1) fail++;
		Keel::Host::SetCaptureHandler(nullptr);
		if (Keel::Host::CaptureHandler() != nullptr) fail++;
	}
	std::printf(fail == 0 ? "KeelHostSelectTests: ok\n" : "KeelHostSelectTests: %d FAILED\n", fail);
	return fail == 0 ? 0 : 1;
}
