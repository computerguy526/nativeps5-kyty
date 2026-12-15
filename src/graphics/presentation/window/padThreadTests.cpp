// From src: clang++ -std=c++20 -O2 -I. -DKEEL_PAD_THREAD_TEST graphics/presentation/window/padThreadTests.cpp $(pkg-config --cflags --libs sdl3) -o pad_tests
#ifdef KEEL_PAD_THREAD_TEST
#include "padThread.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>

using namespace std::chrono_literals;
using Libs::Graphics::PadThread;
using Keel::Host::ApplyFrameQos;
using Keel::Host::FrameThread;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s (%s)\n", __LINE__, #expr, SDL_GetError()); std::abort(); } } while (false)

namespace {
constexpr int Count = 10000;
constexpr Uint32 Base = 1000000;
std::array<Uint64, Count> latency;
std::atomic<int> received;
bool threaded;

void Push(int index) {
	SDL_Event e {};
	e.type = PadThread::First + index % (PadThread::Last - PadThread::First + 1);
	// The gamepad event structs all start with the common header and joystick ID.
	e.gdevice.which = Base + index;
	e.common.timestamp = SDL_GetTicksNS();
	CHECK(SDL_PushEvent(&e));
}

void Receive(SDL_Event& e) {
	const auto now = SDL_GetTicksNS();
	if (e.gdevice.which < Base) return;
	CHECK(SDL_IsMainThread() != threaded);
#if defined(__APPLE__)
	if (threaded && !received) CHECK(qos_class_self() == QOS_CLASS_USER_INTERACTIVE);
#endif
	const int i = received.load();
	CHECK(i < Count && e.gdevice.which == Base + i);
	CHECK(e.type == PadThread::First + i % (PadThread::Last - PadThread::First + 1));
	latency[i] = now - e.common.timestamp;
	received.store(i + 1);
}

void Stall(bool enable) {
	if (enable) setenv("KEEL_PAD_THREAD", "1", 1);
	else unsetenv("KEEL_PAD_THREAD");
	threaded = enable;
	received = 0;
	PadThread pad;
	pad.Start(Receive, [] {});
	CHECK(pad.Running() == enable);
	std::thread sender([] {
		std::this_thread::sleep_for(5ms);
		Push(0);
	});
	std::this_thread::sleep_for(50ms);
	CHECK(received == (enable ? 1 : 0));
	sender.join();
	if (!enable) {
		SDL_Event e;
		while (!received) {
			CHECK(pad.WaitEvent(&e, 100));
			if (e.type >= PadThread::First && e.type <= PadThread::Last) Receive(e);
		}
	}
	pad.Stop();
	CHECK(!pad.Running());
	std::printf("50 ms stall, worker %s: %.3f ms\n", enable ? "on" : "off", latency[0] / 1e6);
	CHECK(enable ? latency[0] < 2000000 : latency[0] >= 40000000);
}

void Ordering() {
	threaded = true;
	received = 0;
	setenv("KEEL_PAD_THREAD", "1", 1);
	PadThread pad;
	Push(0); // present before installation
	pad.Start(Receive, [] {});
	std::thread sender([] {
		for (int i = 1; i < Count; ++i) {
			Push(i);
			if (i % 10 == 0) {
				SDL_Event e {};
				// Interleave types below and above the pad range.
				e.type = i % 20 ? SDL_EVENT_USER : SDL_EVENT_KEY_DOWN;
				if (e.type == SDL_EVENT_USER) e.user.code = i;
				else e.key.key = i;
				CHECK(SDL_PushEvent(&e));
				std::this_thread::sleep_for(500us);
			}
		}
	});
	int next = 10;
	const auto deadline = SDL_GetTicks() + 5000;
	// Exercise both a busy main thread and an active competing window pump.
	std::this_thread::sleep_for(50ms);
	while (received < Count || next < Count) {
		CHECK(SDL_GetTicks() < deadline);
		SDL_Event e;
		if (!pad.WaitEvent(&e, next % 20 ? 5 : 0)) continue;
		CHECK(e.type < PadThread::First || e.type > PadThread::Last);
		if (e.type == SDL_EVENT_USER || e.type == SDL_EVENT_KEY_DOWN) {
			CHECK(e.type == (next % 20 ? SDL_EVENT_USER : SDL_EVENT_KEY_DOWN));
			CHECK((e.type == SDL_EVENT_USER ? e.user.code : static_cast<int>(e.key.key)) == next);
			next += 10;
		}
	}
	sender.join();
	pad.Stop();
	CHECK(!SDL_HasEvents(PadThread::First, PadThread::Last));
	setenv("KEEL_PAD_THREAD", "0", 1);
	pad.Start(Receive, [] {});
	CHECK(!pad.Running());
	setenv("KEEL_PAD_THREAD", "1", 1);
	std::sort(latency.begin(), latency.end());
	const auto p99 = latency[Count * 99 / 100 - 1];
	std::printf("%d ordered events, p99 %.3f ms\n", Count, p99 / 1e6);
	CHECK(p99 < 2000000);
}

void VirtualButton() {
	SDL_VirtualJoystickDesc desc {};
	SDL_INIT_INTERFACE(&desc);
	desc.type = SDL_JOYSTICK_TYPE_GAMEPAD;
	desc.nbuttons = SDL_GAMEPAD_BUTTON_COUNT;
	desc.naxes = SDL_GAMEPAD_AXIS_COUNT;
	static const auto id = SDL_AttachVirtualJoystick(&desc);
	CHECK(id != 0);
	auto* gamepad = SDL_OpenGamepad(id);
	CHECK(gamepad);
	static std::atomic<int> pressed;
	PadThread pad;
	pad.Start([](SDL_Event& e) {
		if (e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN && e.gbutton.which == id) ++pressed;
	}, [] {});
	CHECK(SDL_SetJoystickVirtualButton(SDL_GetGamepadJoystick(gamepad), SDL_GAMEPAD_BUTTON_SOUTH, true));
	std::this_thread::sleep_for(50ms);
	pad.Stop();
	CHECK(pressed == 1);
	SDL_CloseGamepad(gamepad);
	CHECK(SDL_DetachVirtualJoystick(id));
}

void Qos() {
#if defined(__APPLE__)
	unsetenv("KEEL_QOS_TABLE");
	std::thread([] {
		CHECK(pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0) == 0);
		ApplyFrameQos(FrameThread::Pad);
		CHECK(qos_class_self() == QOS_CLASS_UTILITY);
	}).join();
	setenv("KEEL_QOS_TABLE", "1", 1);
	std::thread([] {
		for (auto role : {FrameThread::CommandProcessor, FrameThread::Render, FrameThread::Pad}) {
			ApplyFrameQos(FrameThread::Loader);
			CHECK(qos_class_self() == QOS_CLASS_UTILITY);
			ApplyFrameQos(role);
			CHECK(qos_class_self() == QOS_CLASS_USER_INTERACTIVE);
			ApplyFrameQos(FrameThread::Audio);
			CHECK(qos_class_self() == QOS_CLASS_USER_INTERACTIVE);
		}
	}).join();
#endif
}

// rcreview 12-15: the worker's first dispatch (an event queued before Start) asks Running(), as the overlay filter does; it must
// see true, and reading it must not race with Start's jthread assignment (TSan: keel_pad_thread_tests built with -fsanitize=thread).
PadThread* g_asked = nullptr;
std::atomic<int> g_running_seen {0}, g_running_missed {0};
void RunningFromWorker() {
	setenv("KEEL_PAD_THREAD", "1", 1);
	PadThread pad;
	g_asked = &pad;
	for (int i = 0; i < 4; ++i) {
		SDL_Event e {};
		e.type = PadThread::First;
		e.gdevice.which = 7;
		CHECK(SDL_PushEvent(&e));
	}
	pad.Start([](SDL_Event& e) {
		if (e.gdevice.which != 7) return;
		(g_asked->Running() ? g_running_seen : g_running_missed)++;
	}, [] {});
	std::this_thread::sleep_for(50ms);
	pad.Stop();
	CHECK(g_running_seen == 4 && g_running_missed == 0);
	CHECK(!pad.Running());
}
} // namespace

int main() {
	SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, "1");
	CHECK(SDL_Init(SDL_INIT_GAMEPAD));
	unsetenv("KEEL_QOS_TABLE");
	Stall(false);
	Stall(true);
	RunningFromWorker();
	Qos();
	Ordering();
	VirtualButton();
	SDL_Quit();
	std::puts("PASS");
}
#endif
