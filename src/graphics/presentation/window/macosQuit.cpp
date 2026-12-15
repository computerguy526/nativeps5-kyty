#include "graphics/presentation/window/macosQuit.h"

#include "graphics/presentation/window/hostQuit.h"

#include <SDL3/SDL.h>

#if defined(__APPLE__)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <objc/message.h>
#include <objc/runtime.h>

namespace Libs::Graphics {
namespace {

using IdFn   = void* (*)(void*, SEL);

using TerminateFn = void (*)(void*, SEL, void*);
TerminateFn g_system_terminate = nullptr; // NSApp's terminate: before ours (the fallback, hostQuit.h FallBack)
void*       g_app              = nullptr;

void RequestQuit(const char* from, void* sender) {
	const bool fall_back = HostQuit::RequestAt([](SDL_Event* e) {
		if (!SDL_PushEvent(e)) {
			std::fprintf(stderr, "[quit] SDL_PushEvent failed: %s (the latch still ends the loop)\n",
			             SDL_GetError());
		}
	}, SDL_GetTicks() + 1);
	const auto n = HostQuit::Requests().load();
	if (fall_back && g_system_terminate != nullptr && g_app != nullptr) {
		std::fprintf(stderr, "[quit] requested by %s (request %u): the window loop has not taken the first one up for %llu s; "
		                     "the system's quit\n", from, n, static_cast<unsigned long long>(HostQuit::kFallbackMs / 1000));
		g_system_terminate(g_app, sel_registerName("terminate:"), sender);
		return;
	}
	std::fprintf(stderr, "[quit] requested by %s (request %u): ending the window loop\n", from, n);
}

// NSApplication terminate: (Cmd+Q, the app menu, the Dock once the delegate agrees): a quit
// request, not an exit; the renderer ends the process after its saves.
void TerminateReplacement(void* /*self*/, SEL /*cmd*/, void* sender) {
	RequestQuit("terminate:", sender);
}

// The quit Apple Event (what the Dock's Quit and `tell application ... to quit` send):
// handled here directly, so it does not depend on NSApplication's handler reaching terminate:.
void HandleQuitEvent(void* /*self*/, SEL /*cmd*/, void* /*event*/, void* /*reply*/) {
	RequestQuit("the quit Apple Event", nullptr);
}

constexpr uint32_t FourCC(const char (&s)[5]) {
	return (static_cast<uint32_t>(static_cast<unsigned char>(s[0])) << 24u) |
	       (static_cast<uint32_t>(static_cast<unsigned char>(s[1])) << 16u) |
	       (static_cast<uint32_t>(static_cast<unsigned char>(s[2])) << 8u) |
	       static_cast<uint32_t>(static_cast<unsigned char>(s[3]));
}

} // namespace

void MacosQuitInstall() {
	static bool installed = false;
	if (installed) {
		return;
	}
	if (const char* v = std::getenv("KYTY_DOCK_QUIT"); v != nullptr && std::strcmp(v, "0") == 0) {
		return;
	}
	void* app_cls = objc_getClass("NSApplication");
	void* app     = app_cls != nullptr ? reinterpret_cast<IdFn>(objc_msgSend)(
	                                         app_cls, sel_registerName("sharedApplication"))
	                                   : nullptr;
	if (app == nullptr) {
		return;
	}
	installed = true;
	// 1. terminate: on NSApp's own class (SDL's application class, a host's own, or plain).
	g_app = app;
	if (Class cls = object_getClass(static_cast<id>(app)); cls != nullptr) {
		g_system_terminate = reinterpret_cast<TerminateFn>(class_getMethodImplementation(cls, sel_registerName("terminate:")));
		class_replaceMethod(cls, sel_registerName("terminate:"),
		                    reinterpret_cast<IMP>(TerminateReplacement), "v@:@");
	}
	// 2. the quit Apple Event, handled by an object of ours.
	Class target_cls = objc_lookUpClass("KytyQuitTarget");
	if (target_cls == nullptr) {
		target_cls = objc_allocateClassPair(objc_getClass("NSObject"), "KytyQuitTarget", 0);
		if (target_cls != nullptr) {
			class_addMethod(target_cls, sel_registerName("kytyHandleQuit:withReplyEvent:"),
			                reinterpret_cast<IMP>(HandleQuitEvent), "v@:@@");
			objc_registerClassPair(target_cls);
		}
	}
	void* manager_cls = objc_getClass("NSAppleEventManager");
	void* manager     = manager_cls != nullptr
	                        ? reinterpret_cast<IdFn>(objc_msgSend)(
	                              manager_cls, sel_registerName("sharedAppleEventManager"))
	                        : nullptr;
	if (target_cls != nullptr && manager != nullptr) {
		void* target = reinterpret_cast<IdFn>(objc_msgSend)(
		    reinterpret_cast<IdFn>(objc_msgSend)(reinterpret_cast<void*>(target_cls),
		                                         sel_registerName("alloc")),
		    sel_registerName("init"));
		using SetFn = void (*)(void*, SEL, void*, SEL, uint32_t, uint32_t);
		reinterpret_cast<SetFn>(objc_msgSend)(
		    manager, sel_registerName("setEventHandler:andSelector:forEventClass:andEventID:"),
		    target, sel_registerName("kytyHandleQuit:withReplyEvent:"), FourCC("aevt"),
		    FourCC("quit"));
	}
	std::fprintf(stderr, "[quit] Dock/Cmd+Q/menu Quit end the window loop (terminate: and the quit "
	                     "Apple Event handled)\n");
}

} // namespace Libs::Graphics

#else
namespace Libs::Graphics {
void MacosQuitInstall() {}
} // namespace Libs::Graphics
#endif
