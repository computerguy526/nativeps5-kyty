#include "graphics/host_gpu/renderer/patchLiveKey.h"

#include "graphics/host_gpu/renderer/sceneSkip.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>

#if defined(__APPLE__) || defined(__linux__)
#include <dlfcn.h>
#endif

namespace Libs::Graphics::PatchLive {

namespace {

// The first member of the recompiler's Nps5PatchDesc is the key (nps5_patches.h); only that is
// read.
struct DescHead {
	const char* key;
};

struct Api {
	int (*count)()               = nullptr;
	const DescHead* (*desc)(int) = nullptr;
	int (*get)(int)              = nullptr;
	int (*live_set)(int, int)    = nullptr;
};

struct Runtime {
	Api        api;
	Controller ctl;
	std::mutex mu;
};

Runtime& R() {
	static Runtime* rt = [] {
		auto*        r = new Runtime;
		const Config cfg =
		    ParseConfig(std::getenv("NPS5_PATCH_LIVE_KEY"), std::getenv("NPS5_PATCH_LIVE_LABEL"),
		                std::getenv("NPS5_PATCH_LIVE_INVERT"));
#if defined(__APPLE__) || defined(__linux__)
		if (cfg.enabled) {
			r->api.count = reinterpret_cast<int (*)()>(dlsym(RTLD_DEFAULT, "nps5_patches_count"));
			r->api.desc  = reinterpret_cast<const DescHead* (*)(int)>(
			    dlsym(RTLD_DEFAULT, "nps5_patches_desc"));
			r->api.get = reinterpret_cast<int (*)(int)>(dlsym(RTLD_DEFAULT, "nps5_patches_get"));
			r->api.live_set =
			    reinterpret_cast<int (*)(int, int)>(dlsym(RTLD_DEFAULT, "nps5_patches_live_set"));
		}
#endif
		const bool have =
		    cfg.enabled && r->api.count && r->api.desc && r->api.get && r->api.live_set;
		r->ctl.Init(
		    cfg,
		    [r, have](const char* key) {
			    if (!have) return -1;
			    const int n = r->api.count();
			    for (int i = 0; i < n; i++) {
				    const DescHead* d = r->api.desc(i);
				    if (d != nullptr && d->key != nullptr && std::strcmp(d->key, key) == 0)
					    return i;
			    }
			    return -1;
		    },
		    [r](int i) { return r->api.get(i); });
#if defined(KYTY_PSM)
		if (cfg.enabled) r->ctl.SetRefuseOn(RefusedOnMetal(cfg.patch, EnvIsOne(std::getenv("NPS5_PSM_TEX_COMPARE_NONDEPTH"))));
#endif
		if (cfg.enabled) {
			std::fprintf(stderr, "[patchkey] NPS5_PATCH_LIVE_KEY=%s: %s\n", cfg.patch.c_str(),
			             r->ctl.Available()
			                 ? "enabled (Shift+6 toggles)"
			                 : (have ? "off: this binary has no such patch"
			                         : "off: no nps5_patches_live_set in this binary"));
		}
		return r;
	}();
	return *rt;
}

} // namespace

bool Available() noexcept {
	static const bool on = R().ctl.Available();
	return on;
}

bool HandleKey(bool pressed) {
	if (!Available()) return false;
	auto&                       r = R();
	std::lock_guard<std::mutex> lock(r.mu);
	const auto res = r.ctl.OnKey(pressed, [&r](int i, int on) { return r.api.live_set(i, on); });
	if (res.changed || res.failed || res.refused) {
		std::fprintf(stderr, "[patchkey] %s (%s)\n", res.line1.c_str(), res.line2.c_str());
		if (res.changed) std::fprintf(stderr, "%s\n", r.ctl.LogLine().c_str());
		SceneSkip::ShowToast(res.line1, res.line2);
	}
	return res.consumed;
}

std::string PanelLine() {
	if (!Available()) return {};
	auto&                       r = R();
	std::lock_guard<std::mutex> lock(r.mu);
	return r.ctl.PanelLine();
}

void StartScript() {
	const char* v = std::getenv("NPS5_PATCH_LIVE_KEY_SCRIPT");
	if (v == nullptr || v[0] == '\0' || !Available()) return;
	const auto script = ParseScript(v);
	std::fprintf(stderr, "[patchkey] key script: %zu presses, %u bad entries\n",
	             script.at_ms.size(), script.bad);
	if (script.at_ms.empty()) return;
	std::thread([script] {
		const auto t0 = std::chrono::steady_clock::now();
		for (const uint64_t at: script.at_ms) {
			std::this_thread::sleep_until(t0 + std::chrono::milliseconds(at));
			for (int attempt = 0; attempt < 10; attempt++) {
				std::fprintf(
				    stderr, "[patchkey] key script: press at %.1f s\n",
				    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
				auto& r = R();
				int   v       = -1;
				bool  refused = false;
				{
					std::lock_guard<std::mutex> lock(r.mu);
					const auto                  res = r.ctl.OnKey(
					    true, [&r, &v](int i, int on) { return v = r.api.live_set(i, on); });
					refused = res.refused;
					if (res.changed || res.failed || res.refused) {
						std::fprintf(stderr, "[patchkey] %s (%s)\n", res.line1.c_str(),
						             res.line2.c_str());
						if (res.changed) std::fprintf(stderr, "%s\n", r.ctl.LogLine().c_str());
						SceneSkip::ShowToast(res.line1, res.line2);
					}
				}
				if (v >= 0 || refused) break;
				std::this_thread::sleep_for(std::chrono::seconds(1));
			}
		}
	}).detach();
}

} // namespace Libs::Graphics::PatchLive
