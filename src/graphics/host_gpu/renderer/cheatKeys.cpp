#include "graphics/host_gpu/renderer/cheatKeys.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

#if defined(__APPLE__) || defined(__linux__)
#include <dlfcn.h>
#endif

namespace Libs::Graphics::CheatKeys {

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
		auto*       r    = new Runtime;
		const char* g    = std::getenv("NPS5_CHEAT_KEYS");
		const bool  gate = g != nullptr && g[0] == '1' && g[1] == '\0';
#if defined(__APPLE__) || defined(__linux__)
		if (gate) {
			r->api.count = reinterpret_cast<int (*)()>(dlsym(RTLD_DEFAULT, "nps5_patches_count"));
			r->api.desc  = reinterpret_cast<const DescHead* (*)(int)>(
			    dlsym(RTLD_DEFAULT, "nps5_patches_desc"));
			r->api.get = reinterpret_cast<int (*)(int)>(dlsym(RTLD_DEFAULT, "nps5_patches_get"));
			r->api.live_set =
			    reinterpret_cast<int (*)(int, int)>(dlsym(RTLD_DEFAULT, "nps5_patches_live_set"));
		}
#endif
		const bool have = gate && r->api.count && r->api.desc && r->api.get && r->api.live_set;
		r->ctl.Init(
		    have,
		    [r](const char* key) {
			    const int n = r->api.count();
			    for (int i = 0; i < n; i++) {
				    const DescHead* d = r->api.desc(i);
				    if (d != nullptr && d->key != nullptr && std::strcmp(d->key, key) == 0)
					    return i;
			    }
			    return -1;
		    },
		    [r](int i) { return r->api.get(i); });
		if (gate) {
			std::fprintf(stderr, "[cheatkeys] NPS5_CHEAT_KEYS=1: %s\n",
			             r->ctl.Enabled()
			                 ? "enabled (0 = infinite jumps, - = invincible)"
			                 : (have ? "off: this binary has no cheat patch points"
			                         : "off: no nps5_patches_live_set in this binary"));
		}
		return r;
	}();
	return *rt;
}

} // namespace

bool Enabled() noexcept {
	static const bool on = R().ctl.Enabled();
	return on;
}

bool HandleKey(Key key, bool pressed) {
	if (!Enabled() || key == Key::None) return false;
	auto&                       r = R();
	std::lock_guard<std::mutex> lock(r.mu);
	const auto                  res =
	    r.ctl.OnKey(key, pressed, [&r](int i, int on) { return r.api.live_set(i, on); });
	if (res.changed || res.failed) {
		std::fprintf(stderr, "[cheatkeys] %s (%s)\n", res.line1.c_str(), res.line2.c_str());
		SceneSkip::ShowToast(res.line1, res.line2);
	}
	return res.consumed;
}

void StartScript() {
	const char* v = std::getenv("NPS5_CHEAT_KEYS_SCRIPT");
	if (v == nullptr || v[0] == '\0' || !Enabled()) return;
	const auto script = ParseKeyScript(v);
	std::fprintf(stderr, "[cheatkeys] key script: %zu presses, %u bad entries\n",
	             script.keys.size(), script.bad);
	if (script.keys.empty()) return;
	std::thread([script] {
		const auto t0 = std::chrono::steady_clock::now();
		for (const auto& k: script.keys) {
			std::this_thread::sleep_until(t0 + std::chrono::milliseconds(k.at_ms));
			for (int attempt = 0; attempt < 10; attempt++) {
				std::fprintf(
				    stderr, "[cheatkeys] key script: press %s at %.1f s\n",
				    k.key == Key::Jump ? "0" : "-",
				    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
				auto& r = R();
				int   v = -1;
				{
					std::lock_guard<std::mutex> lock(r.mu);
					const auto                  res = r.ctl.OnKey(
					    k.key, true, [&r, &v](int i, int on) { return v = r.api.live_set(i, on); });
					if (res.changed || res.failed) {
						std::fprintf(stderr, "[cheatkeys] %s (%s)\n", res.line1.c_str(),
						             res.line2.c_str());
						SceneSkip::ShowToast(res.line1, res.line2);
					}
				}
				if (v >= 0) break;
				std::this_thread::sleep_for(std::chrono::seconds(1));
			}
		}
	}).detach();
}

size_t AppendPanel(SceneSkip::PanelText* out, size_t used, size_t cap) {
	if (!Enabled()) return used;
	auto&                       r = R();
	std::lock_guard<std::mutex> lock(r.mu);
	for (const auto& l: r.ctl.MakePanel()) {
		if (used >= cap) break;
		std::snprintf(out[used].text, sizeof(out[used].text), "%s", l.text.c_str());
		out[used].kind = static_cast<uint8_t>(l.kind);
		used++;
	}
	return used;
}

} // namespace Libs::Graphics::CheatKeys
