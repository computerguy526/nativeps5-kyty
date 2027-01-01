#include "graphics/host_gpu/renderer/sceneSkip.h"

#include "graphics/host_gpu/renderer/cheatKeys.h"
#include "graphics/host_gpu/renderer/foliageLever.h"
#include "graphics/host_gpu/renderer/patchLiveKey.h"
#include "graphics/presentation/window/macosMenu.h"
#include "graphics/host_gpu/renderer/physLiveKey.h"
#include "graphics/host_gpu/renderer/pipeline/launchPhase.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>

#if defined(__APPLE__) || defined(__linux__)
#include <dlfcn.h>
#include <unistd.h>
#else
#include <process.h>
#endif

namespace Libs::Graphics::SceneSkip {

namespace {

struct Runtime {
	bool                  keys         = false;
	bool                  table_loaded = false;
	Table                 table;
	Controller            ctl;
	std::string           state_path;
	std::string           scene;
	std::mutex            mu;
	std::mutex            toast_mu;
	Toast                 toast;
	std::atomic<uint64_t> toast_until_ms {0};
	std::atomic<uint32_t> toast_revision {0};
	std::atomic<uint64_t> panel_until_ms {
	    0}; // 4 panel deadline (PanelClock, atomic so the overlay thread reads it without the lock)
};

uint64_t NowMs() {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
	                                 std::chrono::steady_clock::now().time_since_epoch())
	                                 .count());
}

bool EnvOn(const char* name) {
	const char* v = std::getenv(name);
	return v != nullptr && v[0] == '1' && v[1] == '\0';
}

void StartKeyScript(const Runtime& r);

Runtime& R() {
	static Runtime* rt = [] {
		auto* r = new Runtime;
		r->keys = EnvOn("KYTY_SCENE_KEYS");
		if (const char* f = std::getenv("KYTY_SCENE_SKIP_FILE"); f != nullptr && f[0] != '\0') {
			std::ifstream in(f);
			if (in) {
				std::stringstream ss;
				ss << in.rdbuf();
				r->table        = ParseTable(ss.str());
				r->table_loaded = true;
				std::fprintf(stderr,
				             "[scenery] table %s: %zu presets, %zu skip rows, %u bad lines, %u "
				             "over the limit\n",
				             f, r->table.presets.size(), r->table.skips.size(), r->table.bad_lines,
				             r->table.dropped);
			} else {
				std::fprintf(stderr, "[scenery] table %s not readable: instant skip off\n", f);
			}
		}
		if (const char* s = std::getenv("KYTY_SCENE_STATE_FILE"); s != nullptr) r->state_path = s;
		r->ctl.Init(r->table);
		StartKeyScript(*r);
		PatchLive::StartScript(); // NPS5_PATCH_LIVE_KEY_SCRIPT (opt-in patch key, default off)
		CheatKeys::StartScript(); // NPS5_CHEAT_KEYS_SCRIPT (opt-in cheat keys, default off)
		MacosMenuStartScript();   // NPS5_MENU_TEST_SCRIPT (checks only, default off)
		return r;
	}();
	return *rt;
}

// Whether anything of this feature is on (decided once; the flip hook returns at once when not).
bool FeatureOn() {
	static const bool on = std::getenv("KYTY_SCENE_KEYS") != nullptr ||
	                       std::getenv("KYTY_SCENE_SKIP_FILE") != nullptr ||
	                       FoliageLever::Enabled(); // nps5 foliage still
	return on;
}

std::string CurrentScene() {
#if defined(__APPLE__) || defined(__linux__)
	using Fn       = const char* (*)();
	static Fn func = reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT, "nps5_vfs_current_scene"));
	if (func != nullptr) {
		if (const char* name = func(); name != nullptr) return LaunchPhase::ParseLastScene(name);
	}
#endif
	return {};
}

// Under r.mu: publish the pairs of the current scene for the current mask.
uint32_t Republish(Runtime& r) {
	const auto rows = SelectActive(r.table, r.scene, r.ctl.Current());
	g_active.Publish(rows);
	return static_cast<uint32_t>(rows.size());
}

void WriteState(const Runtime& r) {
	if (r.state_path.empty()) return;
	const auto tmp = r.state_path + ".tmp";
	{
		std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
		if (!out) return;
		out << r.ctl.StateText();
	}
	std::rename(tmp.c_str(), r.state_path.c_str());
}

} // namespace

bool KeysEnabled() noexcept {
	static const bool on = EnvOn("KYTY_SCENE_KEYS");
	return on;
}

// ---- live physics mode key (physLiveKey.h) ----
namespace {

long ProcessId() {
#if defined(__APPLE__) || defined(__linux__)
	return static_cast<long>(getpid());
#else
	return static_cast<long>(_getpid());
#endif
}

struct PhysRuntime {
	std::mutex           mu;
	PhysLive::Controller ctl;
	std::string          path;
};

void WritePhysState(const PhysRuntime& p) {
	const auto tmp = p.path + ".tmp";
	{
		std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
		if (!out) {
			std::fprintf(stderr, "[physkey] W state file %s not writable\n", tmp.c_str());
			return;
		}
		out << PhysLive::StateText(p.ctl.Seq(), p.ctl.Current(), ProcessId());
	}
	std::rename(tmp.c_str(), p.path.c_str());
}

PhysRuntime& P() {
	static PhysRuntime* rt = [] {
		auto* p = new PhysRuntime;
		if (PhysLive::EnvIsOne(std::getenv("NPS5_PHYS_LIVE_OBJONLY"))) {
			p->ctl.Init(PhysLive::StartModeObjOnly(std::getenv("NPS5_PHYS_DTCLAMP_OBJ"))
			                ? PhysLive::Mode::Clamp
			                : PhysLive::Mode::Off,
			            true);
		} else {
			p->ctl.Init(PhysLive::StartMode(
			    std::getenv("NPS5_PHYS_SUBSTEP_WORLD_CLAMP"), std::getenv("NPS5_PHYS_DTCLAMP_OBJ"),
			    std::getenv("NPS5_PHYS_SUBSTEP"), std::getenv("NPS5_PHYS_SUBSTEP_WORLD")));
		}
		p->path = PhysLive::StatePath(std::getenv("NPS5_PHYS_LIVE_FILE"), std::getenv("TMPDIR"),
		                              ProcessId());
		WritePhysState(*p); // seq 0: the launch state (the runtime never switches on seq 0)
		std::fprintf(stderr, "[physkey] key %s on: start mode %s, state file %s\n",
		             PhysLive::kKeyLabel, PhysLive::ModeName(p->ctl.Current()), p->path.c_str());
		return p;
	}();
	return *rt;
}

} // namespace

bool PhysKeyEnabled() noexcept {
	static const bool on = PhysLive::EnvIsOne(std::getenv("NPS5_PHYS_LIVE_KEY"));
	return on;
}

bool PatchKeyEnabled() noexcept {
	static const bool on = []() {
		const char* v = std::getenv("NPS5_PATCH_LIVE_KEY");
		return v != nullptr && v[0] != '\0';
	}();
	return on;
}

bool HandlePhysKey(bool pressed) {
	if (!PhysKeyEnabled()) return false;
	if (!pressed)
		return true; // up / repeat of the physics key (Shift+9) never reach the game either
	auto&       p = P();
	std::string h, l2;
	{
		std::lock_guard<std::mutex> lock(p.mu);
		p.ctl.Cycle();
		WritePhysState(p);
		std::fprintf(stderr, "%s\n", p.ctl.LogLine(p.path).c_str());
		h  = p.ctl.Headline();
		l2 = p.ctl.Line2();
	}
	auto& r = R();
	{
		std::lock_guard<std::mutex> t(r.toast_mu);
		r.toast = Toast {h, l2};
	}
	{
		PanelClock pc {r.panel_until_ms.load(std::memory_order_acquire)};
		pc.Extend(NowMs());
		r.panel_until_ms.store(pc.until_ms, std::memory_order_release);
	}
	r.toast_until_ms.store(NowMs() + kToastMs, std::memory_order_release);
	r.toast_revision.fetch_add(1, std::memory_order_relaxed);
	return true;
}

bool HandleKey(Key key, bool shift, bool pressed) {
	if (!KeysEnabled()) return false;
	auto& r = R();
	// nps5 foliage still (KYTY_FOLIAGE_FILE, default off): Shift+8 toggles the wind. Without the
	// file Shift+8 stays moss as before.
	// nps5 foliage fast wind (fast rows in KYTY_FOLIAGE_FILE): Shift+7 cycles the FAST level.
	// Without fast rows Shift+7 stays grass as before.
	const bool still_key = shift && key == Key::Moss && FoliageLever::Enabled();
	const bool fast_key  = shift && key == Key::Grass && FoliageLever::FastEnabled();
	// nps5 wind detail (KYTY_WIND_STEPS_KEY=1 and steps rows in KYTY_FOLIAGE_FILE): Shift+4 cycles
	// it. Otherwise Shift+4 stays the panel as before.
	const bool steps_key = shift && key == Key::Help && FoliageLever::StepsEnabled();
	if (still_key || fast_key || steps_key) {
		if (!pressed) return true;
		std::string h, l2;
		if (steps_key)
			FoliageLever::OnStepsKey(h, l2);
		else if (fast_key)
			FoliageLever::OnFastKey(h, l2);
		else
			FoliageLever::OnKey(h, l2);
		{
			PanelClock pc {r.panel_until_ms.load(std::memory_order_acquire)};
			pc.Extend(NowMs());
			r.panel_until_ms.store(pc.until_ms, std::memory_order_release);
		}
		{
			std::lock_guard<std::mutex> t(r.toast_mu);
			r.toast = Toast {h, l2};
		}
		r.toast_until_ms.store(NowMs() + kToastMs, std::memory_order_release);
		r.toast_revision.fetch_add(1, std::memory_order_relaxed);
		return true;
	}
	std::lock_guard<std::mutex> lock(r.mu);
	const auto                  res = r.ctl.OnKey(true, key, shift, pressed);
	if (!res.consumed || !pressed) return res.consumed;
	{
		PanelClock pc {r.panel_until_ms.load(std::memory_order_acquire)};
		const auto now = NowMs();
		if (res.panel)
			pc.Toggle(now);
		else
			pc.Extend(now);
		r.panel_until_ms.store(pc.until_ms, std::memory_order_release);
		r.toast_revision.fetch_add(1, std::memory_order_relaxed);
	}
	if (res.panel) return true;
	uint32_t pairs = 0;
	if (res.changed) {
		pairs = Republish(r);
		WriteState(r);
		std::fprintf(stderr, "%s\n", r.ctl.LogLine(res.cat, pairs, r.scene).c_str());
	} else {
		pairs = static_cast<uint32_t>(SelectActive(r.table, r.scene, r.ctl.Current()).size());
	}
	{
		std::lock_guard<std::mutex> t(r.toast_mu);
		r.toast = r.ctl.MakeToast(res.headline, pairs, res.show);
	}
	r.toast_until_ms.store(NowMs() + kToastMs, std::memory_order_release);
	r.toast_revision.fetch_add(1, std::memory_order_relaxed);
	return true;
}

void OnCpFlip() {
	if (!FeatureOn()) return;
	auto& r     = R();
	auto  scene = CurrentScene();
	FoliageLever::OnScene(scene); // nps5 foliage still (no-op without KYTY_FOLIAGE_FILE)
	std::lock_guard<std::mutex> lock(r.mu);
	if (scene != r.scene) {
		r.scene = std::move(scene);
		r.toast_revision.fetch_add(1, std::memory_order_relaxed); // an open 4 panel names the level
		r.ctl.MarkLoaded(); // a level was entered: its data is the one the launcher staged
		const auto pairs = Republish(r);
		std::fprintf(stderr, "[scenery] scene %s: %u shader pairs active (%s)\n",
		             r.scene.empty() ? "-" : r.scene.c_str(), pairs, r.ctl.RowText().c_str());
	}
}

bool ToastWanted() noexcept {
	if (!KeysEnabled() && !PhysKeyEnabled() && !PatchKeyEnabled()) return false;
	return NowMs() < R().toast_until_ms.load(std::memory_order_acquire);
}

uint32_t ToastRevision() noexcept {
	if (!KeysEnabled() && !PhysKeyEnabled() && !PatchKeyEnabled()) return 0;
	return R().toast_revision.load(std::memory_order_relaxed);
}

bool ToastView(char* line1, size_t cap1, char* line2, size_t cap2, float& alpha) {
	if (!KeysEnabled() && !PhysKeyEnabled() && !PatchKeyEnabled()) return false;
	auto&      r     = R();
	const auto now   = NowMs();
	const auto until = r.toast_until_ms.load(std::memory_order_acquire);
	if (now >= until) return false;
	alpha = until - now >= kToastFadeMs
	            ? 1.0f
	            : static_cast<float>(until - now) / static_cast<float>(kToastFadeMs);
	std::lock_guard<std::mutex> t(r.toast_mu);
	std::snprintf(line1, cap1, "%s", r.toast.line1.c_str());
	std::snprintf(line2, cap2, "%s", r.toast.line2.c_str());
	return true;
}

bool PanelWanted() noexcept {
	if (!KeysEnabled()) return false;
	return NowMs() < R().panel_until_ms.load(std::memory_order_acquire);
}

size_t PanelView(PanelText* out, size_t cap, float& alpha) {
	if (!KeysEnabled()) return 0;
	auto&            r   = R();
	const auto       now = NowMs();
	const PanelClock pc {r.panel_until_ms.load(std::memory_order_acquire)};
	if (!pc.Open(now)) return 0;
	alpha = pc.Alpha(now);
	std::vector<PanelLine> lines;
	{
		std::lock_guard<std::mutex> lock(r.mu);
		lines = r.ctl.MakePanel(r.table, r.scene);
	}
	if (PhysKeyEnabled()) { // Shift+9: the scenery line 9 keeps its meaning (plain 9)
		auto&                       p = P();
		std::lock_guard<std::mutex> lock(p.mu);
		lines.push_back({p.ctl.PanelLine(), PanelKind::Heading});
	}
	if (PatchKeyEnabled()) { // Shift+6 (NPS5_PATCH_LIVE_KEY): "GI on|off"
		auto l = PatchLive::PanelLine();
		if (!l.empty()) lines.push_back({std::move(l), PanelKind::Heading});
	}
	for (auto& l: FoliageLever::Panel()) // nps5 foliage still (empty without KYTY_FOLIAGE_FILE)
		lines.push_back({std::move(l), PanelKind::Heading});
	size_t n = 0;
	for (const auto& l: lines) {
		if (n >= cap) break;
		std::snprintf(out[n].text, sizeof(out[n].text), "%s", l.text.c_str());
		out[n].kind = static_cast<uint8_t>(l.kind);
		n++;
	}
	return CheatKeys::AppendPanel(out, n,
	                              cap); // the cheat section (empty unless NPS5_CHEAT_KEYS=1
	                                    // and the binary has the patch points)
}

void ShowToast(const std::string& line1, const std::string& line2) {
	if (!KeysEnabled() && !PhysKeyEnabled() && !PatchKeyEnabled()) return;
	auto& r = R();
	{
		std::lock_guard<std::mutex> t(r.toast_mu);
		r.toast = Toast {line1, line2};
	}
	r.toast_until_ms.store(NowMs() + kToastMs, std::memory_order_release);
	r.toast_revision.fetch_add(1, std::memory_order_relaxed);
}

std::string OverlayRow() {
	if (!KeysEnabled()) return {};
	auto&                       r = R();
	std::lock_guard<std::mutex> lock(r.mu);
	return r.ctl.RowText();
}

namespace {

// KYTY_SCENE_KEYS_SCRIPT (automated checks only, default off): a detached thread presses the
// scripted keys through the same HandleKey path a real key takes (so the state file, the log line
// and the toast are the real ones). Needs KYTY_SCENE_KEYS=1.
void StartKeyScript(const Runtime& r) {
	const char* v = std::getenv("KYTY_SCENE_KEYS_SCRIPT");
	if (!r.keys || v == nullptr || v[0] == '\0') return;
	const auto script = ParseKeyScript(v);
	std::fprintf(stderr, "[scenery] key script: %zu presses, %u bad entries\n", script.keys.size(),
	             script.bad);
	if (script.keys.empty()) return;
	std::thread([script] {
		const auto t0 = std::chrono::steady_clock::now();
		for (const auto& k: script.keys) {
			std::this_thread::sleep_until(t0 + std::chrono::milliseconds(k.at_ms));
			std::fprintf(stderr, "[scenery] key script: press %d at %.1f s\n",
			             static_cast<int>(k.key), static_cast<double>(k.at_ms) / 1000.0);
			HandleKey(k.key, k.shift, true);
			HandleKey(k.key, k.shift, false);
		}
	}).detach();
}

} // namespace

} // namespace Libs::Graphics::SceneSkip
