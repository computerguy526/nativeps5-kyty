#include "graphics/host_gpu/renderer/foliageLever.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <sstream>

namespace Libs::Graphics::FoliageLever {

namespace {

struct Runtime {
	bool        on = false;
	Table       table;
	State       state;
	std::string scene;
	bool        published = false;
	std::mutex  mu;
};

Runtime& R() {
	static Runtime* rt = [] {
		auto*       r = new Runtime;
		const char* f = std::getenv("KYTY_FOLIAGE_FILE");
		if (f == nullptr || f[0] == '\0') return r;
		std::ifstream in(f);
		if (!in) {
			std::fprintf(stderr, "[foliage] table %s not readable: still off\n", f);
			return r;
		}
		std::stringstream ss;
		ss << in.rdbuf();
		r->table = ParseTable(ss.str());
		r->on    = true;
		if (const char* s = std::getenv("KYTY_FOLIAGE_START"); s != nullptr && s[0] != '\0') {
			if (!ParseStart(s, r->state))
				std::fprintf(
				    stderr,
				    "[foliage] KYTY_FOLIAGE_START=%s not understood (still=1|still=0): off\n", s);
		}
		std::fprintf(stderr, "[foliage] table %s: %zu rows, %u bad lines; start sway %s\n", f,
		             r->table.rows.size(), r->table.bad_lines, r->state.still ? "STILL" : "on");
		return r;
	}();
	return *rt;
}

// Under r.mu.
uint32_t Republish(Runtime& r) {
	const auto rows = SelectActive(r.table, r.scene, r.state);
	g_active.Publish(rows);
	return static_cast<uint32_t>(rows.size());
}

} // namespace

bool Enabled() noexcept {
	static const bool on = R().on;
	return on;
}

Effect ForDraw(uint64_t vs_hash, uint64_t ps_hash, bool ps_known) {
	if (!Active()) return {};
	return g_active.Lookup(vs_hash, ps_hash, ps_known);
}

void OnKey(std::string& headline, std::string& line2) {
	if (!Enabled()) return;
	auto&                       r = R();
	std::lock_guard<std::mutex> lock(r.mu);
	r.state.still   = !r.state.still;
	const auto rows = Republish(r);
	headline        = Headline(r.state);
	line2 = r.state.still
	            ? std::to_string(rows) + " wind programs frozen in this level (first use compiles)"
	            : std::string("wind back on");
	std::fprintf(stderr, "[foliage] key: sway %s, %u rows active in %s\n",
	             r.state.still ? "STILL" : "on", rows, r.scene.empty() ? "-" : r.scene.c_str());
}

void OnScene(const std::string& scene) {
	if (!Enabled()) return;
	auto&                       r = R();
	std::lock_guard<std::mutex> lock(r.mu);
	if (r.published && scene == r.scene) return;
	r.scene         = scene;
	r.published     = true;
	const auto rows = Republish(r);
	std::fprintf(stderr, "[foliage] scene %s: %u rows active (sway %s)\n",
	             scene.empty() ? "-" : scene.c_str(), rows, r.state.still ? "STILL" : "on");
}

std::vector<std::string> Panel() {
	if (!Enabled()) return {};
	auto&                       r = R();
	std::lock_guard<std::mutex> lock(r.mu);
	return {PanelLine(r.state, SceneRows(r.table, r.scene))};
}

} // namespace Libs::Graphics::FoliageLever
