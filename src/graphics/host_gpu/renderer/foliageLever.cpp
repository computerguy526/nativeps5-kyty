#include "graphics/host_gpu/renderer/foliageLever.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <sstream>

namespace Libs::Graphics::FoliageLever {

namespace {

thread_local bool t_direct_draw = false;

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
			std::fprintf(stderr, "[foliage] table %s not readable: levers off\n", f);
			return r;
		}
		std::stringstream ss;
		ss << in.rdbuf();
		r->table = ParseTable(ss.str());
		r->on    = true;
		if (const char* s = std::getenv("KYTY_FOLIAGE_START"); s != nullptr && s[0] != '\0') {
			if (!ParseStart(s, r->state))
				std::fprintf(stderr, "[foliage] KYTY_FOLIAGE_START=%s not understood: all off\n", s);
		}
		std::fprintf(stderr, "[foliage] table %s: %zu rows, %u bad lines; start thin %s, sway %s\n",
		             f, r->table.rows.size(), r->table.bad_lines, ThinText(r->state.stride).c_str(),
		             r->state.still ? "STILL" : "on");
		return r;
	}();
	return *rt;
}

// Under r.mu.
uint32_t Republish(Runtime& r) {
	const auto rows = SelectActive(r.table, r.scene, r.state);
	g_active.Publish(rows, r.state.stride);
	return static_cast<uint32_t>(rows.size());
}

} // namespace

bool Enabled() noexcept {
	static const bool on = R().on;
	return on;
}

DirectDrawScope::DirectDrawScope(bool direct): previous(t_direct_draw) {
	t_direct_draw = direct;
}
DirectDrawScope::~DirectDrawScope() {
	t_direct_draw = previous;
}

Effect ForDraw(uint64_t vs_hash, uint64_t ps_hash, bool ps_known) {
	if (!Active()) return {};
	auto e = g_active.Lookup(vs_hash, ps_hash, ps_known);
	if (!t_direct_draw) e.stride = 0;
	return e;
}

bool Listed(uint64_t vs_hash, uint64_t ps_hash, bool ps_known) {
	return Active() && g_active.Lookup(vs_hash, ps_hash, ps_known).Any();
}

void OnKey(bool thin_key, std::string& headline, std::string& line2) {
	if (!Enabled()) return;
	auto&                       r = R();
	std::lock_guard<std::mutex> lock(r.mu);
	if (thin_key)
		r.state.stride = NextStride(r.state.stride);
	else
		r.state.still = !r.state.still;
	const auto rows = Republish(r);
	headline        = Headline(thin_key, r.state);
	line2           = std::to_string(rows) + " shader pairs act in this level (first use compiles)";
	std::fprintf(stderr, "[foliage] key: thin %s, sway %s, %u rows active in %s\n",
	             ThinText(r.state.stride).c_str(), r.state.still ? "STILL" : "on", rows,
	             r.scene.empty() ? "-" : r.scene.c_str());
}

void OnScene(const std::string& scene) {
	if (!Enabled()) return;
	auto&                       r = R();
	std::lock_guard<std::mutex> lock(r.mu);
	if (r.published && scene == r.scene) return;
	const bool changed = scene != r.scene || !r.published;
	r.scene            = scene;
	r.published        = true;
	const auto rows    = Republish(r);
	if (changed)
		std::fprintf(stderr, "[foliage] scene %s: %u rows active (thin %s, sway %s)\n",
		             scene.empty() ? "-" : scene.c_str(), rows, ThinText(r.state.stride).c_str(),
		             r.state.still ? "STILL" : "on");
}

std::vector<std::string> Panel() {
	if (!Enabled()) return {};
	auto&                       r = R();
	std::lock_guard<std::mutex> lock(r.mu);
	State all {2, true};
	uint32_t thin_rows = 0, still_rows = 0;
	for (const auto& row: SelectActive(r.table, r.scene, all))
		(row.kind == Kind::Thin ? thin_rows : still_rows)++;
	return PanelLines(r.state, thin_rows, still_rows);
}

} // namespace Libs::Graphics::FoliageLever
