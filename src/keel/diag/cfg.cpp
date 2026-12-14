// SPDX-License-Identifier: GPL-2.0-only
#include "keel/cfg.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>

namespace Keel::Cfg {

namespace {

// words.inc: KEEL_WORD(NAME, Type, "default", "owner", "meaning"), KEEL_WORD_RETIRED(NAME, "owner", "why"),
// KEEL_WORD_UNOWNED(NAME, Type, "seen in").
constexpr Entry kTable[] = {
#define KEEL_WORD(N, T, D, O, DOC) {#N, Type::T, D, O, DOC, State::Live},
#define KEEL_WORD_RETIRED(N, O, WHY) {#N, Type::Str, "", O, WHY, State::Retired},
#define KEEL_WORD_UNOWNED(N, T, SEEN) {#N, Type::T, "", "?", SEEN, State::Unowned},
#include "words.inc"
#undef KEEL_WORD
#undef KEEL_WORD_RETIRED
#undef KEEL_WORD_UNOWNED
};

struct Code {
	std::mutex          mutex;
	std::vector<Entry>  entries; // from KEEL_CFG, before the merge
	std::vector<Entry>  merged;
	bool                dirty = true;
	std::set<std::string> reported;
	static Code& Get() {
		static auto* code = new Code; // never destroyed: registrars may run during exit
		return *code;
	}
};

const char* Env(const char* name) {
	return std::getenv(name);
}

const std::vector<Entry>& Merged(Code& code) { // code.mutex held
	if (code.dirty) {
		std::vector<Entry> all(std::begin(kTable), std::end(kTable));
		for (const auto& e: code.entries) {
			auto it = std::find_if(all.begin(), all.end(), [&](const Entry& x) { return std::strcmp(x.name, e.name) == 0; });
			if (it == all.end()) {
				all.push_back(e);
			} else {
				Entry m = e; // the reader's type and default win
				if (it->doc != nullptr && *it->doc != 0 && (e.doc == nullptr || *e.doc == 0)) {
					m.doc = it->doc;
				}
				m.owner = e.owner != nullptr && std::strcmp(e.owner, "keel") != 0 ? e.owner : it->owner;
				*it     = m;
			}
		}
		std::stable_sort(all.begin(), all.end(), [](const Entry& a, const Entry& b) { return std::strcmp(a.name, b.name) < 0; });
		code.merged = std::move(all);
		code.dirty  = false;
	}
	return code.merged;
}

bool IsSpace(char c) {
	return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

} // namespace

const char* TypeName(Type type) noexcept {
	switch (type) {
		case Type::Bool: return "bool";
		case Type::Int: return "int";
		case Type::Float: return "float";
		case Type::Str: return "str";
		case Type::Path: return "path";
	}
	return "str";
}

const char* StateName(State state) noexcept {
	switch (state) {
		case State::Live: return "live";
		case State::Retired: return "retired";
		case State::Unowned: return "unowned";
	}
	return "live";
}

Registrar::Registrar(const char* n, Type t, const char* d, const char* doc, const char* owner, State state) noexcept: name(n), type(t), def(d) {
	auto&           code = Code::Get();
	std::lock_guard lock(code.mutex);
	code.entries.push_back(Entry {n, t, d, owner, doc, state});
	code.dirty = true;
}

const std::vector<Entry>& All() {
	// The vector is rebuilt only when a registrar ran since; callers must not hold it across a dlopen.
	auto&           code = Code::Get();
	std::lock_guard lock(code.mutex);
	return Merged(code);
}

const Entry* Find(std::string_view name) {
	const auto& all = All();
	auto        it  = std::lower_bound(all.begin(), all.end(), name, [](const Entry& e, std::string_view n) { return std::string_view(e.name) < n; });
	return it != all.end() && std::string_view(it->name) == name ? &*it : nullptr;
}

bool Registered(std::string_view name) {
	return Find(name) != nullptr;
}

bool ParseBool(const char* text, bool def) {
	if (text == nullptr || *text == 0) {
		return def;
	}
	return !(std::strcmp(text, "0") == 0 || std::strcmp(text, "false") == 0 || std::strcmp(text, "off") == 0 ||
	         std::strcmp(text, "no") == 0 || std::strcmp(text, "FALSE") == 0 || std::strcmp(text, "OFF") == 0);
}

int64_t ParseInt(const char* text, int64_t def) {
	if (text == nullptr || *text == 0) {
		return def;
	}
	char* end   = nullptr;
	const auto v = std::strtoll(text, &end, 0);
	return end != text ? v : def;
}

double ParseFloat(const char* text, double def) {
	if (text == nullptr || *text == 0) {
		return def;
	}
	char*      end = nullptr;
	const auto v   = std::strtod(text, &end);
	return end != text ? v : def;
}

namespace {
const char* Raw(std::string_view name, Getter get, const Entry*& entry) {
	const std::string n(name);
	entry = Find(name);
	const char* v = (get != nullptr ? get : Env)(n.c_str());
	return v != nullptr && *v != 0 ? v : nullptr;
}
} // namespace

bool GetBool(std::string_view name, Getter get) {
	const Entry* e = nullptr;
	const char*  v = Raw(name, get, e);
	return ParseBool(v, e != nullptr && ParseBool(e->def, false));
}

int64_t GetInt(std::string_view name, Getter get) {
	const Entry* e = nullptr;
	const char*  v = Raw(name, get, e);
	return ParseInt(v, e != nullptr ? ParseInt(e->def, 0) : 0);
}

double GetFloat(std::string_view name, Getter get) {
	const Entry* e = nullptr;
	const char*  v = Raw(name, get, e);
	return ParseFloat(v, e != nullptr ? ParseFloat(e->def, 0) : 0);
}

std::string GetStr(std::string_view name, Getter get) {
	const Entry* e = nullptr;
	const char*  v = Raw(name, get, e);
	return v != nullptr ? v : (e != nullptr && e->def != nullptr ? e->def : "");
}

ScanResult ScanEnvironment(char** envp, LogFn log) {
	ScanResult out;
	if (envp == nullptr) {
		return out;
	}
	auto& code = Code::Get();
	for (char** p = envp; *p != nullptr; p++) {
		const char* eq = std::strchr(*p, '=');
		if (eq == nullptr) {
			continue;
		}
		const std::string name(*p, static_cast<size_t>(eq - *p));
		const bool        keel = name.rfind("KEEL_", 0) == 0;
		if (!keel && name.rfind("KYTY_", 0) != 0 && name.rfind("NPS5_", 0) != 0 && name.rfind("APS5_", 0) != 0) {
			continue;
		}
		const Entry* e = Find(name);
		std::string  line;
		if (e == nullptr) {
			if (!keel) {
				continue; // other components' words are not ours to judge
			}
			line = "Keel cfg: " + name + " is not a registered word (a typo?)";
			out.unknown_keel++;
		} else if (e->state == State::Retired) {
			line = "Keel cfg: " + name + " is retired: " + e->doc;
			out.retired++;
		} else if (e->state == State::Unowned) {
			out.unowned++;
			continue;
		} else {
			out.live++;
			continue;
		}
		bool first = false;
		{
			std::lock_guard lock(code.mutex);
			first = code.reported.insert(name).second;
		}
		if (first && log != nullptr) {
			log(line);
		}
	}
	return out;
}

void ResetScanMemory() {
	auto&           code = Code::Get();
	std::lock_guard lock(code.mutex);
	code.reported.clear();
}

namespace {
std::string Clean(const char* text) { // one TSV cell
	std::string s = text != nullptr ? text : "";
	for (auto& c: s) {
		if (c == '\t' || c == '\n' || c == '\r') {
			c = ' ';
		}
	}
	while (!s.empty() && IsSpace(s.back())) {
		s.pop_back();
	}
	return s;
}
} // namespace

std::string Tsv(bool with_header) {
	std::string out = with_header ? "name\tcomponent\tmeaning\tsource\n" : "";
	for (const auto& e: All()) {
		std::string meaning = Clean(e.doc);
		if (e.state == State::Retired) {
			meaning = "retired: " + meaning;
		}
		out += std::string(e.name) + "\t" + Clean(e.owner) + "\t" + meaning + "\tsrc/keel/diag/words.inc\n";
	}
	return out;
}

std::string Summary(bool list_words) {
	uint32_t           n[3] = {0, 0, 0};
	std::vector<std::string> lists[3];
	for (const auto& e: All()) {
		const auto i = static_cast<size_t>(e.state);
		n[i]++;
		lists[i].push_back(e.name);
	}
	std::string out = "live " + std::to_string(n[0]) + ", retired " + std::to_string(n[1]) + ", unowned " + std::to_string(n[2]) + "\n";
	if (list_words) {
		for (size_t i = 0; i < 3; i++) {
			out += std::string(StateName(static_cast<State>(i))) + ":";
			for (const auto& w: lists[i]) {
				out += " " + w;
			}
			out += "\n";
		}
	}
	return out;
}

} // namespace Keel::Cfg
