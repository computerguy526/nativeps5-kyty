// SPDX-License-Identifier: GPL-2.0-only
// Keel configuration registry (src/keel/diag/cfg.cpp, words.inc). Standalone:
//   clang++ -std=c++20 -Isrc/keel/include tests/keel/KeelCfgTests.cpp src/keel/diag/cfg.cpp -o /tmp/keel_cfg_tests
#include "check.h"
#include "keel/cfg.h"

#include <algorithm>
#include <map>
#include <set>
#include <sstream>

using namespace Keel::Cfg;

KEEL_CFG(KEEL_TEST_BOOL_ON, Bool, "1", "test: bool default on");
KEEL_CFG(KEEL_TEST_INT, Int, "42", "test: int");
KEEL_CFG(KEEL_TEST_FLOAT, Float, "1.5", "test: float");
KEEL_CFG(KEEL_TEST_STR, Str, "hello", "test: string");
KEEL_CFG_RETIRED(KEEL_TEST_OLD, "kyty", "the mechanism was removed");

static std::map<std::string, std::string> g_env;
static const char* FakeGet(const char* n) {
	auto it = g_env.find(n);
	return it == g_env.end() ? nullptr : it->second.c_str();
}
static std::vector<std::string> g_log;
static void Collect(const std::string& l) { g_log.push_back(l); }

static void Parsers() {
	CHECK(ParseBool(nullptr, true));
	CHECK(!ParseBool(nullptr, false));
	CHECK(ParseBool("", true));
	for (const char* off: {"0", "false", "off", "no", "FALSE", "OFF"}) CHECK(!ParseBool(off, true));
	for (const char* on: {"1", "true", "on", "yes", "2", "anything"}) CHECK(ParseBool(on, false));
	CHECK_EQ(ParseInt("12", 5), 12);
	CHECK_EQ(ParseInt("-7", 5), -7);
	CHECK_EQ(ParseInt("0x10", 5), 16);
	CHECK_EQ(ParseInt("zzz", 5), 5);
	CHECK_EQ(ParseInt("", 5), 5);
	CHECK_EQ(ParseInt(nullptr, 9), 9);
	CHECK(ParseFloat("2.5", 1) == 2.5);
	CHECK(ParseFloat("x", 1.25) == 1.25);
	CHECK(ParseFloat(nullptr, 3) == 3);
}

static void Readers() {
	g_env.clear();
	CHECK(GetBool("KEEL_TEST_BOOL_ON", FakeGet));
	CHECK_EQ(GetInt("KEEL_TEST_INT", FakeGet), 42);
	CHECK(GetFloat("KEEL_TEST_FLOAT", FakeGet) == 1.5);
	CHECK_EQ(GetStr("KEEL_TEST_STR", FakeGet), "hello");
	g_env["KEEL_TEST_BOOL_ON"] = "0";
	g_env["KEEL_TEST_INT"]     = "7";
	g_env["KEEL_TEST_FLOAT"]   = "0.25";
	g_env["KEEL_TEST_STR"]     = "x y";
	CHECK(!GetBool("KEEL_TEST_BOOL_ON", FakeGet));
	CHECK_EQ(GetInt("KEEL_TEST_INT", FakeGet), 7);
	CHECK(GetFloat("KEEL_TEST_FLOAT", FakeGet) == 0.25);
	CHECK_EQ(GetStr("KEEL_TEST_STR", FakeGet), "x y");
	g_env["KEEL_TEST_INT"] = ""; // empty = unset
	CHECK_EQ(GetInt("KEEL_TEST_INT", FakeGet), 42);
	// An unregistered name reads as unset.
	CHECK(!GetBool("KEEL_NOT_A_WORD", FakeGet));
	CHECK_EQ(GetInt("KEEL_NOT_A_WORD", FakeGet), 0);
	CHECK_EQ(GetStr("KEEL_NOT_A_WORD", FakeGet), "");
	// The registrar's own reader.
	g_env.clear();
	CHECK_EQ(keel_cfg_KEEL_TEST_INT.Int(FakeGet), 42);
	CHECK(keel_cfg_KEEL_TEST_BOOL_ON.Bool(FakeGet));
}

static void TableShape() {
	const auto& all = All();
	CHECK(all.size() > 300); // the generated profile words
	std::set<std::string> seen;
	bool sorted = true, unique = true, named = true, owned = true;
	for (size_t i = 0; i < all.size(); i++) {
		const std::string n = all[i].name;
		if (i > 0 && !(std::string(all[i - 1].name) < n)) sorted = false;
		if (!seen.insert(n).second) unique = false;
		if (n.empty() || !std::all_of(n.begin(), n.end(), [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; })) named = false;
		if (all[i].owner == nullptr || *all[i].owner == 0) owned = false;
	}
	CHECK(sorted);
	CHECK(unique);
	CHECK(named);
	CHECK(owned);
	// Keel's own words, always registered.
	for (const char* n: {"KEEL_DIAG", "KEEL_CAP", "KEEL_HOST", "KEEL_AGC", "KEEL_VOUT", "KEEL_GMEM", "KEEL_CP", "NPS5_EXIT_REASON", "KYTY_LIVE_FILE", "KYTY_FLIGHTREC"})
		CHECK(Registered(n));
	CHECK(Find("KEEL_DIAG") != nullptr && Find("KEEL_DIAG")->state == State::Live);
	CHECK(Find("NOPE_NOT_REGISTERED") == nullptr);
	CHECK(Find("") == nullptr);
	// Merge: the code registration of a word that words.inc also holds keeps one row.
	size_t n = 0;
	for (const auto& e: all) n += std::string(e.name) == "KEEL_TEST_INT";
	CHECK_EQ(n, 1u);
}

static void RetiredAndScan() {
	const Entry* e = Find("KEEL_TEST_OLD");
	CHECK(e != nullptr && e->state == State::Retired);
	CHECK(Registered("KEEL_TEST_OLD")); // retired counts as registered: no profile row has to change
	g_log.clear();
	ResetScanMemory();
	char a[] = "KEEL_TEST_OLD=1", b[] = "KEEL_TYPO_WORD=1", c[] = "KEEL_TEST_INT=3", d[] = "KYTY_NOT_OURS_AT_ALL=1", f[] = "PATH=/bin";
	char* envp[] = {a, b, c, d, f, nullptr};
	auto  r      = ScanEnvironment(envp, Collect);
	CHECK_EQ(r.retired, 1u);
	CHECK_EQ(r.unknown_keel, 1u);
	CHECK(r.live >= 1);
	CHECK_EQ(g_log.size(), 2u);
	CHECK(g_log[0] == "Keel cfg: KEEL_TEST_OLD is retired: the mechanism was removed");
	CHECK(g_log[1].find("KEEL_TYPO_WORD is not a registered word") != std::string::npos);
	// Once per word.
	g_log.clear();
	ScanEnvironment(envp, Collect);
	CHECK(g_log.empty());
	ResetScanMemory();
	ScanEnvironment(envp, Collect);
	CHECK_EQ(g_log.size(), 2u);
	// A null block and a null log do nothing wrong.
	CHECK_EQ(ScanEnvironment(nullptr, Collect).live, 0u);
	ResetScanMemory();
	ScanEnvironment(envp, nullptr);
}

static void TsvOutput() {
	const std::string t = Tsv(true);
	std::istringstream in(t);
	std::string        line;
	std::getline(in, line);
	CHECK_EQ(line, "name\tcomponent\tmeaning\tsource");
	size_t rows = 0;
	bool   four = true, retired = false;
	while (std::getline(in, line)) {
		rows++;
		if (std::count(line.begin(), line.end(), '\t') != 3) four = false;
		if (line.rfind("KEEL_TEST_OLD\t", 0) == 0 && line.find("\tretired: the mechanism was removed\t") != std::string::npos) retired = true;
	}
	CHECK(four);
	CHECK(retired);
	CHECK_EQ(rows, All().size());
	CHECK(Tsv(false).rfind("name\t", 0) != 0);
	const auto s = Summary(true);
	CHECK(s.find("live ") == 0);
	CHECK(s.find("retired: KEEL_TEST_OLD") != std::string::npos);
	CHECK(Summary(false).find('\n') == Summary(false).size() - 1);
}

static void TypeNames() {
	CHECK_EQ(std::string(TypeName(Type::Bool)), "bool");
	CHECK_EQ(std::string(TypeName(Type::Path)), "path");
	CHECK_EQ(std::string(StateName(State::Unowned)), "unowned");
	CHECK_EQ(std::string(StateName(State::Retired)), "retired");
}

int main() {
	Parsers();
	Readers();
	TableShape();
	RetiredAndScan();
	TsvOutput();
	TypeNames();
	return Finish("keel_cfg_tests");
}
