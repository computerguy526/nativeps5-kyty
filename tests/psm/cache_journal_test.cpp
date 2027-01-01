// psm-src: src/graphics/psm/psm_cache.cpp
// psm-flags: -DXXH_INLINE_ALL
// The journal of shaders and pipelines (psm_cache.h): nothing recorded is lost, whatever ends the
// process; what is damaged is skipped. Merging and the order to build in. Synthetic records.

#include "graphics/psm/psm_cache.h"
#include "psm_test.h"

#include <algorithm>
#include <atomic>
#include <csignal>
#include <fstream>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

using namespace Libs::Graphics::Psm::Cache;
namespace fs = std::filesystem;

namespace {

fs::path Dir(const char* name) {
	static const auto root = fs::temp_directory_path() / ("psm-cache-test-" + std::to_string(getpid()));
	auto              dir  = root / name;
	fs::create_directories(dir);
	return dir;
}
ShaderRecord Sh(uint64_t n, uint32_t stage = 1) {
	return {n, n * 10, stage, 0, 0};
}
PipelineRecord Pi(uint64_t vs, uint64_t ps, uint32_t state) {
	return {Sh(vs).Key(), ps != 0 ? Sh(ps, 2).Key() : 0, {1, state, 3}};
}
std::vector<uint8_t> Bytes(const fs::path& path) {
	std::ifstream in(path, std::ios::binary);
	return {std::istreambuf_iterator<char>(in), {}};
}
void Write(const fs::path& path, const std::vector<uint8_t>& bytes) {
	std::ofstream out(path, std::ios::binary);
	out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}
Records Read(const fs::path& path) {
	Records r;
	(void)ReadRecords(path, r);
	return r;
}
std::vector<uint64_t> Guests(const Records& r) { // shaders, in their order
	std::vector<uint64_t> out;
	for (const auto& s: r.shaders) out.push_back(s.guest);
	return out;
}
// A process that records and then ends in a way that runs nothing.
int InChild(const std::function<void()>& work) {
	const auto pid = fork();
	if (pid == 0) {
		work();
		_exit(0);
	}
	int status = 0;
	waitpid(pid, &status, 0);
	return status;
}

} // namespace

PSM_TEST(records_come_back_in_first_use_order) {
	const auto path = Dir("order") / "psm.journal";
	{
		Journal j;
		PSM_CHECK(j.Open(path));
		PSM_CHECK(j.Note(Sh(3)));
		PSM_CHECK(j.Note(Sh(4, 2)));
		PSM_CHECK(j.Note(Pi(3, 4, 7)));
		PSM_CHECK(j.Note(Sh(1)));
		PSM_CHECK(!j.Note(Sh(3))); // seen
		PSM_CHECK(!j.Note(Pi(3, 4, 7)));
		PSM_EQ(j.Written(), uint64_t {4});
	}
	const auto r = Read(path);
	PSM_EQ(r.order.size(), size_t {4});
	PSM_CHECK(Guests(r) == (std::vector<uint64_t> {3, 4, 1}));
	PSM_CHECK(r.order[2].pipeline);
	PSM_CHECK(r.pipelines[0] == Pi(3, 4, 7));
	PSM_CHECK(r.shaders[1] == Sh(4, 2));
	PSM_EQ(r.duplicates, uint64_t {0});
	PSM_EQ(r.damaged_bytes, uint64_t {0});
}

PSM_TEST(the_next_session_adds_only_what_is_new) {
	const auto path = Dir("sessions") / "psm.journal";
	for (int session = 0; session < 3; session++) {
		Journal j;
		Records known;
		PSM_CHECK(j.Open(path, &known));
		PSM_EQ(known.shaders.size(), static_cast<size_t>(session == 0 ? 0 : session + 1));
		(void)j.Note(Sh(100));
		(void)j.Note(Sh(101 + static_cast<uint64_t>(session)));
	}
	const auto r = Read(path);
	PSM_CHECK(Guests(r) == (std::vector<uint64_t> {100, 101, 102, 103}));
	PSM_EQ(r.duplicates, uint64_t {0});
}

PSM_TEST(kill_9_loses_nothing) {
	const auto path   = Dir("kill") / "psm.journal";
	const int  status = InChild([&] {
        Journal j;
        (void)j.Open(path);
        for (uint64_t i = 1; i <= 500; i++) {
            (void)j.Note(Sh(i));
        }
        kill(getpid(), SIGKILL);
    });
	PSM_CHECK(WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL);
	const auto r = Read(path);
	PSM_EQ(r.shaders.size(), size_t {500});
	PSM_EQ(r.damaged_bytes, uint64_t {0});
}

// The GPU watchdog ends the app with _exit: no destructor, no atexit.
PSM_TEST(the_watchdogs_exit_loses_nothing) {
	const auto path   = Dir("exit") / "psm.journal";
	const int  status = InChild([&] {
        auto* j = new Journal;
        (void)j->Open(path);
        for (uint64_t i = 1; i <= 50; i++) {
            (void)j->Note(Pi(i, i, 5));
        }
        _exit(87);
    });
	PSM_CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 87);
	PSM_EQ(Read(path).pipelines.size(), size_t {50});
}

// A record cut short at any byte costs that record alone, and the next session appends behind it.
PSM_TEST(a_torn_write_costs_one_record) {
	const auto dir = Dir("torn");
	const auto whole = [&] {
		Journal j;
		(void)j.Open(dir / "whole");
		(void)j.Note(Sh(1));
		(void)j.Note(Sh(2));
		(void)j.Note(Pi(1, 2, 9));
		j.Close();
		return Bytes(dir / "whole");
	}();
	const auto last = EncodeRecord(Pi(1, 2, 9)).size();
	for (size_t cut = 1; cut < last; cut++) {
		const auto path = dir / ("cut" + std::to_string(cut));
		Write(path, {whole.begin(), whole.end() - static_cast<std::ptrdiff_t>(cut)});
		auto r = Read(path);
		PSM_EQ(r.shaders.size(), size_t {2});
		PSM_EQ(r.pipelines.size(), size_t {0});
		PSM_CHECK(r.torn_tail);
		{
			Journal j;
			PSM_CHECK(j.Open(path));
			PSM_CHECK(j.Note(Pi(1, 2, 9))); // again: it was not kept
			PSM_CHECK(j.Note(Sh(3)));
		}
		r = Read(path);
		PSM_EQ(r.shaders.size(), size_t {3});
		PSM_EQ(r.pipelines.size(), size_t {1});
		PSM_CHECK(!r.torn_tail);
	}
}

PSM_TEST(a_damaged_byte_costs_one_record) {
	const auto dir  = Dir("flip");
	const auto path = dir / "psm.journal";
	{
		Journal j;
		(void)j.Open(path);
		for (uint64_t i = 1; i <= 4; i++) (void)j.Note(Sh(i));
	}
	const auto good = Bytes(path);
	for (size_t at = 0; at < good.size(); at++) {
		auto bad = good;
		bad[at] ^= 0x41u;
		Records r;
		DecodeRecords(bad, r);
		PSM_EQ(r.shaders.size(), size_t {3});
		PSM_CHECK(r.damaged_bytes != 0);
		for (const auto& s: r.shaders) { // no made-up record
			PSM_CHECK(s.guest >= 1 && s.guest <= 4 && s.program == s.guest * 10);
		}
	}
}

PSM_TEST(garbage_is_no_journal) {
	std::vector<uint8_t> noise(100000);
	uint32_t             x = 12345;
	for (auto& b: noise) {
		x = x * 1664525u + 1013904223u;
		b = static_cast<uint8_t>(x >> 24u);
	}
	Records r;
	DecodeRecords(noise, r);
	PSM_EQ(r.order.size(), size_t {0});
	PSM_EQ(r.damaged_bytes, uint64_t {100000});
	// A huge size field reads nothing out of bounds.
	auto bytes = EncodeRecord(Sh(1));
	bytes[8] = bytes[9] = bytes[10] = bytes[11] = 0xff;
	Records s;
	DecodeRecords(bytes, s);
	PSM_EQ(s.order.size(), size_t {0});
	Records e;
	DecodeRecords({}, e);
	PSM_EQ(e.order.size(), size_t {0});
	PSM_CHECK(!ReadRecords(Dir("none") / "absent", e));
}

// A record type of a later version is stepped over.
PSM_TEST(unknown_records_are_skipped) {
	auto bytes = EncodeRecord(Sh(1));
	auto other = EncodeLevel("x"); // its type made unknown, its checksum with it
	{
		Records probe;
		DecodeRecords(other, probe);
		PSM_EQ(probe.records, uint64_t {1});
	}
	other[4] = 200;
	const auto more = EncodeRecord(Sh(2));
	bytes.insert(bytes.end(), other.begin(), other.end());
	bytes.insert(bytes.end(), more.begin(), more.end());
	Records r;
	DecodeRecords(bytes, r);
	PSM_CHECK(Guests(r) == (std::vector<uint64_t> {1, 2}));
}

PSM_TEST(duplicates_in_a_file_count_once) {
	std::vector<uint8_t> bytes;
	for (int i = 0; i < 3; i++) {
		for (const auto& b: {EncodeRecord(Sh(1)), EncodeRecord(Pi(1, 0, 2))}) bytes.insert(bytes.end(), b.begin(), b.end());
	}
	Records r;
	DecodeRecords(bytes, r);
	PSM_EQ(r.order.size(), size_t {2});
	PSM_EQ(r.duplicates, uint64_t {4});
}

// Two processes on one journal (a prepare while the game runs): every record whole.
PSM_TEST(two_writers_do_not_mix_records) {
	const auto path = Dir("two") / "psm.journal";
	pid_t      pids[4];
	for (int p = 0; p < 4; p++) {
		pids[p] = fork();
		if (pids[p] == 0) {
			Journal j;
			(void)j.Open(path);
			for (uint64_t i = 0; i < 200; i++) (void)j.Note(Pi(static_cast<uint64_t>(p) * 1000 + i + 1, 1, 4));
			_exit(0);
		}
	}
	for (const auto pid: pids) waitpid(pid, nullptr, 0);
	const auto r = Read(path);
	PSM_EQ(r.pipelines.size(), size_t {800});
	PSM_EQ(r.damaged_bytes, uint64_t {0});
}

PSM_TEST(threads_note_each_record_once) {
	const auto            path = Dir("threads") / "psm.journal";
	std::atomic<uint32_t> added {0};
	{
		Journal j;
		(void)j.Open(path);
		std::vector<std::thread> threads;
		for (int t = 0; t < 8; t++) {
			threads.emplace_back([&] {
				for (uint64_t i = 1; i <= 100; i++) added += j.Note(Sh(i)) ? 1 : 0;
			});
		}
		for (auto& t: threads) t.join();
	}
	PSM_EQ(added.load(), 100u);
	PSM_EQ(Read(path).shaders.size(), size_t {100});
}

PSM_TEST(levels_and_use_counts) {
	const auto path = Dir("levels") / "psm.journal";
	for (int session = 0; session < 2; session++) {
		Journal j;
		(void)j.Open(path);
		(void)j.Note(Sh(1)); // before any level
		j.SetLevel("hub");
		(void)j.Note(Sh(2));
		j.SetLevel("sky");
		(void)j.Note(Pi(1, 2, 3));
		j.Use(Pi(1, 2, 3).Key(), 10);
		j.Use(Pi(1, 2, 3).Key());
	}
	const auto r = Read(path);
	PSM_CHECK(r.usage.at(Sh(2).Key()).levels == std::vector<std::string> {"hub"});
	PSM_CHECK(r.usage.at(Pi(1, 2, 3).Key()).levels == std::vector<std::string> {"sky"});
	PSM_EQ(r.usage.at(Pi(1, 2, 3).Key()).uses, uint64_t {22});
	PSM_CHECK(!r.usage.contains(Sh(1).Key()));
}

PSM_TEST(a_journal_that_cannot_be_written_is_off) {
	Journal j;
	PSM_CHECK(!j.Open("/dev/null/no/psm.journal"));
	PSM_CHECK(j.Note(Sh(1)));
	PSM_CHECK(!j.Note(Sh(1)));
	PSM_EQ(j.Written(), uint64_t {0});
	j.Sync();
	j.Close();
}

// --- merging ---

PSM_TEST(merging_keeps_everything_once) {
	Records a, b;
	for (const uint64_t n: {1, 2, 3}) a.Add(Sh(n));
	for (const uint64_t n: {3, 4, 1}) b.Add(Sh(n));
	a.Add(Pi(1, 0, 1));
	b.Add(Pi(1, 0, 1));
	b.Add(Pi(3, 0, 2));
	const Records in[] {a, b};
	const auto    m = MergeRecords(in);
	PSM_EQ(m.shaders.size(), size_t {4});
	PSM_EQ(m.pipelines.size(), size_t {2});
	PSM_EQ(m.order.size(), size_t {6});
}

PSM_TEST(merging_orders_by_the_earliest_use) {
	Records a, b;
	for (const uint64_t n: {1, 2, 3, 4}) a.Add(Sh(n));
	for (const uint64_t n: {4, 5}) b.Add(Sh(n)); // 4 is needed first on the other machine
	const Records in[] {a, b};
	PSM_CHECK(Guests(MergeRecords(in)) == (std::vector<uint64_t> {1, 4, 2, 5, 3}));
}

PSM_TEST(merging_the_same_journal_again_changes_nothing) {
	Records a, b;
	for (uint64_t n = 1; n < 20; n++) a.Add(Sh(n * 7 % 31 + 1));
	for (uint64_t n = 1; n < 20; n++) b.Add(Sh(n * 5 % 31 + 1));
	const Records once[] {a, b};
	const Records twice[] {a, b, a, b};
	PSM_CHECK(Guests(MergeRecords(once)) == Guests(MergeRecords(twice)));
	const Records single[] {a};
	PSM_CHECK(Guests(MergeRecords(single)) == Guests(a));
}

PSM_TEST(merging_puts_shaders_before_their_pipelines) {
	Records a, b;
	a.Add(Sh(1));
	a.Add(Sh(2, 2));
	a.Add(Pi(1, 2, 1));
	for (uint64_t n = 50; n < 60; n++) b.Add(Sh(n));
	b.Add(Sh(2, 2));
	b.Add(Sh(1));
	b.Add(Pi(1, 2, 1));
	for (const auto& inputs: {std::vector<Records> {a, b}, std::vector<Records> {b, a}}) {
		const auto m = MergeRecords(inputs);
		size_t     at_pipeline = 0, at_shader = 0;
		for (size_t i = 0; i < m.order.size(); i++) {
			if (m.order[i].pipeline) at_pipeline = i;
			else if (m.shaders[m.order[i].index].guest <= 2) at_shader = std::max(at_shader, i);
		}
		PSM_CHECK(at_shader < at_pipeline);
	}
}

PSM_TEST(merged_use_counts_add_up) {
	Records a, b;
	a.Add(Sh(1));
	b.Add(Sh(1));
	a.usage[Sh(1).Key()] = {3, {"hub"}};
	b.usage[Sh(1).Key()] = {4, {"hub", "sky"}};
	const Records in[] {a, b};
	const auto    m = MergeRecords(in);
	PSM_EQ(m.usage.at(Sh(1).Key()).uses, uint64_t {7});
	PSM_CHECK(m.usage.at(Sh(1).Key()).levels == (std::vector<std::string> {"hub", "sky"}));
}

PSM_TEST(a_written_list_reads_back_the_same) {
	Records a;
	a.Add(Sh(1));
	a.Add(Sh(2, 2));
	a.Add(Pi(1, 2, 1));
	a.usage[Sh(2, 2).Key()] = {5, {"hub"}};
	const auto path = Dir("list") / "psm.list";
	PSM_CHECK(WriteRecords(path, a));
	const auto r = Read(path);
	PSM_CHECK(r.shaders == a.shaders);
	PSM_CHECK(r.pipelines == a.pipelines);
	PSM_EQ(r.usage.at(Sh(2, 2).Key()).uses, uint64_t {5});
	PSM_CHECK(r.usage.at(Sh(2, 2).Key()).levels == std::vector<std::string> {"hub"});
	const auto first = Bytes(path);
	PSM_CHECK(WriteRecords(path, r));
	PSM_CHECK(Bytes(path) == first); // equal records, equal file
}

// --- the order to build in ---

PSM_TEST(build_order_big_shaders_first_then_pipelines) {
	Records r;
	for (uint64_t n = 1; n <= 4; n++) r.Add(Sh(n));
	r.Add(Pi(1, 0, 1));
	r.Add(Pi(2, 0, 1));
	const auto order = PrepareOrder(r, [](const ShaderRecord& s) { return s.guest == 3 ? 1000 : s.guest; });
	PSM_EQ(order.size(), size_t {6});
	PSM_CHECK(!order[0].pipeline && r.shaders[order[0].index].guest == 3);
	PSM_CHECK(!order[1].pipeline && r.shaders[order[1].index].guest == 4);
	PSM_CHECK(order[4].pipeline && order[4].index == 0);
	PSM_CHECK(order[5].pipeline && order[5].index == 1);
}

PSM_TEST(build_order_keeps_to_first_use_windows) {
	Records r;
	for (uint64_t n = 1; n <= 8; n++) r.Add(Sh(n));
	const auto order = PrepareOrder(r, [](const ShaderRecord& s) { return s.guest; }, 4);
	std::vector<uint64_t> guests;
	for (const auto& i: order) guests.push_back(r.shaders[i.index].guest);
	PSM_CHECK(guests == (std::vector<uint64_t> {4, 3, 2, 1, 8, 7, 6, 5})); // the second window's big ones do not overtake
}

PSM_TEST(the_first_scene_and_what_it_uses) {
	Records r;
	for (uint64_t n = 1; n <= 3; n++) r.Add(Sh(n));
	r.Add(Pi(1, 0, 1));
	PSM_CHECK(FirstScene(r).empty() && UsedIn(r, r.order[0], "")); // nobody named one
	r.usage[Sh(2).Key()].levels        = {"menu", "island"};
	r.usage[Sh(3).Key()].levels        = {"island"};
	r.usage[Pi(1, 0, 1).Key()].levels  = {"menu"};
	r.usage[Sh(1).Key()].uses          = 5; // (counted, but not where)
	PSM_CHECK(FirstScene(r) == "menu");
	PSM_CHECK(UsedIn(r, r.order[0], "menu") && UsedIn(r, r.order[1], "menu") && UsedIn(r, r.order[3], "menu"));
	PSM_CHECK(!UsedIn(r, r.order[2], "menu") && UsedIn(r, r.order[2], "island") && UsedIn(r, r.order[1], "island"));
	PSM_CHECK(FirstScene(Records {}).empty());
}

PSM_TEST(build_order_leaves_out_pipelines_without_shaders) {
	Records r;
	r.Add(Sh(1));
	r.Add(Pi(1, 9, 1)); // pixel shader 9 is unknown
	r.Add(Pi(8, 0, 1));
	r.Add(Pi(1, 0, 1));
	const auto order = PrepareOrder(r, {});
	PSM_EQ(order.size(), size_t {2});
	PSM_CHECK(order[1].pipeline && order[1].index == 2);
	PSM_CHECK(PrepareOrder(Records {}, {}).empty());
	PSM_EQ(PrepareOrder(r, {}, 0).size(), size_t {2}); // (a window of 0 is 1)
}

// --- the gate's line ---

PSM_TEST(the_counters_line_round_trips) {
	Counters c;
	c.shaders     = {10, 2, 1};
	c.pipelines   = {300, 4, 0};
	c.kernels     = {5, 6, 7};
	c.known       = 1234;
	c.prepared    = 1200;
	c.to_prepare  = 1230;
	c.prepare_ns  = 2500000000ull;
	c.reconverted = 3;
	c.verified    = 9;
	c.skipped_draws = 17;
	c.wait_ns     = 4500000;
	c.preparing   = true;
	Counters back;
	PSM_CHECK(ParseCounters("12:00 [psm] " + FormatCounters(c), back));
	PSM_EQ(back.shaders.store, uint64_t {10});
	PSM_EQ(back.shaders.live, uint64_t {2});
	PSM_EQ(back.pipelines.live, uint64_t {4});
	PSM_EQ(back.kernels.failed, uint64_t {7});
	PSM_EQ(back.prepared, uint64_t {1200});
	PSM_EQ(back.to_prepare, uint64_t {1230});
	PSM_EQ(back.prepare_ns, c.prepare_ns);
	PSM_EQ(back.verified, uint64_t {9});
	PSM_EQ(back.skipped_draws, uint64_t {17});
	PSM_EQ(back.wait_ns, c.wait_ns);
	PSM_CHECK(back.preparing);
	PSM_CHECK(!ParseCounters("[psm] perf: fps=60", back));
	PSM_CHECK(!ParseCounters("cache: shaders store=1 live=", back));
}

// What the gate reads: 0 in each line, however much was built before.
PSM_TEST(live_builds_are_counted_between_two_lines) {
	Counters before, now;
	before.shaders   = {.store = 5, .live = 2, .failed = 1};
	before.pipelines = {.store = 9, .live = 20, .failed = 0};
	now              = before;
	uint64_t built   = 9;
	PSM_CHECK(ParseLive("[psm] " + FormatLive(before, now), built));
	PSM_EQ(built, uint64_t {0});
	now.pipelines.live += 3;
	now.kernels.live += 1;
	now.shaders.store += 4; // (were there already)
	now.preparing   = true;
	const auto text = FormatLive(before, now);
	PSM_CHECK(ParseLive(text, built));
	PSM_EQ(built, uint64_t {4});
	PSM_CHECK(text.find("26 since the start") != std::string::npos && text.find("still being built") != std::string::npos);
	PSM_CHECK(!ParseLive("[psm] perf: fps=60", built));
}

// ps5audit 2026-12-20: the recompiler's translations for draws and dispatches are in the line too, apart from the builds (a gate
// that reads only the builds judges as before), the window's in the brackets and the session's after "since the start".
PSM_TEST(live_translations_are_in_the_line_apart_from_the_builds) {
	Counters before, now;
	before.translations = 7;
	now                 = before;
	now.translations += 3;
	now.kernels.live += 1;
	const auto text = FormatLive(before, now);
	uint64_t   built = 0, window = 0, session = 0;
	PSM_CHECK(ParseLive("[psm] " + text, built));
	PSM_EQ(built, uint64_t {1}); // the translations are no builds
	PSM_CHECK(ParseLiveTranslations("[psm] " + text, window, session));
	PSM_EQ(window, uint64_t {3});
	PSM_EQ(session, uint64_t {10});
	PSM_CHECK(text.find("kernels 1 translations 3), 1 since the start (translations 10)") != std::string::npos);
	// the gate's pattern of the builds still matches: "<n> since the start" right after the brackets
	PSM_CHECK(text.find("), 1 since the start") != std::string::npos);
	// a line of an older library has none
	PSM_CHECK(!ParseLiveTranslations("[psm] live builds 10s: 0 (shaders 0 pipelines 0 kernels 0), 0 since the start", window, session));
	PSM_CHECK(!ParseLiveTranslations("[psm] perf: fps=60", window, session));
	now.preparing = true;
	PSM_CHECK(ParseLiveTranslations(FormatLive(before, now), window, session));
	PSM_CHECK(FormatLive(before, now).find("(translations 10), the list is still being built") != std::string::npos);
}

// What a built list was built into: a store with fewer files than then was pruned or deleted (the list is built again).
PSM_TEST(a_store_that_lost_files_since_the_list_was_built_is_noticed) {
	const StoreCounts then {.texts = 120, .shaders = 130};
	const auto        line = FormatStoreCounts(then);
	PSM_CHECK(line == "store texts=120 shaders=130");
	StoreCounts back;
	PSM_CHECK(ParseStoreCounts(line, back));
	PSM_CHECK(back == then);
	PSM_CHECK(!ParseStoreCounts("list 0123 os 26 device M4", back));
	PSM_CHECK(!ParseStoreCounts("store texts=1 shaders=2 more", back));
	std::string why;
	PSM_CHECK(!StoreShrank(line, then, &why));                          // the same
	PSM_CHECK(!StoreShrank(line, {.texts = 200, .shaders = 300}, &why)); // grown (other versions' entries stay)
	PSM_CHECK(StoreShrank(line, {.texts = 0, .shaders = 0}, &why));      // deleted
	PSM_CHECK(why.find("0 texts and 0 shader entries, 120 and 130") != std::string::npos);
	PSM_CHECK(StoreShrank(line, {.texts = 119, .shaders = 130}, nullptr)); // one text pruned
	PSM_CHECK(StoreShrank(line, {.texts = 120, .shaders = 1}, nullptr));
	PSM_CHECK(!StoreShrank("", {}, nullptr)); // a marker of an older library: nothing to compare
	// The store's own count: its files, not temporaries or other folders.
	const auto dir = Dir("count");
	Store      store;
	PSM_CHECK(store.Open(dir / "store"));
	PSM_CHECK(store.Count() == StoreCounts {});
	PSM_CHECK(store.PutText(HashText("kernel void a() {}"), "kernel void a() {}"));
	PSM_CHECK(store.PutText(HashText("kernel void b() {}"), "kernel void b() {}"));
	PSM_CHECK(store.Put(5, 6, StoredShader {1, HashText("kernel void a() {}"), {}}));
	Write(dir / "store" / "text" / "x.msl.tmp1.2", {1, 2});
	Write(dir / "store" / "metallib" / "y.metallib", {1});
	PSM_CHECK((store.Count() == StoreCounts {.texts = 2, .shaders = 1}));
	fs::remove_all(dir / "store" / "text");
	PSM_CHECK((store.Count() == StoreCounts {.texts = 0, .shaders = 1}));
	PSM_CHECK(StoreShrank(FormatStoreCounts({2, 1}), store.Count(), nullptr));
}

// --- the store ---

PSM_TEST(store_keeps_texts_by_content) {
	Store s;
	PSM_CHECK(!s.Text(HashText("x")).has_value()); // not open
	PSM_CHECK(s.Open(Dir("store1")));
	const std::string text = "kernel void main0() {}";
	const auto        hash = HashText(text);
	PSM_CHECK(!s.Text(hash).has_value());
	PSM_CHECK(s.PutText(hash, text));
	PSM_CHECK(s.PutText(hash, text));
	PSM_CHECK(s.Text(hash).value_or("") == text);
	PSM_EQ(s.TextBytes(hash), uint64_t {text.size()});
	PSM_CHECK(!(HashText(text + " ") == hash));
	PSM_CHECK(!s.PutText(HashText(""), ""));
	PSM_CHECK(!s.Text({}).has_value());
}

PSM_TEST(store_entries_are_per_converter_version) {
	Store s;
	PSM_CHECK(s.Open(Dir("store2")));
	const StoredShader v1 {100, HashText("one"), {1, 2, 3}}, v2 {100, HashText("two"), {4}};
	PSM_CHECK(s.Put(7, 1, v1));
	PSM_CHECK(!s.Find(7, 2).has_value()); // a new converter version: converted again...
	PSM_CHECK(s.Put(7, 2, v2));
	PSM_CHECK(s.Find(7, 2)->text == v2.text);
	PSM_CHECK(s.Find(7, 1)->text == v1.text); // ...and the old one's entry stays
	PSM_CHECK(s.Find(7, 1)->reflection == v1.reflection);
	PSM_CHECK(!s.Find(8, 1).has_value());
	// ...but a text that came out the same is the same file: no new library.
	PSM_CHECK(s.PutText(HashText("same"), "same"));
	PSM_CHECK(s.Put(9, 1, {1, HashText("same"), {}}));
	PSM_CHECK(s.Put(9, 2, {2, HashText("same"), {}}));
	size_t files = 0;
	for (const auto& f: fs::directory_iterator(Dir("store2") / "text")) files += f.is_regular_file() ? 1 : 0;
	PSM_EQ(files, size_t {1});
}

// wolvperf12: other recompiler words (KYTY_CFG_*) make other SPIR-V for the same record. Their entries are their own, the
// prepare (any SPIR-V) never takes the other words' text, and an entry from before the identity was keyed is taken only for
// the very SPIR-V it was made from.
PSM_TEST(store_entries_are_per_recompiler_identity) {
	Store s;
	PSM_CHECK(s.Open(Dir("store_codegen")));
	const uint64_t     key = 7, abi = 3, plain = 0x1111, cfg = 0x2222;
	const StoredShader old_text {100, HashText("dispatcher"), {1}}, cfg_text {200, HashText("structured"), {2}};
	PSM_CHECK(CodegenAbi(abi, 0) == abi);
	PSM_CHECK(CodegenAbi(abi, plain) != abi);
	PSM_CHECK(CodegenAbi(abi, plain) != CodegenAbi(abi, cfg));
	PSM_CHECK(s.Put(key, abi, old_text)); // made before the identity was in the key
	// Off (codegen 0): as before.
	PSM_CHECK(FindForCodegen(s, key, abi, 0, 0).has_value());
	PSM_CHECK(!FindForCodegen(s, key, abi, 0, 200).has_value());
	// The prepare of a run with other words asks for any SPIR-V: the old entry is not its text.
	PSM_CHECK(!FindForCodegen(s, key, abi, cfg, 0).has_value());
	// The game's own translation names its SPIR-V: the old entry only when it is that SPIR-V.
	PSM_CHECK(!FindForCodegen(s, key, abi, cfg, 200).has_value());
	const auto same = FindForCodegen(s, key, abi, plain, 100);
	PSM_CHECK(same.has_value() && same->legacy && same->shader.text == old_text.text);
	// Written under the identity: the next prepare finds it, and the other words' entry stays apart.
	PSM_CHECK(s.Put(key, CodegenAbi(abi, plain), same->shader));
	PSM_CHECK(s.Put(key, CodegenAbi(abi, cfg), cfg_text));
	const auto a = FindForCodegen(s, key, abi, plain, 0), b = FindForCodegen(s, key, abi, cfg, 0);
	PSM_CHECK(a.has_value() && !a->legacy && a->shader.spirv == 100);
	PSM_CHECK(b.has_value() && !b->legacy && b->shader.spirv == 200 && b->shader.text == cfg_text.text);
	// A tagged entry of other SPIR-V (a recompiler build that changed without a version bump) is no match either.
	PSM_CHECK(!FindForCodegen(s, key, abi, cfg, 300).has_value());
	PSM_CHECK(!FindForCodegen(s, 8, abi, cfg, 0).has_value());
}

// The store's base identity: the program cache file's beside it (the runs that filled the store), kept once written; that
// identity keeps the old key, every other one gets its own (wolvperf12).
PSM_TEST(the_store_base_identity_comes_from_the_program_cache_file) {
	const auto dir = Dir("store_base");
	// A program cache header as programDiskCache.cpp writes it.
	const std::string identity = "KytyCodegenFingerprint/1 control words";
	std::vector<uint8_t> file = {'K', 'Y', 'P', 'R', 'O', 'G', 'C', '1', 1, 0, 0, 0, 0, 0, 0, 0};
	const uint64_t       size = identity.size();
	file.insert(file.end(), reinterpret_cast<const uint8_t*>(&size), reinterpret_cast<const uint8_t*>(&size) + 8);
	file.insert(file.end(), identity.begin(), identity.end());
	file.insert(file.end(), 8, 0); // (checksum: not read here)
	Write(dir / "psm.programs.bin", file);
	const auto control = ProgramsFileIdentity(dir / "psm.programs.bin");
	PSM_CHECK(control.has_value() && *control != 0);
	PSM_CHECK(!ProgramsFileIdentity(dir / "none.bin").has_value());
	Write(dir / "bad.bin", {'X', 'Y'});
	PSM_CHECK(!ProgramsFileIdentity(dir / "bad.bin").has_value());
	// A CFG arm opens a clone of the control's store first: the base is the control's, so the arm's entries are its own.
	const uint64_t cfg = *control ^ 0x55;
	const auto     base = StoreBaseCodegen(dir / "store", cfg, control);
	PSM_CHECK(base == *control);
	PSM_CHECK(KeyCodegen(base, cfg) == cfg);
	PSM_CHECK(KeyCodegen(base, *control) == 0); // the control keeps the old key: nothing to redo
	// Written once: later runs (whatever the program cache file says then) keep it.
	PSM_CHECK(StoreBaseCodegen(dir / "store", *control, cfg) == *control);
	// No program cache file: this run's identity.
	PSM_CHECK(StoreBaseCodegen(dir / "store2", 77, std::nullopt) == 77);
}

PSM_TEST(damaged_store_entries_read_as_absent) {
	const auto dir = Dir("store3");
	Store      s;
	PSM_CHECK(s.Open(dir));
	const std::string text = "fragment void main0() {}";
	const StoredShader e {5, HashText(text), {1, 2, 3, 4}};
	PSM_CHECK(s.Put(1, 1, e));
	PSM_CHECK(s.PutText(e.text, text));
	fs::path entry, msl;
	for (const auto& f: fs::directory_iterator(dir / "shaders")) entry = f.path();
	for (const auto& f: fs::directory_iterator(dir / "text")) msl = f.path();
	const auto good = Bytes(entry);
	for (size_t at = 0; at < good.size(); at++) {
		auto bad = good;
		bad[at] ^= 1u;
		Write(entry, bad);
		PSM_CHECK(!s.Find(1, 1).has_value());
	}
	for (size_t n = 0; n < good.size(); n++) {
		Write(entry, {good.begin(), good.begin() + static_cast<std::ptrdiff_t>(n)});
		PSM_CHECK(!s.Find(1, 1).has_value());
	}
	Write(entry, good);
	PSM_CHECK(s.Find(1, 1).has_value());
	auto bad_text = Bytes(msl);
	bad_text[3] ^= 1u;
	Write(msl, bad_text);
	PSM_CHECK(!s.Text(e.text).has_value());
	PSM_CHECK(s.PutText(e.text, text)); // written again
	PSM_CHECK(s.Text(e.text).value_or("") == text);
	// An entry under another key's name is not that key's.
	fs::copy_file(entry, dir / "shaders" / (std::string("0000000000000002") + "-0000000000000001.psr"));
	PSM_CHECK(!s.Find(2, 1).has_value());
}

PSM_TEST(store_leaves_no_temporary_files) {
	const auto dir = Dir("store4");
	Store      s;
	PSM_CHECK(s.Open(dir));
	std::vector<std::thread> threads;
	for (int t = 0; t < 4; t++) {
		threads.emplace_back([&] {
			for (uint64_t i = 0; i < 25; i++) {
				const auto text = "text " + std::to_string(i);
				(void)s.PutText(HashText(text), text);
				(void)s.Put(i, 1, {i, HashText(text), {}});
			}
		});
	}
	for (auto& t: threads) t.join();
	size_t files = 0;
	for (const auto& f: fs::recursive_directory_iterator(dir)) {
		if (f.is_regular_file()) {
			files++;
			PSM_CHECK(f.path().filename().string().find(".tmp") == std::string::npos);
		}
	}
	PSM_EQ(files, size_t {50});
	for (uint64_t i = 0; i < 25; i++) PSM_CHECK(s.Find(i, 1).has_value());
}

PSM_TEST(a_prebuilt_library_is_found_for_its_compiler_only) {
	const auto dir = Dir("store5");
	Store      s;
	PSM_CHECK(s.Open(dir));
	const auto hash = HashText("lib");
	PSM_CHECK(s.Metallib(hash, "m1-os27.2").empty());
	Write(dir / "metallib" / (hash.Hex() + "-m1-os27.2.metallib"), {1});
	PSM_CHECK(!s.Metallib(hash, "m1-os27.2").empty());
	PSM_CHECK(s.Metallib(hash, "m1-os27.3").empty());
	PSM_CHECK(s.Metallib(hash, "m2-os27.2").empty());
}

PSM_TEST_MAIN()

// --- how much of a list the first draw waits for (HoldsList) ---

PSM_TEST(a_list_this_mac_has_not_built_holds_the_first_draw) {
	const Records none;
	PSM_CHECK(HoldsList(false, false, false, none));
	PSM_CHECK(HoldsList(false, false, true, none));
}

PSM_TEST(a_prepare_run_always_holds) {
	Records named;
	named.Add(Sh(1));
	named.usage[Sh(1).Key()].levels = {"title"};
	PSM_CHECK(HoldsList(true, true, false, named));
	PSM_CHECK(HoldsList(true, true, true, named));
}

PSM_TEST(a_built_list_does_not_hold_without_the_warm_word) {
	Records young; // what a prepare run leaves: a few records, no scene
	for (const uint64_t n: {1, 2, 3}) young.Add(Sh(n));
	young.Add(Pi(1, 2, 7));
	PSM_CHECK(!HoldsList(true, false, false, young)); // negative control: the old rule
}

PSM_TEST(the_first_session_after_a_prepare_holds_with_the_warm_word) {
	Records young;
	for (const uint64_t n: {1, 2, 3}) young.Add(Sh(n));
	young.Add(Pi(1, 2, 7));
	PSM_CHECK(HoldsList(true, false, true, young));
	PSM_CHECK(HoldsList(true, false, true, Records {})); // an empty journal too
}

PSM_TEST(a_journal_that_names_a_scene_does_not_hold_a_built_list) {
	Records played;
	for (const uint64_t n: {1, 2, 3}) played.Add(Sh(n));
	played.Add(Pi(1, 2, 7));
	played.usage[Pi(1, 2, 7).Key()].levels = {"ps_logo"};
	PSM_CHECK(!HoldsList(true, false, true, played)); // its own records hold the start (WaitPrepared)
	PSM_CHECK(HoldsList(false, false, true, played)); // but not a list this Mac has not built
}
