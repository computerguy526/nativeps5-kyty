// psm-src: src/graphics/psm/psm_cache_code.cpp
// psm-src: src/graphics/host_gpu/renderer/pipeline/pipelineList.cpp
// psm-src: src/graphics/host_gpu/renderer/pipeline/pipelineCodeStore.cpp
// psm-flags: -DXXH_INLINE_ALL -Wno-invalid-offsetof /opt/homebrew/lib/libzstd.a
// A list's code from the game's packed shader library, on a player's first start (psm_cache_code.h): who waits for
// whom. The library and its decoder are made up; reading it is tests/Ue5CodeWarmTests.cpp's.

#include "graphics/psm/psm_cache_code.h"

#include "graphics/host_gpu/renderer/pipeline/pipelineCodeStore.h"
#include "graphics/host_gpu/renderer/pipeline/ue5CodeWarm.h"
#include "psm_test.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <unistd.h>

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm::Cache;
namespace Warm = Ue5CodeWarm;

namespace {

constexpr std::array<uint32_t, 3> Sizes = {96, 64, 48};

std::atomic<int> g_read {0}; // how often the library was read

// One pixel shader's code, as a library's group holds it (ue5Group.h), and the list that names it.
std::vector<uint8_t> Code() {
	std::vector<uint8_t> code(72);
	for (size_t i = 0; i < code.size(); i++) code[i] = static_cast<uint8_t>(i * 7 + 0x81);
	return code;
}
std::vector<uint8_t> Group() {
	const auto           code = Code();
	std::vector<uint8_t> g(24 + 0x100 + code.size() + 48, 0);
	std::fill(g.begin(), g.begin() + 24, uint8_t {0x90});
	const auto    put    = [&](size_t at, uint32_t value) { std::memcpy(g.data() + at, &value, 4); };
	const uint8_t mark[] = {'1', '2', '3', '4', 0x18, 0, 0, 0};
	std::memcpy(g.data() + 24, mark, 8);
	put(24 - 0x14, 0x100);
	put(24 - 0x0c, static_cast<uint32_t>(code.size()));
	put(24 + 0x44, static_cast<uint32_t>(code.size()));
	std::memcpy(g.data() + 24 + 0x100, code.data(), code.size());
	return g;
}
PipelineList::File List() {
	const auto         code = Code();
	PipelineList::File f;
	f.info.title_id    = "PPSA00000";
	f.info.app_version = "01.000.000";
	f.files            = {PipelineList::RuntimeFileName};
	PipelineList::Shader s;
	s.file           = static_cast<PipelineList::CodeFile>(1);
	s.code_size      = static_cast<uint32_t>(code.size() / 4);
	s.code_hash_low  = PipelineList::CodeHash(code).low;
	s.code_hash_high = PipelineList::CodeHash(code).high;
	s.prefix_hash    = PipelineList::CodePrefixHash(code);
	s.stage          = 4;
	s.kind           = ShaderJournal::Kind::Pixel;
	s.hash           = XXH3_64bits(code.data(), code.size());
	s.wave_size      = 32;
	s.input_info.assign(Sizes[1], 0);
	f.shaders.push_back(s);
	f.permutations.push_back({0, 0, {1}});
	return f;
}

// A runtime that can read such a library, and an empty store.
std::string Start(const char* name) {
	const auto path = (std::filesystem::temp_directory_path() / ("psm-code-" + std::to_string(getpid()) + "-" + name)).string();
	uint8_t    bytes[64];
	for (int i = 0; i < 64; i++) bytes[i] = static_cast<uint8_t>(i * 3 + 1);
	char fp[17];
	std::snprintf(fp, sizeof(fp), "%016llx", static_cast<unsigned long long>(Warm::Fnv1a64({bytes, 64})));
	setenv("KYTY_PIPELINE_LIST_CODE_STORE", path.c_str(), 1);
	setenv("KYTY_UE5_DECODER", "0x1000", 1);
	setenv("KYTY_UE5_DECODER_FP", fp, 1);
	setenv("KYTY_UE5_DECODER_ABI", "oodlelz14", 1);
	Warm::SetGuestReader([](uint64_t, std::span<uint8_t> out) {
		for (size_t i = 0; i < out.size(); i++) out[i] = static_cast<uint8_t>(i * 3 + 1);
		return true;
	});
	Warm::SetHostExtract([](uint64_t, uint32_t, const Warm::GroupFn& group, const Warm::ProgressFn& progress, const std::vector<Warm::GroupRange>&) {
		g_read++;
		const auto            bytes_of = Group();
		const uint32_t        frequency[] {0x14};
		Warm::GroupView       view;
		view.shader_count = 1;
		view.frequencies  = frequency;
		view.bytes        = bytes_of;
		(void)group(view);
		progress(1, 1);
		Warm::HostResult r;
		r.groups_total = r.decoded = 1;
		return r;
	});
	g_read = 0;
	return path;
}

size_t Count(const std::string& path) {
	PipelineCodeStore store;
	return store.OpenReadOnly(path) ? store.Count() : 0;
}

bool Fetch(std::function<bool()> stopped = [] { return false; }) {
	return FetchListCode(List(), Sizes, [](PipelineList::CodeFile, uint64_t, std::span<uint8_t>) { return false; }, stopped);
}

double Seconds(std::chrono::steady_clock::time_point since) {
	return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
}

} // namespace

PSM_TEST(without_a_list_the_game_starts_at_once) {
	const auto begin = std::chrono::steady_clock::now();
	GuestReady(false);
	GuestReady(true);
	PSM_CHECK(Seconds(begin) < 1.0 && g_read == 0);
	PSM_CHECK(!Fetch()); // (nobody said that a list would come)
}

// The list is read first: it waits for the game to be loaded, and the game's start for the library.
PSM_TEST(a_first_start_reads_the_library) {
	const auto path = Start("first");
	ExpectListCode();
	std::atomic<bool> got {false};
	std::thread       loader([&] { got = Fetch(); });
	std::this_thread::sleep_for(std::chrono::milliseconds(200));
	PSM_CHECK(!got && Warm::DeferredPending());
	GuestReady(false);
	PSM_EQ(Count(path), size_t {1});
	loader.join();
	PSM_CHECK(got && !Warm::DeferredPending());
	PSM_EQ(g_read.load(), 1);
	// The next start has it.
	ExpectListCode();
	PSM_CHECK(!Fetch());
	const auto begin = std::chrono::steady_clock::now();
	GuestReady(false);
	PSM_CHECK(Seconds(begin) < 1.0);
	PSM_EQ(g_read.load(), 1);
}

// The game is loaded first: it waits for the list to say what it lacks.
PSM_TEST(a_loaded_game_waits_for_the_list) {
	const auto path = Start("loaded");
	ExpectListCode();
	std::atomic<bool> started {false};
	std::thread       game([&] {
        GuestReady(false);
        started = true;
    });
	std::this_thread::sleep_for(std::chrono::milliseconds(200));
	PSM_CHECK(!started);
	PSM_CHECK(Fetch());
	game.join();
	PSM_EQ(Count(path), size_t {1});
	// A list that cannot be read, or lacks nothing: the game goes on.
	ExpectListCode();
	started = false;
	std::thread again([&] {
		GuestReady(false);
		started = true;
	});
	std::this_thread::sleep_for(std::chrono::milliseconds(100));
	PSM_CHECK(!started);
	ListCodeDecided();
	again.join();
	PSM_CHECK(started);
}

// The game runs already (nobody said that it was loaded), or the preparing is given up: nothing is read.
PSM_TEST(a_game_that_was_never_ready) {
	const auto path = Start("never");
	ExpectListCode();
	std::atomic<bool> done {false};
	std::thread       loader([&] {
        (void)Fetch();
        done = true;
    });
	while (!Warm::DeferredPending()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
	std::this_thread::sleep_for(std::chrono::milliseconds(50));
	GuestReady(true);
	loader.join();
	PSM_CHECK(done && g_read == 0 && Count(path) == 0);
	(void)Start("stopped");
	ExpectListCode();
	PSM_CHECK(!Fetch([] { return true; }));
	PSM_CHECK(g_read == 0 && !Warm::DeferredPending());
	GuestReady(false); // late: at once
	PSM_EQ(g_read.load(), 0);
}

// Titles without such a library: no words, or a runtime that cannot read one.
PSM_TEST(titles_without_a_library) {
	(void)Start("none");
	unsetenv("KYTY_UE5_DECODER");
	ExpectListCode();
	const auto begin = std::chrono::steady_clock::now();
	GuestReady(false);
	PSM_CHECK(!Fetch() && Seconds(begin) < 1.0);
	(void)Start("none");
	Warm::SetHostExtract({});
	ExpectListCode();
	GuestReady(false);
	PSM_CHECK(!Fetch() && Seconds(begin) < 1.0 && g_read == 0);
}

PSM_TEST_MAIN()
