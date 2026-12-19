// dump_io.h: every dump/capture writer makes its folder first (mkdir -p) and says so when a file still can not be written.
// The bug: a missing KYTY_DUMP_DIR made fopen fail silently while the log still printed "present N ... mean" (a '=' capture was lost).
// CPU only, synthetic data, a private folder under $TMPDIR.

#include "graphics/dump_io.h"
#include "psm_test.h"

#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace Libs::Graphics;

namespace {

std::string Fresh(const char* tag) {
	const char* tmp = std::getenv("TMPDIR");
	std::string root = std::string(tmp != nullptr && tmp[0] != 0 ? tmp : "/tmp") + "/dump_io_test_" + std::to_string(::getpid()) + "_" + tag;
	std::string cmd = "rm -rf '" + root + "'";
	std::system(cmd.c_str());
	return root;
}

bool Exists(const std::string& p) {
	struct stat st {};
	return ::stat(p.c_str(), &st) == 0;
}

// What stderr gets while `fn` runs.
template <class F> std::string Stderr(F fn) {
	std::fflush(stderr);
	char path[] = "/tmp/dump_io_err_XXXXXX";
	const int fd = ::mkstemp(path);
	const int saved = ::dup(2);
	::dup2(fd, 2);
	fn();
	std::fflush(stderr);
	::dup2(saved, 2);
	::close(saved);
	::close(fd);
	std::string text;
	if (auto* f = std::fopen(path, "r")) {
		char buf[512];
		size_t n;
		while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) text.append(buf, n);
		std::fclose(f);
	}
	::unlink(path);
	return text;
}

// What psm_device.mm / swapchain.cpp do: write the picture, print the success line only when it was written.
bool SaveLikeDevice(const std::string& file) {
	const uint8_t header[4] {'B', 'M', 0, 0}, pixels[8] {1, 2, 3, 4, 5, 6, 7, 8};
	if (DumpIo::WriteFile(file, {{header, sizeof(header)}, {pixels, sizeof(pixels)}})) {
		std::fprintf(stderr, "[kyty-dump] %s: present 1, 2x1, mean 4.50\n", file.c_str());
		return true;
	}
	return false;
}

} // namespace

PSM_TEST(missing_nested_dir_is_made_and_the_file_written) {
	const auto root = Fresh("nested");
	const auto file = root + "/a/b/c/p1_0_c0.bmp";
	PSM_CHECK(!Exists(root));
	const auto err = Stderr([&] { PSM_CHECK(SaveLikeDevice(file)); });
	PSM_CHECK(Exists(file));
	PSM_CHECK(err.find("present 1") != std::string::npos);
	PSM_CHECK(err.find("FAILED") == std::string::npos);
	struct stat st {};
	PSM_CHECK(::stat((root + "/a/b/c").c_str(), &st) == 0 && (st.st_mode & 0777) == 0755);
	// the size is header + pixels
	PSM_CHECK(::stat(file.c_str(), &st) == 0 && st.st_size == 12);
}

PSM_TEST(ensure_dir_is_idempotent_and_survives_trailing_slash_and_dot) {
	const auto root = Fresh("idem");
	PSM_CHECK(DumpIo::EnsureDir(root + "/x//"));
	PSM_CHECK(DumpIo::EnsureDir(root + "/x"));
	PSM_CHECK(DumpIo::EnsureDir("."));
	PSM_CHECK(DumpIo::EnsureDir(""));
	PSM_CHECK(Exists(root + "/x"));
}

PSM_TEST(a_folder_deleted_after_the_first_write_is_made_again) {
	const auto root = Fresh("gone");
	const auto file = root + "/d/f.bin";
	PSM_CHECK(DumpIo::WriteFile(file, "ab", 2));
	const std::string cmd = "rm -rf '" + root + "'";
	std::system(cmd.c_str());
	PSM_CHECK(DumpIo::WriteFile(file, "cd", 2)); // the cache said the folder exists; the retry makes it
	PSM_CHECK(Exists(file));
}

PSM_TEST(unwritable_path_prints_failure_and_no_success_line) {
	const auto root = Fresh("bad");
	PSM_CHECK(DumpIo::EnsureDir(root));
	// a plain file where the folder should be: neither mkdir nor fopen can work
	PSM_CHECK(DumpIo::WriteFile(root + "/blocker", "x", 1));
	const auto   file   = root + "/blocker/sub/p1_0_c0.bmp";
	const auto   before = DumpIo::Failures();
	bool         saved  = true;
	const auto   err    = Stderr([&] { saved = SaveLikeDevice(file); });
	PSM_CHECK(!saved);
	PSM_CHECK(DumpIo::Failures() == before + 1); // one failure counted for the one file
	PSM_CHECK(err.find("[kyty-dump] FAILED to write " + file) != std::string::npos);
	PSM_CHECK(err.find("present") == std::string::npos);
	PSM_CHECK(!Exists(file));
}

PSM_TEST(threads_making_the_same_folder_all_succeed) {
	const auto root = Fresh("threads");
	std::vector<std::thread> pool;
	std::vector<int>         ok(8, 0);
	for (int t = 0; t < 8; t++)
		pool.emplace_back([&, t] { ok[t] = DumpIo::WriteFile(root + "/p/q/r/f" + std::to_string(t) + ".bin", "z", 1) ? 1 : 0; });
	for (auto& th: pool) th.join();
	for (const int v: ok) PSM_CHECK(v == 1);
}

PSM_TEST(open_returns_null_and_reports_for_a_bad_path) {
	const auto err = Stderr([&] { PSM_CHECK(DumpIo::Open("/dev/null/x/y.bmp", "wb") == nullptr); });
	PSM_CHECK(err.find("[kyty-dump] FAILED to write /dev/null/x/y.bmp") != std::string::npos);
}

PSM_TEST(failure_lines_are_rate_limited) {
	const auto root = Fresh("rate");
	PSM_CHECK(DumpIo::EnsureDir(root));
	PSM_CHECK(DumpIo::WriteFile(root + "/blocker", "x", 1));
	const auto err = Stderr([&] {
		for (int i = 0; i < 100; i++) DumpIo::WriteFile(root + "/blocker/f" + std::to_string(i), "x", 1);
	});
	size_t lines = 0;
	for (size_t at = 0; (at = err.find("FAILED to write", at)) != std::string::npos; at++) lines++;
	PSM_CHECK(lines >= 1 && lines <= 8); // the first 8 only (earlier cases already used some of them)
}

PSM_TEST_MAIN()
