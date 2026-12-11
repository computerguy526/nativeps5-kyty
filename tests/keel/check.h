// SPDX-License-Identifier: GPL-2.0-only
// Tiny check harness for the Keel tests: a failed check prints its place and the run ends non-zero at the end.
#ifndef KEEL_TESTS_CHECK_H_
#define KEEL_TESTS_CHECK_H_

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <unistd.h>

inline int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                              \
	do {                                                                      \
		g_checks++;                                                           \
		if (!(c)) {                                                           \
			g_failed++;                                                       \
			std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c);        \
		}                                                                     \
	} while (0)
#define CHECK_EQ(a, b)                                                                         \
	do {                                                                                       \
		g_checks++;                                                                            \
		if (!((a) == (b))) {                                                                   \
			g_failed++;                                                                        \
			std::printf("FAILED %s:%d %s == %s\n", __FILE__, __LINE__, #a, #b);               \
		}                                                                                      \
	} while (0)

// A fresh temporary directory, removed at the end of the scope.
struct TempDir {
	std::string path;
	TempDir() {
		std::string t = (std::filesystem::temp_directory_path() / "keeltestXXXXXX").string();
		path          = ::mkdtemp(t.data());
	}
	~TempDir() { std::error_code ec; std::filesystem::remove_all(path, ec); }
};

inline int Finish(const char* name) {
	std::printf("%s: %d checks, %d failed\n", name, g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}

#endif
