// Tiny test harness shared by the tests/keel tests.
#pragma once
#include <cstdio>
inline int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                                                   \
	do {                                                                                           \
		g_checks++;                                                                                \
		if (!(c)) {                                                                                \
			g_failed++;                                                                            \
			std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c);                              \
		}                                                                                          \
	} while (0)
#define TEST_DONE(name)                                                                            \
	do {                                                                                           \
		std::printf("%s: %d checks, %d failed\n", name, g_checks, g_failed);                       \
		return g_failed == 0 ? 0 : 1;                                                              \
	} while (0)
