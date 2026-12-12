// psmetal: minimal test harness for the packages' synthetic tests (tests/psm/run.sh builds and runs
// every tests/psm/*_test.{cpp,mm}). No game data: inputs are generated.
//
//   // psm-src: src/graphics/psm/psm_format.cpp           extra sources to link (repeatable)
//   // psm-flags: -DPSM_FOO=1                             extra compiler flags (repeatable)
//   #include "psm_test.h"
//   PSM_TEST(name) { PSM_CHECK(a == b); PSM_NEAR(x, 1.0, 1e-3); }
//   PSM_TEST_MAIN()
//
// .mm tests: PsmTest::Device() (nil = no GPU: the test is reported as skipped), PsmTest::Run(block) encodes,
// commits and waits at most 5 s for one command buffer and fails the test on a GPU error.
#ifndef KYTY_TESTS_PSM_PSM_TEST_H_
#define KYTY_TESTS_PSM_PSM_TEST_H_

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __OBJC__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#endif

namespace PsmTest {

struct Case {
	const char* name;
	void (*fn)();
};
inline std::vector<Case>& Cases() {
	static std::vector<Case> cases;
	return cases;
}
inline int& Failures() {
	static int failures = 0;
	return failures;
}
inline int& Checks() {
	static int checks = 0;
	return checks;
}
inline bool& Skipped() {
	static bool skipped = false;
	return skipped;
}
// Optional per-case hook (phase 0 before the case, 1 after; the conformance host prints which command processor ran).
inline void (*&CaseHook())(const char* name, int phase) {
	static void (*hook)(const char*, int) = nullptr;
	return hook;
}
struct Register {
	Register(const char* name, void (*fn)()) { Cases().push_back({name, fn}); }
};
inline void Fail(const char* file, int line, const char* what) {
	Failures()++;
	std::fprintf(stderr, "FAIL %s:%d: %s\n", file, line, what);
}
inline int Main(int argc, char** argv) {
	const char* only = argc > 1 ? argv[1] : nullptr;
	for (const auto& c : Cases()) {
		if (only != nullptr && std::strstr(c.name, only) == nullptr) {
			continue;
		}
		const int before = Failures();
		Skipped()        = false;
		if (CaseHook() != nullptr) CaseHook()(c.name, 0);
		c.fn();
		if (CaseHook() != nullptr) CaseHook()(c.name, 1);
		std::printf("%s %s\n", Failures() != before ? "FAIL" : Skipped() ? "SKIP" : "ok  ", c.name);
	}
	std::printf("%zu cases, %d checks, %d failures\n", Cases().size(), Checks(), Failures());
	return Failures() == 0 ? 0 : 1;
}

#ifdef __OBJC__
inline id<MTLDevice> Device() {
	static id<MTLDevice> device = MTLCreateSystemDefaultDevice();
	if (device == nil) {
		Skipped() = true;
	}
	return device;
}
inline id<MTLCommandQueue> Queue() {
	static id<MTLCommandQueue> queue = [Device() newCommandQueue];
	return queue;
}
// Library from MSL source; nil and a failed check on a compile error.
inline id<MTLLibrary> Library(NSString* source) {
	NSError*       error   = nil;
	id<MTLLibrary> library = [Device() newLibraryWithSource:source options:nil error:&error];
	Checks()++;
	if (library == nil) {
		Fail(__FILE__, __LINE__, error.localizedDescription.UTF8String);
	}
	return library;
}
// One command buffer: encode(cb), commit, wait (5 s at most). False and a failed check on an error.
inline bool Run(void (^encode)(id<MTLCommandBuffer>)) {
	id<MTLCommandBuffer> cb = [Queue() commandBuffer];
	encode(cb);
	dispatch_semaphore_t done = dispatch_semaphore_create(0);
	[cb addCompletedHandler:^(id<MTLCommandBuffer>) { dispatch_semaphore_signal(done); }];
	[cb commit];
	Checks()++;
	if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) != 0) {
		Fail(__FILE__, __LINE__, "command buffer: no completion in 5 s");
		std::_Exit(2); // a hung GPU: no further test may run
	}
	if (cb.error != nil) {
		Fail(__FILE__, __LINE__, cb.error.localizedDescription.UTF8String);
		return false;
	}
	return true;
}
inline id<MTLBuffer> Buffer(const void* data, size_t size) {
	return data != nullptr ? [Device() newBufferWithBytes:data length:size options:MTLResourceStorageModeShared]
	                       : [Device() newBufferWithLength:size options:MTLResourceStorageModeShared];
}
#endif

} // namespace PsmTest

#define PSM_TEST(name)                                                                             \
	static void                    psm_test_##name();                                              \
	static const PsmTest::Register psm_register_##name(#name, psm_test_##name);                    \
	static void                    psm_test_##name()
#define PSM_CHECK(expr)                                                                            \
	do {                                                                                           \
		PsmTest::Checks()++;                                                                       \
		if (!(expr)) {                                                                             \
			PsmTest::Fail(__FILE__, __LINE__, #expr);                                              \
		}                                                                                          \
	} while (0)
#define PSM_EQ(a, b)                                                                               \
	do {                                                                                           \
		PsmTest::Checks()++;                                                                       \
		const auto psm_a = (a);                                                                    \
		const auto psm_b = (b);                                                                    \
		if (!(psm_a == psm_b)) {                                                                   \
			PsmTest::Fail(__FILE__, __LINE__, #a " == " #b);                                       \
			std::fprintf(stderr, "     %lld (0x%llx) vs %lld (0x%llx)\n",                          \
			             static_cast<long long>(psm_a), static_cast<unsigned long long>(psm_a),    \
			             static_cast<long long>(psm_b), static_cast<unsigned long long>(psm_b));   \
		}                                                                                          \
	} while (0)
#define PSM_NEAR(a, b, eps)                                                                        \
	do {                                                                                           \
		PsmTest::Checks()++;                                                                       \
		if (!(std::fabs(static_cast<double>(a) - static_cast<double>(b)) <= (eps))) {              \
			PsmTest::Fail(__FILE__, __LINE__, #a " ~ " #b);                                        \
		}                                                                                          \
	} while (0)
#define PSM_TEST_MAIN()                                                                            \
	int main(int argc, char** argv) { return PsmTest::Main(argc, argv); }

#endif // KYTY_TESTS_PSM_PSM_TEST_H_
