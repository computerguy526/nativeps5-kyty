// gpu_ladder: how long may one compute job run on this Mac before the system ends it? One job per process, of a length that is
// measured first; no game, no window, nothing of the renderer. NEVER part of a test run: gpu_ladder.sh has the order, and the
// stop at the first one that macOS ends; it starts only with the USER in front of the Mac.
//   gpu_ladder <many|long> <milliseconds, at most 2000>
//     many: a million short threads (the GPU can put something else in between); long: few threads that each run all the time.
// Exit: 0 it came back, 20 the system ended it, 21 it took much longer than it should have, 2 something else. One RESULT line.
// Every loop ends by itself after a number of rounds that is in the job: also when this process is gone.
// Build: xcrun clang++ -std=c++20 -fobjc-arc -O1 tests/psm/gpu_ladder.mm -framework Metal -framework Foundation -o work/psmetal/lap/gpu_ladder
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <time.h>
#include <unistd.h>

namespace {

constexpr uint32_t Longest = 2000; // ms, whatever is asked for
// This long after its start, at most: the process leaves, and with it what the GPU still has of it.
constexpr double LimitMs(double asked) { return asked * 2.0 + 100.0 < asked + 1000.0 ? asked * 2.0 + 100.0 : asked + 1000.0; }

double NowMs() { return static_cast<double>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) / 1e6; }

NSString* const Source = @"#include <metal_stdlib>\n"
                          "using namespace metal;\n"
                          "kernel void ladder(uint id [[thread_position_in_grid]], constant uint& rounds [[buffer(0)]], device uint* out [[buffer(1)]]) {\n"
                          "  uint acc = id;\n"
                          "  for (uint i = 0u; i < rounds; i++) { acc = acc * 1664525u + 1013904223u + i; }\n"
                          "  out[id & 65535u] = acc;\n"
                          "}\n";

struct Job {
	double   gpu_ms = 0, wall_ms = 0;
	bool     came_back = false;
	NSString* error = nil;
};

struct Gpu {
	id<MTLDevice>               device;
	id<MTLCommandQueue>         queue;
	id<MTLComputePipelineState> kernel;
	id<MTLBuffer>               out;
	uint32_t                    threads = 0;

	Job Run(uint32_t rounds, double limit_ms) const {
		id<MTLCommandBuffer>         cb = [queue commandBuffer];
		id<MTLComputeCommandEncoder> e  = [cb computeCommandEncoder];
		[e setComputePipelineState:kernel];
		[e setBytes:&rounds length:sizeof rounds atIndex:0];
		[e setBuffer:out offset:0 atIndex:1];
		[e dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
		[e endEncoding];
		const double begin = NowMs();
		[cb commit];
		while (cb.status != MTLCommandBufferStatusCompleted && cb.status != MTLCommandBufferStatusError) {
			if (NowMs() - begin > limit_ms) {
				std::printf("RESULT TOO LONG: not back after %.0f ms; leaving\n", NowMs() - begin);
				std::fflush(stdout);
				_exit(21); // (the kernel drops what this process still has on the GPU)
			}
			usleep(500);
		}
		Job job;
		job.wall_ms   = NowMs() - begin;
		job.came_back = cb.status == MTLCommandBufferStatusCompleted && cb.error == nil;
		job.gpu_ms    = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
		job.error     = cb.error.localizedDescription;
		return job;
	}
};

int Fail(const char* what) {
	std::printf("RESULT FAILED: %s\n", what);
	return 2;
}

} // namespace

int main(int argc, char** argv) {
	@autoreleasepool {
		const std::string shape = argc > 1 ? argv[1] : "";
		const long        asked = argc > 2 ? std::strtol(argv[2], nullptr, 10) : 0;
		if ((shape != "many" && shape != "long") || asked < 50 || asked > Longest) {
			return Fail("gpu_ladder <many|long> <50..2000>");
		}
		Gpu gpu;
		gpu.device = MTLCreateSystemDefaultDevice();
		if (gpu.device == nil) return Fail("no GPU");
		NSError*       error   = nil;
		id<MTLLibrary> library = [gpu.device newLibraryWithSource:Source options:nil error:&error];
		gpu.queue              = [gpu.device newCommandQueue];
		gpu.kernel             = library != nil ? [gpu.device newComputePipelineStateWithFunction:[library newFunctionWithName:@"ladder"] error:&error] : nil;
		gpu.out                = [gpu.device newBufferWithLength:65536 * 4 options:MTLResourceStorageModeShared];
		if (gpu.queue == nil || gpu.kernel == nil || gpu.out == nil) return Fail(error.localizedDescription.UTF8String);
		gpu.threads = shape == "many" ? 1u << 20u : 2048u; // (2,048 at once fit on the smallest of these GPUs)

		// How many rounds a millisecond is: longer and longer short jobs, until one takes 20 ms (the first ones also wake the GPU).
		uint32_t rounds = shape == "many" ? 64u : 16384u;
		Job      job;
		for (int i = 0; i < 24; i++) {
			job = gpu.Run(rounds, 300);
			if (!job.came_back) return Fail("a job of a few milliseconds did not come back");
			if (job.gpu_ms >= 20.0) break;
			rounds *= job.gpu_ms < 5.0 ? 3u : 2u; // (never more than three times 20 ms)
			if (rounds > 1u << 30u) return Fail("cannot measure: the loop costs nothing");
		}
		const double once = job.gpu_ms, again = gpu.Run(rounds, 300).gpu_ms, twice = gpu.Run(rounds * 2, 300).gpu_ms;
		if (once < 20.0 || again <= 0.0 || twice < 1.4 * again || twice > 2.8 * again) {
			std::printf("RESULT FAILED: cannot measure (%.1f, %.1f, %.1f ms): is something else using the GPU?\n", once, again, twice);
			return 2;
		}
		// The slowest of them: the job may turn out shorter than asked for, not longer.
		const double each   = std::max({once, again, twice / 2.0}) / rounds; // ms a round
		const double wanted = static_cast<double>(asked) / each;
		if (wanted > 4.0e9) return Fail("too many rounds");
		job = gpu.Run(static_cast<uint32_t>(wanted), LimitMs(static_cast<double>(asked)));
		const char* word = !job.came_back ? "ENDED BY THE SYSTEM" : job.gpu_ms > asked * 1.5 ? "TOO LONG" : "came back";
		std::printf("RESULT %s %ld ms asked: %s after %.0f ms (GPU %.0f ms)%s%s\n", shape.c_str(), asked, word, job.wall_ms, job.gpu_ms,
		            job.error != nil ? ": " : "", job.error != nil ? job.error.UTF8String : "");
		return !job.came_back ? 20 : job.gpu_ms > asked * 1.5 ? 21 : 0;
	}
}
