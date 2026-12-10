// cache_prepare <cache dir> [title id]: builds everything a cache dir's journal and list name, without a game or a window
// (work/psmetal/cache_prepare.sh builds and runs it): fills the render pipeline archive after an OS update, and tells
// what of a copied cache dir would not be ready. Exit 0: everything was built.
#include "graphics/psm/psm_cache_prepare.h"
#include "graphics/psm/psm_cache_run.h"
#include "graphics/psm/psm_pipeline.h"
#include "graphics/psm/psm_shader.h"

#include <algorithm>
#include <cstdio>

#import <Metal/Metal.h>

namespace Libs::Graphics::Psm {
static id<MTLDevice> g_device;
id<MTLDevice>        Device() noexcept {
	return g_device;
}
void Unsupported(const char*) {}
namespace Guard {
bool Denied(uint64_t) noexcept;
bool Denied(uint64_t) noexcept {
	return false;
}
} // namespace Guard
} // namespace Libs::Graphics::Psm

using namespace Libs::Graphics::Psm;

static bool Kernel(const ShaderModule& m) {
	auto*          d               = [MTLComputePipelineDescriptor new];
	const uint64_t threads         = uint64_t {m.refl.workgroup[0]} * m.refl.workgroup[1] * m.refl.workgroup[2];
	d.computeFunction              = m.function;
	d.maxTotalThreadsPerThreadgroup = std::clamp<uint64_t>(threads, 1, 1024);
	NSError* error                 = nil;
	return [g_device newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error] != nil;
}

int main(int argc, char** argv) {
	if (argc < 2) {
		std::fprintf(stderr, "cache_prepare <cache dir> [title id]\n");
		return 2;
	}
	@autoreleasepool {
		g_device = MTLCreateSystemDefaultDevice();
		Cache::Open(argv[1], argc > 2 ? argv[2] : "");
		if (g_device == nil || !Cache::IsOpen()) {
			return 2;
		}
		InitShaders(g_device, argv[1]);
		InitPipelines(argv[1]);
		Cache::StartPrepare(Kernel);
		(void)Cache::WaitListed(24ll * 3600 * 1000); // everything
		Cache::StopPrepare();
		SavePipelines();
		Cache::Close();
		const auto c = Cache::GetCounters();
		std::printf("prepared %llu of %llu (%llu known)\n", c.prepared, c.to_prepare, c.known);
		std::fflush(stdout);
		_exit(c.prepared == c.to_prepare ? 0 : 1);
	}
}
