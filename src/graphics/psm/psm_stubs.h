#ifndef KYTY_GRAPHICS_PSM_STUBS_H_
#define KYTY_GRAPHICS_PSM_STUBS_H_

// psm: which of the generated stubs (psm_seam_stubs.S) a game may run into.
//
// The front end is linked without the Vulkan renderer; what it still names of that is a weak function that returns 0. Most are
// never called. Some are at every start, and do nothing here for a reason: those are the rows below. Any other one that is
// called is a piece of the renderer that is missing, and nobody would see more of it than a wrong picture: it gets a loud line
// and is counted ("stubs" in the totals line), and a release is not made with one.
//
// Pure: tests/psm/psm_stubs_test.cpp.

#include <cstdint>
#include <cstring>
#include <string_view>

namespace Libs::Graphics::Psm::Stubs {

struct Row {
	const char* name; // without its arguments
	const char* why;
};

inline constexpr Row Allowed[] = {
    // Made once at the start, never used: psm has its own in their place.
    {"Libs::Graphics::RenderExecutor::RenderExecutor", "draws and dispatches are psm_draw's and psm_compute's"},
    {"Libs::Graphics::TextureCache::TextureCache", "psm_texture and psm_target"},
    {"Libs::Graphics::BufferCache::BufferCache", "psm_memory"},
    {"Libs::Graphics::PipelineCache::PipelineCache", "psm_pipeline and psm_cache"},
    {"Libs::Graphics::OcclusionCounter::OcclusionCounter", "psm_sync's queries"},
    {"Libs::Graphics::LodStatsCounter::LodStatsCounter", "psm_lodstats"},
    {"Libs::Graphics::DescriptorHeap::DescriptorHeap", "Metal has none"},
    {"Libs::Graphics::BindlessTable::BindlessTable", "psm_bindless"},
    {"Libs::Graphics::SamplerCache::NextInstance", "psm_texture's samplers"},
    // Off here, and 0 says so.
    {"Libs::Graphics::OcclusionCounter::Enabled", "the Vulkan renderer's way to count; psm_sync's queries count"},
    {"Libs::Graphics::Dlss::ProbeBinaryImport", "no such scaler on Apple's GPUs"},
    {"Libs::Graphics::RenderExecutor::IndirectThreadsOnGpu", "thread counts are read by the CPU"},
    {"Libs::Graphics::TextureCache::RunNanScrub", "a repair that is off by default"},
    {"Libs::Graphics::HideSplashScreen", "no splash screen"},
    {"Libs::Graphics::InitializeSplashScreen", "no splash screen"},
    {"Libs::Graphics::RenderDocInit", "no such tool on macOS"},
    {"Libs::Graphics::RenderDocRequestCapture", "no such tool on macOS"},
    // Numbers for a log.
    {"Libs::Graphics::LowLatency::BeginCpuFlip", "times of the latency log"},
    {"Libs::Graphics::LowLatency::EndCpuFlip", "times of the latency log"},
    {"Libs::Graphics::LowLatency::TakeCpuFlipFrame", "times of the latency log"},
    // KYTY_CERT_SETTLE: the caller only adds up what comes back, for a log line.
    {"Libs::Graphics::TextureCache::ReleaseSupersededGpuOwnership", "psm's images own no guest memory"},
    {"Libs::Graphics::BufferCache::SettleRefusedPages", "psm refuses no reads"},
    // At the end.
    {"Libs::Graphics::PipelineCache::Save", "psm_cache keeps what was built as it is built"},
    {"Libs::Graphics::PipelineCacheSaveForClose", "psm_cache keeps what was built as it is built"},
};

// The function's name without its arguments: "A::B(int, C::D const&)" -> "A::B".
[[nodiscard]] constexpr std::string_view NameOf(std::string_view function) {
	const auto open = function.find('(');
	return open == std::string_view::npos ? function : function.substr(0, open);
}

// Why this one may be called; null: it may not.
[[nodiscard]] constexpr const char* WhyAllowed(std::string_view function) {
	const auto name = NameOf(function);
	for (const auto& row: Allowed) {
		if (name == row.name) {
			return row.why;
		}
	}
	// An object that was never made is taken down at the end.
	return name.find("::~") != std::string_view::npos ? "nothing to take down" : nullptr;
}

// Those outside of the rows: how many functions, how many calls of them (any thread; psm_seam.mm).
struct Counts {
	uint64_t functions = 0, calls = 0;
};
[[nodiscard]] Counts GetCounts() noexcept;

} // namespace Libs::Graphics::Psm::Stubs

#endif // KYTY_GRAPHICS_PSM_STUBS_H_
