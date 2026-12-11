// Which generated stubs a game may run into (psm_stubs.h). No GPU. The list is checked against the generated file itself.
#include "graphics/psm/psm_stubs.h"
#include "psm_test.h"

#include <fstream>
#include <set>
#include <string>

using namespace Libs::Graphics::Psm::Stubs;

namespace {

// The functions of src/graphics/psm/psm_seam_stubs.S, as they say their names. Empty: the file is not there (a box).
std::set<std::string> Generated() {
	std::set<std::string> names;
	const std::string     here = __FILE__;
	std::ifstream         in(here.substr(0, here.rfind("tests/psm/")) + "src/graphics/psm/psm_seam_stubs.S");
	const std::string     head = ".asciz \"";
	for (std::string line; std::getline(in, line);) {
		if (const auto at = line.find(head); at != std::string::npos) {
			names.insert(line.substr(at + head.size(), line.rfind('"') - at - head.size()));
		}
	}
	return names;
}

} // namespace

PSM_TEST(names_without_arguments) {
	PSM_CHECK(NameOf("A::B(int, std::__1::span<unsigned long long const, 18446744073709551615ul>)") == "A::B");
	PSM_CHECK(NameOf("A::B() const") == "A::B");
	PSM_CHECK(NameOf("A::B") == "A::B");
	PSM_CHECK(NameOf("").empty());
}

PSM_TEST(what_every_start_calls_is_allowed) {
	// (All of these stand in the logs of clean runs.)
	for (const char* name: {"Libs::Graphics::RenderExecutor::RenderExecutor(Libs::Graphics::RenderContext&)",
	                        "Libs::Graphics::Dlss::ProbeBinaryImport(char const*)", "Libs::Graphics::SamplerCache::NextInstance()",
	                        "Libs::Graphics::OcclusionCounter::Enabled()",
	                        "Libs::Graphics::BufferCache::SettleRefusedPages(std::__1::span<unsigned long long const, 18446744073709551615ul>, bool, unsigned int)",
	                        "Libs::Graphics::TextureCache::ReleaseSupersededGpuOwnership()", "Libs::Graphics::PipelineCacheSaveForClose()",
	                        "Libs::Graphics::RenderExecutor::~RenderExecutor()"}) {
		PSM_CHECK(WhyAllowed(name) != nullptr);
	}
}

PSM_TEST(a_missing_piece_of_the_renderer_is_not) {
	for (const char* name: {"Libs::Graphics::RenderExecutor::ProcessPssr(Libs::Graphics::CommandBuffer&, Libs::Graphics::Pssr::Request const&)",
	                        "Libs::Graphics::OcclusionCounter::Dump(unsigned long long)", "Libs::Graphics::StreamBuffer::Map(unsigned long long, unsigned long long, bool)",
	                        "Libs::Graphics::BufferCache::WatchCpValue(unsigned long long, unsigned long long)", "Libs::Graphics::DrawPrep::Engine::Drain()",
	                        "Libs::Graphics::EopCompletionClock::Publish()", "Libs::Graphics::RenderExecutor", "", "something new"}) {
		PSM_CHECK(WhyAllowed(name) == nullptr);
	}
	// A name that only begins like one of the rows.
	PSM_CHECK(WhyAllowed("Libs::Graphics::PipelineCache::SaveAll()") == nullptr);
	PSM_CHECK(WhyAllowed("Libs::Graphics::OcclusionCounter::EnabledNow()") == nullptr);
}

PSM_TEST(every_row_is_a_stub_and_has_a_reason) {
	const auto            generated = Generated();
	std::set<std::string> plain, rows;
	for (const auto& name: generated) plain.insert(std::string(NameOf(name)));
	for (const auto& row: Allowed) {
		PSM_CHECK(row.why != nullptr && *row.why != 0);
		PSM_CHECK(rows.insert(row.name).second); // once
		if (!generated.empty() && !plain.contains(row.name)) {
			std::fprintf(stderr, "no such stub: %s\n", row.name);
			PSM_CHECK(false);
		}
	}
	std::printf("     %zu stubs, %zu rows\n", generated.size(), rows.size());
}

PSM_TEST_MAIN()
