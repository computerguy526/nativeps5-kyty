#include "graphics/host_gpu/renderer/pipeline/replaySkipStats.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace Libs::Graphics;

static void Check(bool value, const char* message) {
	if (!value) {
		std::fprintf(stderr, "FAIL: %s\n", message);
		std::exit(1);
	}
}

int main() {
	const std::vector<uint32_t> a {1, 2, 3, 4}, b {1, 2, 9, 4}, c {1, 2, 3}, d {1, 2, 3, 4};
	Check(ReplayFirstKeyDiff(a, b) == 2, "diff in the middle");
	Check(ReplayFirstKeyDiff(a, c) == 3, "prefix: shorter length");
	Check(ReplayFirstKeyDiff(a, d) == 4, "equal: size");
	Check(ReplayFirstKeyDiff({}, a) == 0, "empty vs non-empty");

	const auto text = ReplaySkipStats::DescribeStaticKey("ps", a, b);
	Check(text.find("stored 4 built 4") != std::string::npos && text.find("@2 stored 0x3 built 0x9") != std::string::npos,
	      "describe names the first differing word");
	const auto prefix = ReplaySkipStats::DescribeStaticKey("vs", a, c);
	Check(prefix.find("@3 stored 0x4 built -0") != std::string::npos, "describe: built shorter");

	ReplaySkipStats stats;
	Check(stats.Total() == 0 && stats.Summary().empty(), "empty stats");
	for (uint64_t i = 0; i < 20; ++i) stats.Note(ReplaySkipReason::KeyStatic, 0xabc00 + i, "d");
	stats.Note(ReplaySkipReason::InputSize, 0x1);
	stats.Note(ReplaySkipReason::NotPublished, 0x2);
	stats.Note(ReplaySkipReason::NotPublished, 0x3);
	Check(stats.Count(ReplaySkipReason::KeyStatic) == 20, "key-static counted");
	Check(stats.Count(ReplaySkipReason::NotPublished) == 2, "not-published counted");
	Check(stats.Count(ReplaySkipReason::SkipDispatch) == 0, "unused reason is zero");
	Check(stats.Total() == 23, "total");
	const auto summary = stats.Summary();
	Check(summary.find("key-static 20 [") != std::string::npos, "summary names key-static");
	Check(summary.find("00000000000abc08 d") == std::string::npos && summary.find("00000000000abc00 d") != std::string::npos,
	      "only the first 8 samples are kept");
	Check(summary.find("skip-dispatch") == std::string::npos, "zero reasons omitted");
	Check(summary.find("input-size 1 [0000000000000001]") != std::string::npos, "sample without detail");

	// The replay's count after a compile: a new permutation is built; none new but one returned
	// (another thread published it meanwhile) is present; nothing returned is skipped.
	Check(ClassifyReplayPublish(true, true) == ReplayPublishOutcome::Built, "published new: built");
	Check(ClassifyReplayPublish(true, false) == ReplayPublishOutcome::Built, "published new, no pointer: built");
	Check(ClassifyReplayPublish(false, true) == ReplayPublishOutcome::Present, "raced publisher: present");
	Check(ClassifyReplayPublish(false, false) == ReplayPublishOutcome::Skipped, "nothing returned: skipped");

	// The pipeline replay's not-published reason.
	Check(ReplayNotPublishedReason(0, true, 0x52, 0x52) == "no identity", "no identity wins");
	Check(ReplayNotPublishedReason(0x2222, false, 0, 0x52) == "no module with this identity", "no module");
	Check(ReplayNotPublishedReason(0x2222, true, 0xabc, 0x52) == "the module has bindings 0000000000000abc",
	      "other bindings named, 16 hex digits");
	// ryjournal: the module has the record's bindings, so the code differs (an older state's record),
	// not the bindings; the text must not name a bindings hash (it read like binding drift).
	const auto code = ReplayNotPublishedReason(0x2222, true, 0x52, 0x52);
	Check(code.find("other code") != std::string::npos && code.find("has bindings") == std::string::npos,
	      "same bindings: other code");
	using Kind = ReplayNotPublishedKind;
	Check(ClassifyReplayNotPublished(0, false, 0, 0) == Kind::NoIdentity, "classify: no identity");
	Check(ClassifyReplayNotPublished(7, false, 0x52, 0x52) == Kind::NoModule, "classify: absent module wins over equal bindings");
	Check(ClassifyReplayNotPublished(7, true, 0x53, 0x52) == Kind::OtherBindings, "classify: other bindings");
	Check(ClassifyReplayNotPublished(7, true, 0x52, 0x52) == Kind::OtherCode, "classify: other code");
	std::array<uint64_t, static_cast<size_t>(Kind::Count)> counts {};
	Check(ReplayNotPublishedSummary(counts).empty(), "summary: nothing set aside, no line");
	counts[static_cast<size_t>(Kind::OtherCode)]     = 370;
	counts[static_cast<size_t>(Kind::NoModule)]      = 13;
	counts[static_cast<size_t>(Kind::OtherBindings)] = 2;
	const auto line = ReplayNotPublishedSummary(counts);
	Check(line.find("370 other code") != std::string::npos && line.find("2 other bindings") != std::string::npos &&
	          line.find("13 no module with the identity") != std::string::npos && line.find("0 no identity") != std::string::npos,
	      "summary: each reason counted in its place");
	std::printf("replay skip stats tests passed\n");
	return 0;
}
