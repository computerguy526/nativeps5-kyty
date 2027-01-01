// SPDX-License-Identifier: GPL-2.0-only
// The include lint of design 2.1 (first form): keel/*.h headers include only the standard library and keel/ itself (the
// forward declarations in regs.h are what keeps Kyty's types out), and the Keel adapter sources under src/keel/ do not include
// Kyty headers at all; psm_keel.mm and psm_keel_convert.h (the renderer side) include only psm and keel headers. No GPU.
#include "psm_test.h"

#include <filesystem>
#include <fstream>
#include <regex>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;

std::string Root() {
	const std::string here = __FILE__;
	return here.substr(0, here.rfind("tests/psm/keel/"));
}
std::vector<std::string> Includes(const std::string& path) {
	std::vector<std::string> out;
	std::ifstream in(path);
	static const std::regex re(R"(^\s*#\s*include\s*["<]([^">]+)[">])");
	for (std::string line; std::getline(in, line);) {
		std::smatch m;
		if (std::regex_search(line, m, re)) {
			out.push_back(m[1]);
		}
	}
	return out;
}
bool IsStd(const std::string& inc) { return inc.find('/') == std::string::npos && inc.find('.') == std::string::npos; }
// System headers (POSIX, Darwin) are not Kyty's: anything that is not one of the front end's own source folders is allowed.
bool IsKytyOrPsm(const std::string& inc) {
	for (const char* dir : {"common/", "graphics/", "kernel/", "libs/", "loader/", "hybrid/", "utils/", "emulator", "compat/", "launcher/"}) {
		if (inc.rfind(dir, 0) == 0) {
			return true;
		}
	}
	return false;
}
} // namespace

PSM_TEST(keel_headers_include_only_std_and_keel) {
	const fs::path dir = Root() + "src/keel/include/keel";
	if (!fs::exists(dir)) {
		PsmTest::Skipped() = true;
		return;
	}
	int files = 0;
	for (const auto& e : fs::directory_iterator(dir)) {
		if (e.path().extension() != ".h") {
			continue;
		}
		files++;
		for (const auto& inc : Includes(e.path().string())) {
			const bool ok = !IsKytyOrPsm(inc);
			if (!ok) {
				std::fprintf(stderr, "     %s includes %s\n", e.path().filename().c_str(), inc.c_str());
			}
			PSM_CHECK(ok);
		}
	}
	PSM_CHECK(files >= 3);
}

PSM_TEST(keel_front_sources_do_not_include_kyty_headers) {
	const fs::path dir = Root() + "src/keel/front";
	if (!fs::exists(dir)) {
		PsmTest::Skipped() = true;
		return;
	}
	for (const auto& e : fs::directory_iterator(dir)) {
		if (e.path().extension() != ".cpp") {
			continue;
		}
		for (const auto& inc : Includes(e.path().string())) {
			const bool ok = !IsKytyOrPsm(inc);
			if (!ok) {
				std::fprintf(stderr, "     %s includes %s\n", e.path().filename().c_str(), inc.c_str());
			}
			PSM_CHECK(ok);
		}
	}
}

PSM_TEST(renderer_side_includes_only_psm_and_keel) {
	for (const char* name : {"src/graphics/psm/psm_keel.mm", "src/graphics/psm/psm_keel_convert.h"}) {
		const std::string path = Root() + name;
		if (!fs::exists(path)) {
			PsmTest::Skipped() = true;
			return;
		}
		for (const auto& inc : Includes(path)) {
			const bool ok = IsStd(inc) || inc.rfind("keel/", 0) == 0 || inc.rfind("graphics/psm/", 0) == 0;
			if (!ok) {
				std::fprintf(stderr, "     %s includes %s\n", name, inc.c_str());
			}
			PSM_CHECK(ok);
		}
	}
}

PSM_TEST_MAIN()
