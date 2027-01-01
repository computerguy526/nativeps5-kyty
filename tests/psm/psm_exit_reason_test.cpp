// The exit codes and the line that says why a process ended itself (hybrid/exitReason.h): what the launcher reads. No GPU.
#include "hybrid/exitReason.h"
#include "psm_test.h"

#include <map>
#include <sstream>
#include <vector>

using namespace Hybrid::ExitReason;

namespace {

std::string Read(const std::string& path) {
	std::string out;
	if (FILE* in = std::fopen(path.c_str(), "r"); in != nullptr) {
		char   buffer[1024];
		size_t n = 0;
		while ((n = std::fread(buffer, 1, sizeof buffer, in)) > 0) out.append(buffer, n);
		std::fclose(in);
	}
	return out;
}

// As the launcher: the first five words, and the rest.
std::vector<std::string> Split(const std::string& line) {
	std::istringstream       in(line);
	std::vector<std::string> words(6);
	for (int i = 0; i < 5; i++) in >> words[i];
	std::getline(in >> std::ws, words[5]);
	return words;
}

std::string TempDir() {
	char name[] = "/tmp/psm-exit-reason-XXXXXX";
	return ::mkdtemp(name) != nullptr ? name : "";
}

} // namespace

PSM_TEST(a_memory_limit_is_not_a_gpu_error) {
	// The launcher goes to the other renderer after 88 and 89, never after 86 (it needs more memory).
	PSM_CHECK(Code(Reason::GpuStall) == 88);
	PSM_CHECK(Code(Reason::GpuError) == 89);
	PSM_CHECK(Code(Reason::MemoryLimit) == 86);
	PSM_CHECK(Code(Reason::GpuMemory) == 86);
	PSM_CHECK(std::string(Name(Reason::GpuStall)) == "gpu-stall");
	PSM_CHECK(std::string(Name(Reason::GpuError)) == "gpu-error");
	PSM_CHECK(std::string(Name(Reason::MemoryLimit)) == "memory-limit");
	PSM_CHECK(std::string(Name(Reason::GpuMemory)) == "gpu-memory");
}

PSM_TEST(one_line_of_six_parts) {
	const auto line = Line(Reason::MemoryLimit, 4711, 1796000000ll, "footprint 18453 MiB > 18432 MiB");
	PSM_CHECK(line == "v1 memory-limit 86 4711 1796000000 footprint 18453 MiB > 18432 MiB\n");
	const auto words = Split(line);
	PSM_CHECK(words[0] == "v1" && words[1] == "memory-limit" && words[2] == "86" && words[3] == "4711" && words[4] == "1796000000");
	PSM_CHECK(words[5] == "footprint 18453 MiB > 18432 MiB");
}

PSM_TEST(whatever_the_words_are_it_stays_one_line) {
	const auto line = Line(Reason::GpuError, 1, 2, "Caused GPU Timeout\nError\r\t(code 2)\x7f");
	PSM_CHECK(line == "v1 gpu-error 89 1 2 Caused GPU Timeout Error  (code 2) \n");
	const auto longer = Line(Reason::GpuError, 1, 2, std::string(5000, 'x'));
	PSM_CHECK(longer.size() <= 301 && longer.back() == '\n' && longer.find('\n') == longer.size() - 1);
	PSM_CHECK(Line(Reason::GpuStall, 1, 2, "") == "v1 gpu-stall 88 1 2 \n");
}

PSM_TEST(where_the_file_is) {
	std::map<std::string, std::string> words;
	const auto                         get = [&](const char* name) -> const char* {
		const auto it = words.find(name);
		return it == words.end() ? nullptr : it->second.c_str();
	};
	PSM_CHECK(GuardDir(get).empty() && Path(get, GuardDir(get)).empty());
	words["HOME"] = "/Users/user";
	PSM_CHECK(GuardDir(get) == "/Users/user/.nps5/psm");
	PSM_CHECK(Path(get, GuardDir(get)) == "/Users/user/.nps5/psm/psm_exit.reason");
	words["NPS5_PSM_CACHE_DIR"] = "/c";
	PSM_CHECK(GuardDir(get) == "/c");
	words["NPS5_PSM_GUARD_DIR"] = "/g";
	PSM_CHECK(GuardDir(get) == "/g" && Path(get, GuardDir(get)) == "/g/psm_exit.reason");
	PSM_CHECK(Path(get, "").empty()); // (the other renderer: no file unless the launcher asks for one)
	words["NPS5_EXIT_REASON"] = "/run/why";
	PSM_CHECK(Path(get, "/g") == "/run/why" && Path(get, "") == "/run/why");
	words["NPS5_EXIT_REASON"] = "0";
	PSM_CHECK(Path(get, "/g").empty());
	words["NPS5_EXIT_REASON"] = "";
	PSM_CHECK(Path(get, "/g") == "/g/psm_exit.reason");
}

PSM_TEST(the_file_is_the_last_line_and_gone_at_the_next_start) {
	const auto dir = TempDir();
	PSM_CHECK(!dir.empty());
	const auto path = dir + "/sub/psm_exit.reason"; // (its folder is made)
	PSM_CHECK(Say(Reason::GpuStall, "no command buffer came back for 3000 ms", path));
	auto words = Split(Read(path));
	PSM_CHECK(words[1] == "gpu-stall" && words[2] == "88" && words[3] == std::to_string(::getpid()));
	PSM_CHECK(std::llabs(std::atoll(words[4].c_str()) - static_cast<long long>(::time(nullptr))) < 10);
	PSM_CHECK(Say(Reason::MemoryLimit, "x", path)); // the whole file, not one more line
	const auto text = Read(path);
	PSM_CHECK(text.rfind("v1 memory-limit 86 ", 0) == 0 && text.find('\n') == text.size() - 1);
	PSM_CHECK(Read(path + ".new").empty());
	Forget(path);
	PSM_CHECK(Read(path).empty());
	Forget(path); // (none there)
	Forget("");
	PSM_CHECK(!Say(Reason::GpuStall, "x", "")); // no file: nothing else goes wrong
	PSM_CHECK(!Say(Reason::GpuStall, "x", "/nonexistent-psm/a/b/c"));
	::rmdir((dir + "/sub").c_str());
	::rmdir(dir.c_str());
}

PSM_TEST(the_folders_above_are_made_too) {
	// The default guard folder is ~/.nps5/psm: on a new Mac (or a launcher's fresh HOME) ~/.nps5 is not there either, and the
	// report, the learned deny list and this file were lost (one mkdir made only the last folder).
	const auto dir = TempDir();
	PSM_CHECK(!dir.empty());
	const auto deep = dir + "/deep/.nps5/psm";
	PSM_CHECK(MakeDirs(deep));
	PSM_CHECK(MakeDirs(deep)); // (there already)
	PSM_CHECK(MakeDirs(deep + "/")); // (a trailing slash)
	PSM_CHECK(!MakeDirs(""));
	const auto path = dir + "/other/.nps5/psm/psm_exit.reason";
	PSM_CHECK(Say(Reason::GpuStall, "x", path));
	PSM_CHECK(Read(path).rfind("v1 gpu-stall 88 ", 0) == 0);
	Forget(path);
	const auto file = dir + "/plain";
	PSM_CHECK(Write(file, "x\n"));
	PSM_CHECK(!MakeDirs(file)); // (a file where a folder should be)
	PSM_CHECK(!Say(Reason::GpuStall, "x", file + "/below/psm_exit.reason"));
	::unlink(file.c_str());
	for (const auto* d: {"/other/.nps5/psm", "/other/.nps5", "/other", "/deep/.nps5/psm", "/deep/.nps5", "/deep", ""}) {
		::rmdir((dir + d).c_str());
	}
}

PSM_TEST_MAIN()
