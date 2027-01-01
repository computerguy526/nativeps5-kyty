// One way for every dump/capture writer to open its file (frame dumps, '=' captures, KYTY_DUMP_DIR pictures, MetalFX call dumps, probes, ...):
// the folder is made first (mkdir -p, 0755), and a file that still can not be written says so ONCE per few calls, never a silent nothing.
// Before this a missing KYTY_DUMP_DIR made fopen fail without a word while the log still claimed "present N ... mean" (a '=' capture was lost).
// Header only, no Vulkan / Metal / ObjC, so the CPU unit test (tests/psm/dump_io_test.cpp) links it as is.
#pragma once

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <string>
#include <unordered_set>
#include <utility>

#include <sys/stat.h>

namespace Libs::Graphics::DumpIo {

struct Part {
	const void* data;
	size_t      size;
};

namespace detail {
struct State {
	std::mutex                      mutex;
	std::unordered_set<std::string> made;     // folders known to exist (cached per path)
	uint64_t                        failures = 0;
};
inline State& S() {
	static State s;
	return s;
}

inline bool IsDir(const std::string& p) {
	struct stat st {};
	return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

// mkdir -p, 0755. No lock inside.
inline bool MakeAll(const std::string& dir) {
	if (dir.empty() || IsDir(dir)) return true;
	const auto slash = dir.find_last_of('/');
	if (slash != std::string::npos && slash > 0 && !MakeAll(dir.substr(0, slash))) return false;
	if (::mkdir(dir.c_str(), 0755) == 0) return true;
	return errno == EEXIST && IsDir(dir); // another thread / process was first
}

inline std::string Trim(std::string p) {
	while (p.size() > 1 && p.back() == '/') p.pop_back();
	return p;
}
} // namespace detail

// mkdir -p <dir> with 0755; thread-safe; a folder that was made (or found) once is not looked at again until Forget().
inline bool EnsureDir(const std::string& dir_in) {
	const std::string dir = detail::Trim(dir_in);
	if (dir.empty() || dir == "." || dir == "/") return true;
	auto&                       s = detail::S();
	const std::lock_guard<std::mutex> lock(s.mutex);
	if (s.made.count(dir) != 0) return true;
	if (!detail::MakeAll(dir)) return false;
	s.made.insert(dir);
	return true;
}

// The folder a file goes into ("a/b/c.bmp" -> "a/b"), made.
inline bool EnsureParentDir(const std::string& file) {
	const auto slash = file.find_last_of('/');
	if (slash == std::string::npos) return true;
	return EnsureDir(file.substr(0, slash));
}

// The cache forgets a folder (it was deleted under us): the next EnsureDir makes it again.
inline void Forget(const std::string& dir_in) {
	auto&                       s = detail::S();
	const std::lock_guard<std::mutex> lock(s.mutex);
	s.made.erase(detail::Trim(dir_in));
}

// How many writes failed so far (the tests read it).
inline uint64_t Failures() {
	auto&                       s = detail::S();
	const std::lock_guard<std::mutex> lock(s.mutex);
	return s.failures;
}

// "[kyty-dump] FAILED to write <file>: <reason>" - the first 8, then every 256th (a dump per frame must not flood the log).
inline void ReportFailure(const std::string& file, int err) {
	auto&                       s = detail::S();
	uint64_t                    n = 0;
	{
		const std::lock_guard<std::mutex> lock(s.mutex);
		n = ++s.failures;
	}
	if (n <= 8 || n % 256 == 0) std::fprintf(stderr, "[kyty-dump] FAILED to write %s: %s (failure %llu)\n", file.c_str(), std::strerror(err),
	                                         static_cast<unsigned long long>(n));
}

// fopen(file, mode) after making its folder; one retry when the folder vanished since the cache saw it. nullptr: reported, the caller skips its
// success line.
inline std::FILE* Open(const std::string& file, const char* mode = "wb") {
	if (EnsureParentDir(file)) {
		if (auto* f = std::fopen(file.c_str(), mode)) return f;
		const auto slash = file.find_last_of('/');
		if (slash != std::string::npos) {
			Forget(file.substr(0, slash));
			if (EnsureParentDir(file))
				if (auto* f = std::fopen(file.c_str(), mode)) return f;
		}
	}
	ReportFailure(file, errno);
	return nullptr;
}

// Writes all parts; true only when every byte went out and the file closed. Reports a failure itself.
inline bool WriteFile(const std::string& file, std::initializer_list<Part> parts, const char* mode = "wb") {
	auto* f = Open(file, mode);
	if (f == nullptr) return false;
	bool ok = true;
	for (const auto& p: parts)
		if (p.size != 0 && std::fwrite(p.data, 1, p.size, f) != p.size) ok = false;
	if (std::fclose(f) != 0) ok = false;
	if (!ok) ReportFailure(file, errno != 0 ? errno : EIO);
	return ok;
}

inline bool WriteFile(const std::string& file, const void* data, size_t size) {
	return WriteFile(file, {Part {data, size}});
}

} // namespace Libs::Graphics::DumpIo
