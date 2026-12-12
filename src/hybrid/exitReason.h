#ifndef KYTY_HYBRID_EXITREASON_H_
#define KYTY_HYBRID_EXITREASON_H_

// Why the process ends itself, for whoever started it: an exit code and one line in a file.
//
//   the code   the reason     what happened
//   88         gpu-stall      no GPU work came back for too long
//   89         gpu-error      Metal reported failed GPU work (also: the system stopped it)
//   86         gpu-memory     the GPU ran out of memory again and again
//   86         memory-limit   the process used more memory than it may (NPS5_SELF_MEM_LIMIT_MB)
//
// The file: NPS5_EXIT_REASON=<path>; not set: psm_exit.reason where the direct Metal renderer keeps its guard's report
// (GuardDir), and none for the other renderer. 0: none. One line, and only of the last process that ended like this:
//
//   v1 <reason> <code> <pid> <seconds since 1970> <what happened, in words>
//
// The words may hold anything printable: split at the first five spaces. The direct Metal renderer removes an old file
// when it starts, so a file that is there after the process ended is that process's.
//
// Header only, POSIX and the standard library: tests/psm/psm_exit_reason_test.cpp.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace Hybrid::ExitReason {

enum class Reason { GpuStall, GpuError, GpuMemory, MemoryLimit };

[[nodiscard]] constexpr int Code(Reason reason) {
	switch (reason) {
		case Reason::GpuStall: return 88;
		case Reason::GpuError: return 89;
		case Reason::GpuMemory:
		case Reason::MemoryLimit: break;
	}
	return 86; // (what the launcher and its documents have always called the memory limit)
}

[[nodiscard]] constexpr const char* Name(Reason reason) {
	switch (reason) {
		case Reason::GpuStall: return "gpu-stall";
		case Reason::GpuError: return "gpu-error";
		case Reason::GpuMemory: return "gpu-memory";
		case Reason::MemoryLimit: break;
	}
	return "memory-limit";
}

// The line, with its end.
[[nodiscard]] inline std::string Line(Reason reason, long pid, long long seconds, const std::string& words) {
	constexpr size_t Most = 300;
	char             head[96];
	std::snprintf(head, sizeof(head), "v1 %s %d %ld %lld ", Name(reason), Code(reason), pid, seconds);
	std::string line = head;
	for (const char c: words) {
		if (line.size() >= Most) {
			break;
		}
		const auto u = static_cast<unsigned char>(c);
		line += u < 0x20 || u == 0x7f ? ' ' : c;
	}
	return line + "\n";
}

// Where the direct Metal renderer keeps what its guard writes. Empty: nowhere. get(name): the environment's text or null.
template <typename Get>
[[nodiscard]] std::string GuardDir(Get&& get) {
	for (const char* name: {"NPS5_PSM_GUARD_DIR", "NPS5_PSM_CACHE_DIR"}) {
		if (const char* dir = get(name); dir != nullptr && *dir != 0) {
			return dir;
		}
	}
	const char* home = get("HOME");
	return home != nullptr && *home != 0 ? std::string(home) + "/.nps5/psm" : std::string();
}

// The file. dir: what stands in for a word that is not set (empty: no file then).
template <typename Get>
[[nodiscard]] std::string Path(Get&& get, const std::string& dir) {
	if (const char* path = get("NPS5_EXIT_REASON"); path != nullptr && *path != 0) {
		return path[0] == '0' && path[1] == 0 ? std::string() : std::string(path);
	}
	return dir.empty() ? std::string() : dir + "/psm_exit.reason";
}

// A folder and every folder above it that is not there yet (as mkdir -p). The default guard folder ~/.nps5/psm is two
// levels below a HOME that may have neither. False: it is not there afterwards.
inline bool MakeDirs(const std::string& dir) {
	if (dir.empty()) {
		return false;
	}
	for (size_t at = dir.find('/', 1); ; at = dir.find('/', at + 1)) {
		const std::string part = at == std::string::npos ? dir : dir.substr(0, at);
		if (!part.empty() && part.back() != '/') {
			(void)::mkdir(part.c_str(), 0755); // (EEXIST and the like: the stat below decides)
		}
		if (at == std::string::npos) {
			break;
		}
	}
	struct stat info {};
	return ::stat(dir.c_str(), &info) == 0 && S_ISDIR(info.st_mode);
}

// The whole file is this line: nobody reads half of it. False: it cannot be written (nothing else goes wrong then).
inline bool Write(const std::string& path, const std::string& line) {
	if (path.empty()) {
		return false;
	}
	if (const auto slash = path.rfind('/'); slash != std::string::npos && slash != 0) {
		(void)MakeDirs(path.substr(0, slash));
	}
	const std::string next = path + ".new";
	const int         fd   = ::open(next.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
	if (fd < 0) {
		return false;
	}
	size_t done = 0;
	while (done < line.size()) {
		const auto n = ::write(fd, line.data() + done, line.size() - done);
		if (n <= 0) {
			break;
		}
		done += static_cast<size_t>(n);
	}
	const bool whole = ::close(fd) == 0 && done == line.size();
	return whole && ::rename(next.c_str(), path.c_str()) == 0;
}

// Right before the process leaves with Code(reason).
inline bool Say(Reason reason, const std::string& words, const std::string& path) {
	return Write(path, Line(reason, static_cast<long>(::getpid()), static_cast<long long>(::time(nullptr)), words));
}

// At the start: what an earlier process said is not this one's.
inline void Forget(const std::string& path) {
	if (!path.empty()) {
		(void)::unlink(path.c_str());
	}
}

} // namespace Hybrid::ExitReason

#endif // KYTY_HYBRID_EXITREASON_H_
