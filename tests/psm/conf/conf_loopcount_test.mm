// psm-src: tests/psm/conf/conf_host.mm
// NPS5_PSM_BOUNDS=1 bounds the loops of every kernel, and NPS5_PSM_LOOP_COUNT=1 says in the log whether a thread ever came to
// the bound (psm_loops.h): not in small dispatches; in large ones, where the bound is made tiny, all the threads whose result
// is another one. Own process: the words are read once.
#include "conf/conf_case.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fcntl.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>
using namespace Conf;

static const bool g_env = [] {
	setenv("NPS5_PSM_SHADER_OPT", "12591", 1); // (NPS5_PSM_FAST's: none of the bounds' bits)
	setenv("NPS5_PSM_BOUNDS", "1", 1);
	setenv("NPS5_PSM_LOOP_COUNT", "1", 1);
	setenv("NPS5_PSM_DISPATCH_WORK", "1", 1); // 2^20 words
	setenv("NPS5_PSM_PERF_EVERY", "10", 1);   // frames between two reports
	return true;
}();

namespace {

// The log while this lives.
class Log {
public:
	Log() {
		const char* tmp = std::getenv("TMPDIR");
		m_path          = std::string(tmp != nullptr ? tmp : "/tmp") + "/conf_loopcount_" + std::to_string(getpid());
		std::fflush(stderr);
		m_old         = dup(2);
		const int out = open(m_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_APPEND, 0644);
		dup2(out, 2);
		close(out);
	}
	~Log() {
		std::fflush(stderr);
		dup2(m_old, 2);
		close(m_old);
		unlink(m_path.c_str());
	}
	// Its last line that begins like this.
	std::string Last(const std::string& head) const {
		std::fflush(stderr);
		std::string all, found;
		if (FILE* in = std::fopen(m_path.c_str(), "r"); in != nullptr) {
			char   buffer[4096];
			size_t n = 0;
			while ((n = std::fread(buffer, 1, sizeof buffer, in)) > 0) all.append(buffer, n);
			std::fclose(in);
		}
		for (size_t pos = 0; pos < all.size();) {
			const auto end  = std::min(all.find('\n', pos), all.size());
			const auto line = all.substr(pos, end - pos);
			if (line.rfind(head, 0) == 0) found = line;
			pos = end + 1;
		}
		return found;
	}

private:
	std::string m_path;
	int         m_old = -1;
};

int OpenScreen() {
	constexpr uint32_t Wide = 1280, High = 720;
	const uint64_t     attribute = Alloc(128, 16), list = Alloc(64, 16);
	for (int i = 0; i < 2; i++) HostAs<uint64_t>(list)[i * 4] = Alloc(1408ull * 768 * 4, 65536);
	CpuWrote(list, 64);
	using OpenFn    = int (*)(int, int, int, const void*);
	using SetAttr   = void (*)(uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint64_t, uint32_t, uint64_t);
	using Register  = int (*)(int, int, int, uint64_t, int, uint64_t, int, uint64_t);
	const auto open = reinterpret_cast<OpenFn>(Entry("VideoOutOpen"));
	const auto attr = reinterpret_cast<SetAttr>(Entry("VideoOutSetBufferAttribute2"));
	const auto reg  = reinterpret_cast<Register>(Entry("VideoOutRegisterBuffers2"));
	if (open == nullptr || attr == nullptr || reg == nullptr) return 0;
	const int handle = open(255, 0, 0, nullptr);
	attr(attribute, 0x8000000022000000ull, 0, Wide, High, 0, 0, 0);
	return reg(handle, 0, 0, list, 2, attribute, 0, 0) == 0 ? handle : 0;
}

// Enough frames for a report. Each is one small dispatch and a flip.
void Frames(int screen, uint64_t out) {
	for (uint32_t k = 0; k < 24; k++) {
		Cmd c;
		c.Cs(CONF_CS(cs_loop), W(BufferSharp(out, 4, 64, F32_UINT)), 64, 1, 1, 1);
		c.Dispatch(1, 1, 1);
		c.w.insert(c.w.end(), {0xc004105cu, static_cast<uint32_t>(screen), k & 1u, 1u, k, 0u});
		PSM_CHECK(SubmitAndWait(c.w));
		std::this_thread::sleep_for(std::chrono::milliseconds(5));
	}
	std::this_thread::sleep_for(std::chrono::milliseconds(200));
}

// cs_loop on `groups` groups of 64 (thread i of a group needs i rounds): how many of the first group's threads are right.
uint32_t Right(uint32_t groups, bool gpu) {
	const uint64_t dst = Alloc(groups * 256, 256, 0xcc);
	const uint32_t counts[4] {groups, 1, 1, 0};
	Cmd            c;
	uint64_t       args = 0;
	if (gpu) { // only the GPU knows the groups
		args = Alloc(16, 256);
		c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(Upload(counts, sizeof counts), 4, 4, F32_UINT)), W(BufferSharp(args, 4, 4, F32_UINT)), {0u}}), 64, 1, 1, 1);
		c.Dispatch(1, 1, 1);
		c.Barrier();
	}
	c.Cs(CONF_CS(cs_loop), W(BufferSharp(dst, 4, groups * 64, F32_UINT)), 64, 1, 1, 1);
	if (gpu) {
		c.DispatchIndirect(args);
	} else {
		c.Dispatch(groups, 1, 1);
	}
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(dst, groups * 256);
	uint32_t right = 0;
	for (uint32_t i = 0; i < 64; i++) right += HostAs<uint32_t>(dst)[i] == i * (i + 1) / 2 ? 1 : 0;
	return right;
}

uint64_t ThreadsOut(const std::string& line) {
	const std::string head = "ran out: threads ";
	const auto        at   = line.find(head);
	return at == std::string::npos ? ~uint64_t {0} : std::strtoull(line.c_str() + at + head.size(), nullptr, 10);
}

} // namespace

PSM_TEST(loops_that_ran_out_are_counted) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	PSM_CHECK(g_env);
	const int screen = OpenScreen();
	PSM_CHECK(screen > 0);
	if (screen <= 0) return;
	const uint64_t out = Alloc(256, 256);
	std::string    none, some, kernel, more;
	uint32_t       right = 0, right_gpu = 0;
	{
		Log log;
		PSM_EQ(Right(1, false), 64u); // within the bound
		Frames(screen, out);
		none  = log.Last("[psm] loops: ran out");
		right = Right(16, false); // over it
		Frames(screen, out);
		some      = log.Last("[psm] loops: ran out");
		kernel    = log.Last("[psm] loops:   cs");
		right_gpu = Right(16, true);
		Frames(screen, out);
		more = log.Last("[psm] loops: ran out");
	}
	const auto say = [](const char* what, const std::string& line) {
		PsmTest::Checks()++;
		PsmTest::Fail(__FILE__, __LINE__, (std::string(what) + ": '" + line + "'").c_str());
	};
	if (ThreadsOut(none) != 0) say("small dispatches", none);
	PSM_CHECK(right >= 2 && right < 64 && right_gpu == right); // (NPS5_PSM_BOUNDS alone bounds them, whoever knows the size)
	// Every thread whose result is another one ran out; one a group may have come to its end with the last of its budget. (A
	// thread of the GPU may be two of the program's, i and i + 32, and goes on as long as either.)
	const uint64_t first = ThreadsOut(some), second = ThreadsOut(more);
	const auto     fits  = [&](uint64_t n, uint64_t dispatches) {
		for (const uint64_t in_group: {64, 32}) {
			const uint64_t out_of_them = dispatches * 16 * std::min<uint64_t>(in_group, 64 - right);
			if (n >= out_of_them && n <= out_of_them + dispatches * 16) return true;
		}
		return false;
	};
	const std::string seen = " (right in a group: " + std::to_string(right) + ")";
	if (!fits(first, 1)) say("large dispatch", some + seen);
	if (!fits(second, 2) || second != 2 * first) say("large dispatch, the GPU's size", more + seen);
	if (some.find(" in 1 of ") == std::string::npos) say("one kernel", some);
	if (kernel.find(" RAN OUT: threads ") == std::string::npos) say("its name", kernel);
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
