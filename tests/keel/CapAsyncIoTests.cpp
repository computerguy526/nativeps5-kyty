// Capture output through dispatch_io (capIo.h Writer::SetAsync), the os_signpost intervals of the
// recorder, and the crash guarantee: a process killed in the middle of writing leaves a file whose
// whole chunks all read back. Synthetic data only. Apple only. Standalone:
//   clang++ -std=c++20 -O1 -I../../src -I/opt/homebrew/include CapAsyncIoTests.cpp ../../src/keel/cap/capRecorder.cpp \
//     -L/opt/homebrew/lib -lzstd -o /tmp/cap_async_io_tests
// CMake target: keel_cap_async_io_tests.
#include "keel/cap/capIo.h"
#include "keel/cap/capRecorder.h"

#include "CheckMacros.h"

#include <signal.h>
#include <sys/stat.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdlib>
#include <random>

extern char** environ;
using namespace Keel::Cap;

namespace {

std::vector<uint8_t> Payload(uint64_t i) {
	const size_t         n = 200 + (i * 37) % 3000;
	std::vector<uint8_t> p(n + 8);
	for (int b = 0; b < 8; ++b) {
		p[b] = static_cast<uint8_t>(i >> (8 * b));
	}
	for (size_t k = 0; k < n; ++k) {
		p[8 + k] = static_cast<uint8_t>((i * 131 + k * 7) ^ (k >> 3));
	}
	return p;
}

bool ChecksRecord(const Record& r, uint64_t i) {
	return r.kind == Kind::Mem && r.payload == Payload(i);
}

// Writes `count` records (or forever when count == 0) to `path`.
int WriteAll(const char* path, uint64_t count, bool async, size_t chunk, size_t inflight) {
	Writer w;
	w.SetAsync(async);
	w.SetChunkTarget(chunk);
	w.SetMaxInflight(inflight);
	Header h;
	h.created_unix = 42;
	if (!w.Open(path, h)) {
		return 2;
	}
	for (uint64_t i = 0; count == 0 || i < count; ++i) {
		if (!w.Append(Kind::Mem, 0, Payload(i))) {
			return 3;
		}
	}
	return w.Close() ? 0 : 4;
}

std::vector<uint8_t> Slurp(const char* path) {
	std::vector<uint8_t> v;
	if (FILE* f = std::fopen(path, "rb")) {
		uint8_t buf[65536];
		size_t  n;
		while ((n = std::fread(buf, 1, sizeof(buf), f)) != 0) {
			v.insert(v.end(), buf, buf + n);
		}
		std::fclose(f);
	}
	return v;
}

} // namespace

int main(int argc, char** argv) {
	if (argc >= 3 && std::strcmp(argv[1], "--child") == 0) {
		const size_t chunk = argc >= 4 ? std::strtoull(argv[3], nullptr, 10) : 4096;
		return WriteAll(argv[2], 0, true, chunk, 16u << 20); // runs until killed
	}
	const std::string dir = "/private/tmp/keel_cap_async_" + std::to_string(getpid());
	mkdir(dir.c_str(), 0700);
	const std::string f1 = dir + "/a.cap", f2 = dir + "/b.cap", f3 = dir + "/c.cap";

	// ---- the bytes are identical: memory, synchronous file, dispatch_io file ----
	for (size_t chunk : {size_t(1), size_t(4096), size_t(1) << 20}) {
		Writer m;
		m.Open(nullptr, Header {});
		m.SetChunkTarget(chunk);
		for (uint64_t i = 0; i < 300; ++i) {
			m.Append(Kind::Mem, 0, Payload(i));
		}
		m.Close();
		// the same header as WriteAll (created_unix = 42) in memory:
		Writer m2;
		Header h;
		h.created_unix = 42;
		m2.Open(nullptr, h);
		m2.SetChunkTarget(chunk);
		for (uint64_t i = 0; i < 300; ++i) {
			m2.Append(Kind::Mem, 0, Payload(i));
		}
		m2.Close();
		CHECK(WriteAll(f1.c_str(), 300, false, chunk, 1u << 20) == 0);
		CHECK(WriteAll(f2.c_str(), 300, true, chunk, 1u << 20) == 0);
		CHECK(Slurp(f1.c_str()) == m2.MemoryData());
		CHECK(Slurp(f2.c_str()) == m2.MemoryData());
		Reader r;
		CHECK(r.LoadFile(f2.c_str()));
		Record rec;
		uint64_t n = 0;
		bool ok = true;
		while (r.Next(&rec)) {
			ok = ok && ChecksRecord(rec, n);
			++n;
		}
		CHECK(ok && n == 300 && !r.Truncated());
		(void)m;
	}
	// ---- throttling: the queue never holds more than the cap, nothing is lost ----
	{
		Writer w;
		w.SetAsync(true);
		w.SetChunkTarget(100000);
		w.SetMaxInflight(150000);
		CHECK(w.Open(f3.c_str(), Header {}));
		CHECK(w.AsyncActive());
		std::vector<uint8_t> big(100000);
		std::mt19937 g(9);
		for (auto& b : big) {
			b = static_cast<uint8_t>(g());
		}
		for (int i = 0; i < 60; ++i) {
			big[0] = static_cast<uint8_t>(i);
			CHECK(w.Append(Kind::Mem, 0, big));
		}
		CHECK(w.Close());
		CHECK(w.Close()); // idempotent
		Reader r;
		CHECK(r.LoadFile(f3.c_str()));
		Record rec;
		int n = 0;
		bool ok = true;
		while (r.Next(&rec)) {
			ok = ok && rec.payload.size() == 100000 && rec.payload[0] == n;
			++n;
		}
		CHECK(ok && n == 60 && !r.Truncated());
	}
	// ---- an unwritable path fails at Open in both modes; a writer can be reused ----
	{
		Writer w;
		w.SetAsync(true);
		CHECK(!w.Open("/nonexistent-dir/x.cap", Header {}));
		CHECK(!w.AsyncActive());
		CHECK(w.Open(f3.c_str(), Header {}));
		CHECK(w.Append(Kind::Note, 0, std::vector<uint8_t> {1}));
		CHECK(w.Close());
		Reader r;
		CHECK(r.LoadFile(f3.c_str()));
		Record rec;
		CHECK(r.Next(&rec) && rec.payload.size() == 1 && !r.Next(&rec) && !r.Truncated());
		// a memory writer ignores the async request
		Writer m;
		m.SetAsync(true);
		CHECK(m.Open(nullptr, Header {}) && !m.AsyncActive());
	}
	// ---- recorder with async file output: same records as the memory recorder ----
	{
		auto session = [](Recorder& rec) {
			rec.Begin();
			rec.OpenWindow();
			for (int i = 0; i < 50; ++i) {
				Buf b;
				b.U64(static_cast<uint64_t>(i));
				const auto pl = Payload(i);
				b.Bytes(pl.data(), static_cast<uint32_t>(pl.size()));
				rec.Emit(Kind::Mem, b, true);
			}
			rec.Finish();
		};
		Options om;
		om.chunk_target = 2048;
		Recorder mem(om);
		session(mem);
		Options of = om;
		of.path = f1;
		of.async_io = true;
		Recorder fa(of);
		session(fa);
		{
			auto a = Slurp(f1.c_str());
			if (a != mem.MemoryData()) {
				std::printf("async file %zu bytes, memory %zu bytes\n", a.size(), mem.MemoryData().size());
				Reader ra, rb;
				ra.LoadMemory(a);
				rb.LoadMemory(mem.MemoryData());
				Record xa, xb;
				for (int i = 0; i < 100; ++i) {
					const bool ha = ra.Next(&xa), hb = rb.Next(&xb);
					if (!ha || !hb || xa.kind != xb.kind || xa.payload != xb.payload || xa.thread != xb.thread) {
						std::printf("differ at %d (%d %d) kinds %d %d threads %u %u sizes %zu %zu\n", i, ha, hb, int(xa.kind), int(xb.kind), xa.thread, xb.thread, xa.payload.size(), xb.payload.size());
						break;
					}
				}
			}
		}
		CHECK(Slurp(f1.c_str()) == mem.MemoryData());
		of.async_io = false;
		Recorder fs(of);
		session(fs);
		CHECK(Slurp(f1.c_str()) == mem.MemoryData());
	}
	// ---- os_signpost intervals: balanced, one per frame plus the window ----
	{
		Options o;
		o.frames = 3;
		Recorder rec(o);
		rec.Begin();
		CHECK(rec.SignpostsBegun() == 0);
		rec.OpenWindow();
		CHECK(rec.SignpostsBegun() == 2 && rec.SignpostsEnded() == 0); // window + first frame
		rec.FrameMarker();
		CHECK(rec.SignpostsBegun() == 3 && rec.SignpostsEnded() == 1);
		rec.FrameMarker();
		CHECK(rec.SignpostsBegun() == 4 && rec.SignpostsEnded() == 2);
		rec.FrameMarker(); // the third closes the window
		CHECK(rec.Finished());
		CHECK(rec.SignpostsBegun() == rec.SignpostsEnded());
		CHECK(rec.SignpostsBegun() == 1 + 1 + 3);
		rec.Finish();
		CHECK(rec.SignpostsBegun() == 5); // idempotent
		// a recorder that never opened its window made none
		Recorder idle({});
		idle.Begin();
		idle.FrameMarker();
		idle.Finish();
		CHECK(idle.SignpostsBegun() == 0 && idle.SignpostsEnded() == 0);
	}
	// ---- killed mid-write: whole chunks read back, in order, nothing corrupt before the cut ----
	{
		std::mt19937 rng(7);
		int trials_with_data = 0, trials_cut = 0, best = 0;
		for (int trial = 0; trial < 24; ++trial) {
			unlink(f1.c_str());
			pid_t pid = 0;
			const std::string chunk = trial % 2 == 0 ? "4096" : "4194304"; // small chunks, and chunks too big for one write
			char*             args[]  = {argv[0], const_cast<char*>("--child"), const_cast<char*>(f1.c_str()),
			                             const_cast<char*>(chunk.c_str()), nullptr};
			CHECK(posix_spawn(&pid, argv[0], nullptr, nullptr, args, environ) == 0);
			usleep(static_cast<useconds_t>(4000 + rng() % 60000));
			kill(pid, SIGKILL);
			int status = 0;
			waitpid(pid, &status, 0);
			CHECK(WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL);
			Reader r;
			if (!r.LoadFile(f1.c_str())) {
				continue; // killed before the header reached the file
			}
			Record rec;
			uint64_t n = 0;
			bool ok = true;
			while (r.Next(&rec)) {
				ok = ok && ChecksRecord(rec, n);
				++n;
			}
			CHECK(ok);
			trials_with_data += n > 0;
			trials_cut += r.Truncated();
			best = std::max<int>(best, static_cast<int>(n));
			CHECK(r.Hdr().created_unix == 0 || r.Hdr().created_unix == 42);
		}
		std::printf("kill test: %d trials with data, %d cut mid-chunk, best %d records\n", trials_with_data,
		            trials_cut, best);
		CHECK(trials_with_data >= 6);
		CHECK(best > 100);
	}
	// ---- a dispatch_io file cut at any byte (what a power loss could leave) reads as a clean prefix ----
	{
		CHECK(WriteAll(f2.c_str(), 400, true, 3000, 1u << 20) == 0);
		const auto full = Slurp(f2.c_str());
		uint64_t   last = 0;
		bool       mono = true, sawcut = false;
		for (size_t cut = kHeaderSize; cut < full.size(); cut += 211) {
			CHECK(truncate(f2.c_str(), static_cast<off_t>(cut)) == 0);
			Reader r;
			CHECK(r.LoadFile(f2.c_str()));
			Record rec;
			uint64_t n = 0;
			bool ok = true;
			while (r.Next(&rec)) {
				ok = ok && ChecksRecord(rec, n);
				++n;
			}
			CHECK(ok);
			mono = mono && n >= last;
			last = n;
			sawcut = sawcut || r.Truncated();
		}
		CHECK(mono && sawcut);
	}
	for (const auto& f : {f1, f2, f3}) {
		unlink(f.c_str());
	}
	rmdir(dir.c_str());
	TEST_DONE("keel cap async io");
}
