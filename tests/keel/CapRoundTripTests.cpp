// Keel capture: recorder at the KytyGpuApi edge -> file -> replayer -> recorder again. Synthetic
// sessions against a fake GPU library only. arm64 macOS. Standalone:
//   clang++ -std=c++20 -O1 -I../../src -I/opt/homebrew/include CapRoundTripTests.cpp \
//     ../../src/keel/cap/capRecorder.cpp ../../src/keel/cap/capApi.cpp ../../src/keel/cap/capReplay.cpp \
//     -L/opt/homebrew/lib -lzstd -o /tmp/cap_roundtrip_tests
// CMake target: keel_cap_roundtrip_tests.
#include "FakeGpuLib.h"
#include "CheckMacros.h"

#include "keel/cap/capHook.h"
#include "keel/cap/capRecorder.h"
#include "keel/cap/capReplay.h"

#include <sys/mman.h>

#include <atomic>
#include <set>
#include <map>
#include <thread>

using namespace Keel::Cap;

namespace {

constexpr uint64_t kBias = 0x100'0000'0000ull;
constexpr uint64_t kG1   = 0x2'0000'0000ull; // aliased, 4 blocks of 16 KiB
constexpr uint64_t kG2   = 0x3'0000'0000ull; // no alias
constexpr uint64_t kBlk  = 16384;

struct TestHost {
	RangeTable rt;
	int logs = 0, adds = 0, dels = 0, delivers = 0, protects = 0, queries = 0;
	KytyGpuHostInfo info {};
	KytyGpuHostCallbacks cb {};
	TestHost() {
		info.struct_size       = sizeof(info);
		info.flags             = KYTY_GPU_HOST_HOSTED_MEMORY | KYTY_GPU_HOST_MAIN_QUEUE;
		info.guest_bias        = kBias;
		info.guest_lo          = 0x1'0000'0000ull;
		info.guest_hi          = 0x10'0000'0000ull;
		info.host_page_size    = 16384;
		info.tracker_page_size = 4096;
		cb.struct_size = sizeof(cb);
		cb.abi_version = KYTY_GPU_ABI_VERSION;
		cb.user        = this;
		cb.log         = [](void* u, int, const char*) { static_cast<TestHost*>(u)->logs++; };
		cb.add_gpu_event = [](void* u, int64_t, uint32_t, int64_t, void*) {
			static_cast<TestHost*>(u)->adds++;
			return 0;
		};
		cb.delete_gpu_event = [](void* u, int64_t, uint32_t, int64_t) {
			static_cast<TestHost*>(u)->dels++;
			return 0;
		};
		cb.deliver_event = [](void* u, uint32_t, int64_t, uint64_t) {
			static_cast<TestHost*>(u)->delivers++;
		};
		cb.query_memory = [](void* u, uint64_t a, uint64_t* b, uint64_t* s, uint32_t* f, const void** al) {
			auto* t = static_cast<TestHost*>(u);
			t->queries++;
			uint64_t base;
			const RangeTable::R* r;
			if (!t->rt.Find(a, &base, &r)) {
				return -1;
			}
			*b = base;
			*s = r->size;
			*f = r->flags;
			*al = r->alias;
			return 0;
		};
		cb.host_info = [](void* u) -> const KytyGpuHostInfo* { return &static_cast<TestHost*>(u)->info; };
		cb.protect_guest = [](void* u, uint64_t, uint64_t, uint32_t) {
			static_cast<TestHost*>(u)->protects++;
			return 0;
		};
		cb.run_on_main_thread = [](void*, void (*)(void*), void*, int) { return -1; };
		cb.call_guest = [](void*, uint64_t f, const uint64_t*) { return f ^ 0x55; };
		cb.request_exit = [](void*, int) {};
	}
};

uint8_t* Alloc(size_t n) {
	void* p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
	return static_cast<uint8_t*>(p);
}

// The "game" side of a session, driven through whatever table it is handed.
struct Session {
	const KytyGpuApi* api;
	TestHost&         host;
	uint8_t*          buf1;
	void Run(bool with_shutdown = true) {
		CHECK(api->init(&host.cb) == 0);
		host.rt.Register(kG1, 4 * kBlk, KYTY_GPU_MEMORY_GPU_READ, buf1);
		CHECK(api->register_memory(kG1, 4 * kBlk, KYTY_GPU_MEMORY_GPU_READ, buf1) == 0);
		host.rt.Register(kG2, kBlk, KYTY_GPU_MEMORY_GPU_WRITE, nullptr);
		CHECK(api->register_memory(kG2, kBlk, KYTY_GPU_MEMORY_GPU_WRITE, nullptr) == 0);
		CHECK(api->start_graphics() == 0);
		CHECK(api->guest_ready() == 0);
		auto* sum = reinterpret_cast<uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
		                                          uint64_t, uint64_t, uint64_t, uint64_t, uint64_t)>(
		    api->nid_entry("NID_SUM"));
		auto* fp    = reinterpret_cast<void (*)(double, double, uint64_t)>(api->nid_entry("NID_FP"));
		auto* frame = reinterpret_cast<void (*)()>(api->nid_entry("NID_FRAME"));
		CHECK(sum(1, 2, 3, 4, 5, 6, 7, 8, 9, 10) == 1 + 4 + 9 + 20 + 35 + 66 + 91 + 136 + 171 + 230);
		fp(1.5, -2.25, 77);
		// the front end reads guest bytes
		Keel::Cap::NoteGuestRead(kG1 + 100, buf1 + 100, 64);
		Keel::Cap::NoteGuestRead(kG1 + 100, buf1 + 100, 64); // same bytes: deduped
		buf1[110] ^= 0xff;
		Keel::Cap::NoteGuestRead(kG1 + 100, buf1 + 100, 64); // changed: recorded again
		KytyGpuPacket pkt {};
		pkt.addr   = reinterpret_cast<uint32_t*>(kG1 + 16);
		pkt.dw_num = 4;
		pkt.flags  = 1;
		CHECK(api->submit_dcb(&pkt) == 0);
		pkt.addr = reinterpret_cast<uint32_t*>(kG1 + 2 * kBlk + 32);
		CHECK(api->submit_acb(2, &pkt) == 2);
		frame();
		sum(100, 0, 0, 0, 0, 0, 0, 0, 0, 1);
		frame();
		CHECK(api->handle_fault(kG1 + 4096, 1) == 1);
		CHECK(api->handle_fault(kG1 + 8192, 0) == 0);
		CHECK(api->invalidate_memory(kG1, 4096) == 0);
		CHECK(api->protect_memory(kG1, kBlk, 3) == 0);
		CHECK(api->discard_memory(kG2, 8192) == 1);
		CHECK(api->unregister_memory(kG1 + kBlk, kBlk) == 0);
		host.rt.Cut(kG1 + kBlk, kBlk);
		if (with_shutdown) {
			api->shutdown();
		}
	}
};

void Fill(uint8_t* b) {
	for (uint64_t blk : {0ull, 2ull}) { // blocks 1 and 3 stay zero
		for (uint64_t i = 0; i < kBlk; ++i) {
			b[blk * kBlk + i] = static_cast<uint8_t>((i * 7 + blk * 13 + 1) | 1);
		}
	}
}

std::vector<uint8_t> RecordA(std::vector<uint64_t>* trace, Options opt = {}) {
	uint8_t* b1 = Alloc(4 * kBlk);
	Fill(b1);
	auto  real = Fake::Api();
	opt.path.clear();
	const KytyGpuApi* api = WrapApi(&real, opt, g_test_slots, 3);
	TestHost          host;
	Session           s {api, host, b1};
	s.Run();
	if (trace != nullptr) {
		*trace = Fake::g.trace;
	}
	std::vector<uint8_t> bytes = ActiveRecorder()->MemoryData();
	Unwrap();
	munmap(b1, 4 * kBlk);
	return bytes;
}

struct Counts {
	uint64_t by[32] = {};
	uint64_t n = 0;
};
Counts Count(const std::vector<uint8_t>& bytes) {
	Counts c;
	Reader r;
	CHECK(r.LoadMemory(bytes));
	Record rec;
	while (r.Next(&rec)) {
		++c.n;
		c.by[static_cast<uint16_t>(rec.kind)]++;
	}
	CHECK(!r.Truncated());
	return c;
}
uint64_t K(const Counts& c, Kind k) {
	return c.by[static_cast<uint16_t>(k)];
}

// ---- probes for InvokeWithRegs ----
uint64_t g_probe[16];
double   g_probe_d[2];
extern "C" uint64_t Probe(uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3, uint64_t a4, uint64_t a5,
                          uint64_t a6, uint64_t a7, uint64_t s0, uint64_t s1, double d0, double d1) {
	g_probe[0] = a0; g_probe[1] = a1; g_probe[2] = a2; g_probe[3] = a3;
	g_probe[4] = a4; g_probe[5] = a5; g_probe[6] = a6; g_probe[7] = a7;
	g_probe[8] = s0; g_probe[9] = s1;
	g_probe_d[0] = d0; g_probe_d[1] = d1;
	return a0 ^ a7 ^ s1;
}

} // namespace

int main() {
	// Call records of the submit exports are skipped on replay (SubmitDcb/SubmitAcb records carry them)
	CHECK(IsDuplicateSubmitExport("gSRnr79F8tQ", ""));
	CHECK(IsDuplicateSubmitExport("AhGvpITrf4M", ""));
	CHECK(IsDuplicateSubmitExport("UglJIZjGssM", ""));
	CHECK(IsDuplicateSubmitExport("x", "AgcDriverSubmitAcb"));
	CHECK(IsDuplicateSubmitExport("x", "AgcDriverSubmitDcb"));
	CHECK(!IsDuplicateSubmitExport("x", "AgcDriverSubmitFlip"));
	CHECK(!IsDuplicateSubmitExport("", ""));
	CHECK(!SkipAllCallsFromEnv(nullptr) && !SkipAllCallsFromEnv("") && !SkipAllCallsFromEnv("0"));
	CHECK(SkipAllCallsFromEnv("1") && SkipAllCallsFromEnv("yes") && SkipAllCallsFromEnv("00"));
	CHECK(!CallAllowed(nullptr, "n", "AgcCreateShader") && !CallAllowed("", "n", "AgcCreateShader"));
	CHECK(CallAllowed("Shader", "n", "AgcCreateShader") && CallAllowed("x,Shader", "n", "AgcCreateShader"));
	CHECK(CallAllowed("abc", "xabcx", "f") && !CallAllowed("Flip,Draw", "n", "AgcCreateShader") && !CallAllowed(",,", "n", "f"));
	{
		ReplayStats z;
		CHECK(z.calls_skipped == 0);
		CHECK(z.calls_skipped_submit == 0);
	}
	// ---- the register-level call helper ----
	{
		uint64_t regs[9] = {10, 11, 12, 13, 14, 15, 16, 17, 0};
		uint64_t stack[8] = {100, 101, 102, 103, 104, 105, 106, 107};
		double   dv[8]    = {2.5, -4.0, 0, 0, 0, 0, 0, 0};
		uint64_t d[8];
		std::memcpy(d, dv, sizeof(d));
		const uint64_t r = InvokeWithRegs(reinterpret_cast<const void*>(&Probe), regs, stack, d);
		CHECK(r == (10 ^ 17 ^ 101));
		bool ok = true;
		for (int i = 0; i < 8; ++i) {
			ok = ok && g_probe[i] == uint64_t(10 + i);
		}
		CHECK(ok);
		CHECK(g_probe[8] == 100 && g_probe[9] == 101);
		CHECK(g_probe_d[0] == 2.5 && g_probe_d[1] == -4.0);
	}

	// ---- record a session; look at what it holds ----
	std::vector<uint64_t> traceA;
	const auto            A = RecordA(&traceA);
	{
		const Counts c = Count(A);
		CHECK(K(c, Kind::Init) == 1 && K(c, Kind::StartGraphics) == 1 && K(c, Kind::Shutdown) == 1);
		CHECK(K(c, Kind::Register) == 2 && K(c, Kind::Unregister) == 1 && K(c, Kind::Protect) == 1);
		CHECK(K(c, Kind::Invalidate) == 1 && K(c, Kind::Discard) == 1 && K(c, Kind::Fault) == 2);
		CHECK(K(c, Kind::SubmitDcb) == 1 && K(c, Kind::SubmitAcb) == 1);
		CHECK(K(c, Kind::Call) == 5);  // sum, fp, frame, sum, frame
		CHECK(K(c, Kind::Frame) == 2);
		CHECK(K(c, Kind::Mem) == 2 + 2);  // two dumped blocks, two distinct reads
		CHECK(K(c, Kind::End) == 1);
		CHECK(K(c, Kind::GuestReady) == 1);
		CHECK(K(c, Kind::HostLog) == 0 && K(c, Kind::HostQuery) >= 2 && K(c, Kind::HostDeliver) == 1);
		CHECK(K(c, Kind::HostAddEvent) == 1 && K(c, Kind::HostDelEvent) == 1);
		CHECK(K(c, Kind::HostProtect) >= 1);
		// Init carries the NID table
		Reader r;
		r.LoadMemory(A);
		Record rec;
		bool saw_init = false;
		while (r.Next(&rec)) {
			if (rec.kind == Kind::Init) {
				Cur cu = rec.Reader();
				CHECK(cu.U32() == KYTY_GPU_ABI_VERSION);
				cu.U32();
				CHECK(cu.U32() == KYTY_GPU_POINTERS_GUEST);
				cu.U32();
				CHECK(cu.U64() == kBias);
				saw_init = true;
			}
		}
		CHECK(saw_init);
	}

	// ---- recorded Call records hold the raw registers ----
	{
		Reader r;
		r.LoadMemory(A);
		Record rec;
		bool   first = true, ok = false;
		while (r.Next(&rec)) {
			if (rec.kind == Kind::Call && first) {
				first = false;
				Cur c = rec.Reader();
				ok = c.U32() == 0;
				for (uint64_t i = 1; i <= 8; ++i) {
					ok = ok && c.U64() == i;
				}
				c.U64(); // x8
				ok = ok && c.U64() == 9 && c.U64() == 10; // the two stack arguments
			}
		}
		CHECK(ok);
	}

	// ---- replay -> record again: byte identical, and the library sees the same calls ----
	{
		auto  real = Fake::Api();
		Options opt;
		opt.dump_budget = 0; // the replay re-records the capture's own dump records
		const KytyGpuApi* api = WrapApi(&real, opt, g_test_slots, 3);
		Reader in;
		CHECK(in.LoadMemory(A));
		ReplayStats st;
		const int rc = Replay(in, api, {}, &st);
		if (rc != 0) {
			std::fputs(FormatStats(st).c_str(), stdout);
		}
		CHECK(rc == 0 && st.mismatches == 0);
		CHECK(st.calls == 5 && st.submits == 2 && st.faults == 2 && st.frames == 2);
		CHECK(st.mem_bytes > 0);
		std::vector<uint8_t> B = ActiveRecorder()->MemoryData();
		Unwrap();
		CHECK(B == A);
		if (B != A) {
			std::printf("A %zu bytes, B %zu bytes\n", A.size(), B.size());
			Reader ra, rb;
			ra.LoadMemory(A);
			rb.LoadMemory(B);
			Record xa, xb;
			for (int i = 0;; ++i) {
				const bool ha = ra.Next(&xa), hb = rb.Next(&xb);
				if (!ha || !hb) {
					std::printf("end at %d (%d %d)\n", i, ha, hb);
					break;
				}
				if (xa.kind != xb.kind || xa.payload != xb.payload || xa.thread != xb.thread) {
					std::printf("record %d: A %s t%u %zu bytes, B %s t%u %zu bytes\n", i, KindName(uint16_t(xa.kind)),
					            xa.thread, xa.payload.size(), KindName(uint16_t(xb.kind)), xb.thread, xb.payload.size());
				}
			}
		}
		CHECK(Fake::g.trace == traceA);
	}

	// ---- a replay into a library that answers differently is reported ----
	{
		auto real = Fake::Api();
		real.submit_dcb = [](const KytyGpuPacket*) { return -7; };
		Reader in;
		in.LoadMemory(A);
		ReplayStats st;
		CHECK(Replay(in, &real, {}, &st) == 1);
		CHECK(st.mismatches >= 1 && !st.problems.empty());
		Reader in2;
		in2.LoadMemory(A);
		ReplayStats st2;
		ReplayOptions stop;
		stop.stop_on_error = true;
		CHECK(Replay(in2, &real, stop, &st2) == 1);
		CHECK(st2.records < st.records);
	}

	// ---- KEEL_REPLAY_SKIP_CALLS: every Call record is skipped and counted, the rest replays ----
	{
		auto real = Fake::Api();
		Reader in;
		CHECK(in.LoadMemory(A));
		setenv("KEEL_REPLAY_SKIP_CALLS", "1", 1);
		ReplayStats st;
		Replay(in, &real, {}, &st);
		unsetenv("KEEL_REPLAY_SKIP_CALLS");
		CHECK(st.calls == 0 && st.calls_skipped == 5 && st.submits == 2 && st.frames == 2);
		CHECK(FormatStats(st).find("skipped calls 5") != std::string::npos);
	}

	// ---- KEEL_REPLAY_NO_MAIN_QUEUE: the host info the library sees has no main-queue flag ----
	{
		auto  real = Fake::Api();
		Options opt;
		opt.dump_budget = 0;
		const KytyGpuApi* api = WrapApi(&real, opt, g_test_slots, 3);
		Reader in;
		CHECK(in.LoadMemory(A));
		setenv("KEEL_REPLAY_NO_MAIN_QUEUE", "1", 1);
		ReplayStats st;
		const int rc = Replay(in, api, {}, &st);
		unsetenv("KEEL_REPLAY_NO_MAIN_QUEUE");
		std::vector<uint8_t> B = ActiveRecorder()->MemoryData();
		Unwrap();
		CHECK(rc == 0 && st.mismatches == 0);
		CHECK(B != A); // only the recorded host flags differ
	}

	// ---- run_on_main: the library's main-queue job runs through the option; without it -1 ----
	for (int with = 0; with < 2; ++with) {
		auto real = Fake::Api();
		Fake::g_probe_main = true;
		Reader in;
		CHECK(in.LoadMemory(A));
		ReplayOptions ro;
		if (with != 0) {
			ro.run_on_main = [](void (*fn)(void*), void* a, int) {
				fn(a);
				return 0;
			};
		}
		ReplayStats st;
		Replay(in, &real, ro, &st);
		Fake::g_probe_main = false;
		CHECK(st.cb_main == 1);
		CHECK(with != 0 ? (Fake::g.main_rc == 0 && Fake::g.main_ran == 1) : (Fake::g.main_rc == -1 && Fake::g.main_ran == 0));
	}

	{
		int ran = 0;
		CHECK(DispatchOnMainQueue([](void* a) { ++*static_cast<int*>(a); }, &ran, 1) == 0 && ran == 1); // main thread: inline
	}

	// ---- keelreview 12-13: a Mem record whose range wraps past 2^64 is a problem, not a write through an unmapped pointer ----
	{
		Reader src;
		CHECK(src.LoadMemory(A));
		Writer w;
		Header h;
		w.Open(nullptr, h);
		Record r;
		while (src.Next(&r)) {
			if (r.kind == Kind::End) {
				continue;
			}
			w.Append(r.kind, r.thread, r.payload);
		}
		Buf b;
		b.U64(0xffffffffffffc000ull);
		std::vector<uint8_t> bytes(0x8000, 0x5a);
		b.Bytes(bytes.data(), static_cast<uint32_t>(bytes.size()));
		w.Append(Kind::Mem, 0, b.Data());
		Buf sub; // a submit whose dw_num runs past its words
		sub.U64(0x40000000ull);
		sub.U32(1000);
		sub.U8(0);
		const uint32_t two[2] = {0x80000000u, 0x80000000u};
		sub.Bytes(two, sizeof(two));
		sub.I32(0);
		w.Append(Kind::SubmitDcb, 0, sub.Data());
		Buf counts; // a counts-only submit (no words) over memory no record mapped
		counts.U64(0x3fff00000000ull);
		counts.U32(4096);
		counts.U8(0);
		counts.Bytes(nullptr, 0);
		counts.I32(0);
		w.Append(Kind::SubmitDcb, 0, counts.Data());
		w.Close();
		auto real = Fake::Api();
		Reader in;
		CHECK(in.LoadMemory(w.MemoryData()));
		ReplayStats st;
		Replay(in, &real, {}, &st);
		bool said = false;
		for (const auto& p : st.problems) {
			said = said || p.find("cannot map guest memory for Mem") != std::string::npos;
		}
		CHECK(said);
		bool short_words = false;
		for (const auto& p : st.problems) {
			short_words = short_words || p.find("fewer words than its dw_num") != std::string::npos;
		}
		CHECK(short_words);
		bool outside = false;
		for (const auto& p : st.problems) {
			outside = outside || p.find("counts-only submit outside") != std::string::npos;
		}
		CHECK(outside);
		CHECK(st.submits == 2); // only capture A's two submits reached the library
	}

	// ---- a truncated capture replays its prefix and says so ----
	{
		std::vector<uint8_t> cut(A.begin(), A.begin() + A.size() * 6 / 10);
		// chunks are 1 MiB: the whole session is one chunk, so a cut loses all of it; use small chunks
		Options o;
		o.chunk_target = 200;
		std::vector<uint64_t> t;
		const auto small = RecordA(&t, o);
		std::vector<uint8_t> part(small.begin(), small.begin() + small.size() * 6 / 10);
		auto real = Fake::Api();
		Reader in;
		CHECK(in.LoadMemory(part));
		ReplayStats st;
		CHECK(Replay(in, &real, {}, &st) == 1);
		CHECK(st.truncated);
		CHECK(st.records > 3 && st.records < Count(small).n);
		CHECK(st.init_result == 0);
	}

	// ---- chunked output reads back the same records as one big chunk ----
	{
		Options o;
		o.chunk_target = 64;
		std::vector<uint64_t> t;
		const auto small = RecordA(&t, o);
		CHECK(Count(small).n == Count(A).n);
		CHECK(t == traceA);
	}

	// ---- window: skip 1 frame, record 2 ----
	{
		uint8_t* b1 = Alloc(4 * kBlk);
		Fill(b1);
		auto real = Fake::Api();
		Options o;
		o.frames = 2;
		o.skip   = 1;
		const KytyGpuApi* api = WrapApi(&real, o, g_test_slots, 3);
		TestHost host;
		CHECK(api->init(&host.cb) == 0);
		host.rt.Register(kG1, 4 * kBlk, 1, b1);
		api->register_memory(kG1, 4 * kBlk, 1, b1);
		api->start_graphics();
		auto* sum   = reinterpret_cast<uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
		                                            uint64_t, uint64_t, uint64_t, uint64_t)>(api->nid_entry("NID_SUM"));
		auto* frame = reinterpret_cast<void (*)()>(api->nid_entry("NID_FRAME"));
		CHECK(!ActiveRecorder()->WindowOpen()); // skip > 0: not at start_graphics
		sum(1, 0, 0, 0, 0, 0, 0, 0, 0, 0);       // before the window
		frame();                                  // frame 1: opens the window afterwards
		CHECK(ActiveRecorder()->WindowOpen());
		sum(2, 0, 0, 0, 0, 0, 0, 0, 0, 0);       // recorded
		frame();                                  // frame 2
		sum(3, 0, 0, 0, 0, 0, 0, 0, 0, 0);       // recorded
		CHECK(!ActiveRecorder()->Finished());
		frame();                                  // frame 3: closes
		CHECK(ActiveRecorder()->Finished());
		sum(4, 0, 0, 0, 0, 0, 0, 0, 0, 0);       // after the window: not recorded, still works
		CHECK(Fake::g.sum == 1 + 2 + 3 + 4);
		auto bytes = ActiveRecorder()->MemoryData();
		Unwrap();
		const Counts c = Count(bytes);
		CHECK(K(c, Kind::Call) == 4);   // sum(2), frame, sum(3), frame
		CHECK(K(c, Kind::Frame) == 2);
		CHECK(K(c, Kind::End) == 1);
		CHECK(K(c, Kind::Register) == 1 && K(c, Kind::Init) == 1); // lifecycle is always recorded
		CHECK(K(c, Kind::Mem) == 2);    // the dump when the window opened
		Reader r;
		r.LoadMemory(bytes);
		CHECK(r.Hdr().frames == 2 && r.Hdr().skip == 1);
		munmap(b1, 4 * kBlk);
	}

	// ---- dump budget and read caps ----
	{
		for (uint64_t budget : {uint64_t(0), uint64_t(16384), uint64_t(1) << 20}) {
			Options o;
			o.dump_budget = budget;
			const auto bytes = RecordA(nullptr, o);
			Reader r;
			r.LoadMemory(bytes);
			Record rec;
			uint64_t dumped = 0;
			int notes = 0;
			bool first_mem_is_block0 = false, seen = false;
			while (r.Next(&rec)) {
				if (rec.kind == Kind::Mem) {
					Cur c = rec.Reader();
					const uint64_t addr = c.U64();
					uint32_t n;
					c.Bytes(&n);
					if (n >= kBlk) {
						dumped += n;
						if (!seen) {
							first_mem_is_block0 = addr == kG1;
							seen = true;
						}
					}
				}
				notes += rec.kind == Kind::Note;
			}
			if (budget == 0) {
				CHECK(dumped == 0 && notes == 0);
			} else if (budget == 16384) {
				CHECK(dumped == 16384 && first_mem_is_block0);
			} else {
				CHECK(dumped == 2 * 16384 && notes == 1);
			}
		}
	}

	// ---- recorder unit: read hook, dedupe, caps, budget ----
	{
		Options o;
		o.read_cap    = 128;
		o.read_budget = 200;
		Recorder rec(o);
		CHECK(rec.Begin());
		uint8_t buf[512];
		for (int i = 0; i < 512; ++i) {
			buf[i] = uint8_t(i * 3);
		}
		rec.NoteGuestRead(0x1000, buf, 64);
		CHECK(rec.Records() == 0); // window closed
		rec.OpenWindow();
		rec.NoteGuestRead(0x1000, buf, 64);   // recorded (64 spent)
		rec.NoteGuestRead(0x1000, buf, 64);   // dedupe
		rec.NoteGuestRead(0x2000, buf, 256);  // over the cap
		rec.NoteGuestRead(0x3000, buf, 0);    // empty
		rec.NoteGuestRead(0x3000, nullptr, 8); // null
		rec.NoteGuestRead(0x4000, buf + 64, 64);  // 128 spent
		rec.NoteGuestRead(0x5000, buf + 128, 64); // 192 spent
		rec.NoteGuestRead(0x6000, buf + 192, 64); // 256 > 200: refused
		CHECK(rec.Records() == 3);
		buf[0]++;
		rec.NoteGuestRead(0x1000, buf, 64); // changed, but budget 192+64 > 200
		CHECK(rec.Records() == 3);
		rec.Finish();
		rec.Finish(); // idempotent
		CHECK(rec.Records() == 4); // + End
		rec.NoteGuestRead(0x7000, buf, 8);
		CHECK(rec.Records() == 4);
	}

	// ---- signal-safe ring: many threads, then drain; overflow counts ----
	{
		Recorder rec({});
		CHECK(rec.Begin());
		rec.EmitSignalSafe(Kind::Fault, 1, 1, 0, 0, 0);
		CHECK(rec.Dropped() == 0 && rec.Records() == 0); // window closed: nothing queued
		rec.OpenWindow();
		std::vector<std::thread> th;
		for (int t = 0; t < 4; ++t) {
			th.emplace_back([&, t] {
				for (int i = 0; i < 1000; ++i) {
					rec.EmitSignalSafe(i & 1 ? Kind::HostProtect : Kind::Fault, uint64_t(t) << 32 | i, 4096,
					                   1, 0, i);
				}
			});
		}
		for (auto& x : th) {
			x.join();
		}
		CHECK(rec.Dropped() == 0);
		Buf note;
		note.Str("drain");
		rec.Emit(Kind::Note, note, false);
		rec.Finish();
		Reader r;
		r.LoadMemory(rec.MemoryData());
		Record x;
		uint64_t faults = 0, prots = 0;
		uint64_t last[4] = {~0ull, ~0ull, ~0ull, ~0ull};
		bool ordered = true;
		while (r.Next(&x)) {
			if (x.kind == Kind::Fault || x.kind == Kind::HostProtect) {
				Cur c = x.Reader();
				const uint64_t a = c.U64();
				const int t = int(a >> 32);
				const int i = int(a & 0xffffffffu);
				ordered = ordered && (last[t] == ~0ull || uint64_t(i) > last[t]);
				last[t] = uint64_t(i);
				(x.kind == Kind::Fault ? faults : prots)++;
				CHECK(x.thread == 0xfffe);
			}
		}
		CHECK(faults == 2000 && prots == 2000 && ordered);

		Recorder over({});
		over.Begin();
		over.OpenWindow();
		for (int i = 0; i < 10000; ++i) {
			over.EmitSignalSafe(Kind::Fault, i, 0, 0, 0, 0);
		}
		CHECK(over.Dropped() == 10000 - 8192);
		over.Emit(Kind::Note, note, false);
		over.Finish();
		Reader r2;
		r2.LoadMemory(over.MemoryData());
		uint64_t n = 0;
		while (r2.Next(&x)) {
			n += x.kind == Kind::Fault;
		}
		CHECK(n == 8192);
	}

	// ---- many threads calling exports: every call recorded once, per-thread order kept ----
	{
		uint8_t* b1 = Alloc(4 * kBlk);
		auto real = Fake::Api();
		const KytyGpuApi* api = WrapApi(&real, {}, g_test_slots, 3);
		TestHost host;
		api->init(&host.cb);
		api->start_graphics();
		auto* sum = reinterpret_cast<uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
		                                          uint64_t, uint64_t, uint64_t, uint64_t)>(api->nid_entry("NID_SUM"));
		std::vector<std::thread> th;
		std::atomic<uint64_t> wrong {0};
		for (int t = 0; t < 4; ++t) {
			th.emplace_back([&, t] {
				for (int i = 0; i < 500; ++i) {
					if (sum(uint64_t(t) << 32 | i, 0, 0, 0, 0, 0, 0, 0, 0, 0) != (uint64_t(t) << 32 | i)) {
						wrong++;
					}
				}
			});
		}
		for (auto& x : th) {
			x.join();
		}
		CHECK(wrong == 0);
		api->shutdown();
		auto bytes = ActiveRecorder()->MemoryData();
		Unwrap();
		Reader r;
		r.LoadMemory(bytes);
		Record x;
		uint64_t n = 0;
		int64_t last[4] = {-1, -1, -1, -1};
		bool ordered = true;
		std::map<int, int> thread_of;
		while (r.Next(&x)) {
			if (x.kind != Kind::Call) {
				continue;
			}
			Cur c = x.Reader();
			c.U32();
			const uint64_t a0 = c.U64();
			const int t = int(a0 >> 32);
			const int64_t i = int64_t(a0 & 0xffffffffu);
			ordered = ordered && i == last[t] + 1;
			last[t] = i;
			if (thread_of.count(t) != 0) {
				CHECK(thread_of[t] == x.thread);
			}
			thread_of[t] = x.thread;
			++n;
		}
		CHECK(n == 2000 && ordered);
		std::set<int> distinct;
		for (auto& [t, th2] : thread_of) {
			distinct.insert(th2);
		}
		CHECK(distinct.size() == 4);
		munmap(b1, 4 * kBlk);
	}

	// ---- no frame export in the table: no frame markers, window stays open ----
	{
		auto real = Fake::Api();
		Options o;
		o.frame_fn = "NoSuchFunction";
		o.frames   = 1;
		const KytyGpuApi* api = WrapApi(&real, o, g_test_slots, 3);
		TestHost host;
		api->init(&host.cb);
		api->start_graphics();
		reinterpret_cast<void (*)()>(api->nid_entry("NID_FRAME"))();
		CHECK(ActiveRecorder()->WindowOpen() && ActiveRecorder()->Frames() == 0);
		Unwrap();
	}

	// ---- a capture that cannot be opened leaves the library untouched ----
	{
		auto real = Fake::Api();
		Options o;
		o.path = "/nonexistent-dir/keel.cap";
		CHECK(WrapApi(&real, o, g_test_slots, 3) == &real);
		CHECK(ActiveRecorder() == nullptr);
	}

	// ---- after Unwrap the slots point at the real functions again ----
	{
		auto real = Fake::Api();
		const KytyGpuApi* api = WrapApi(&real, {}, g_test_slots, 3);
		TestHost host;
		api->init(&host.cb);
		CHECK(g_test_slots[0] != reinterpret_cast<void*>(&Fake::FakeSum));
		Unwrap();
		CHECK(g_test_slots[0] == reinterpret_cast<void*>(&Fake::FakeSum));
		CHECK(Keel::Cap::g_read_hook.load() == nullptr);
	}

	TEST_DONE("keel cap round trip");
}
