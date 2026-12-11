// SPDX-License-Identifier: GPL-2.0-only
// Core of src/common/flightRec.cpp: rings of 48-byte records, one writer each, and the KYFLREC1 v2 dump (decode.py reads it).
// Behaviour kept: KYTY_FLIGHTREC unset or 0 = off; 1 light (16384 records/ring, 12 s window, high-rate events counted only);
// 2 verbose (65536 records, whole history). Signal handlers, the 1 Hz monitor and the image table stay in the process layer.
#include "keel/diag.h"

#include <algorithm>
#include <cstring>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_state.h>
#include <pthread.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <thread>

namespace Keel::Diag::FlightRec {

struct Recorder::Ring {
	Record*               rec = nullptr;
	uint64_t              mask = 0;
	std::atomic<uint64_t> head {0};
	uint64_t              os_tid = 0;
	uint32_t              index = 0, shared = 0;
	char                  name[32] {};
};

namespace {

uint64_t Ticks() {
	return mach_absolute_time();
}

uint64_t ParseU64(const char* text, uint64_t def) {
	if (text == nullptr || *text == 0) {
		return def;
	}
	char*      end = nullptr;
	const auto v   = std::strtoull(text, &end, 10);
	return end != text ? v : def;
}

std::atomic<uint64_t> g_next_id {1};
struct TlsRing {
	uint64_t id = 0;
	void*    ring = nullptr;
};
thread_local TlsRing t_ring;

void SetWhy(char* dst, size_t cap, const char* why) {
	size_t i = 0;
	for (; why != nullptr && why[i] != '\0' && i + 1 < cap; i++) {
		const char c = why[i];
		dst[i]       = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' ? c : '_';
	}
	dst[i] = '\0';
}

bool WriteAll(int fd, const void* data, size_t n) {
	const auto* b = static_cast<const char*>(data);
	while (n > 0) {
		const ssize_t w = ::write(fd, b, n);
		if (w <= 0) {
			return false;
		}
		b += w;
		n -= static_cast<size_t>(w);
	}
	return true;
}

} // namespace

Options OptionsFromEnvironment(const char* (*get)(const char*)) {
	if (get == nullptr) {
		get = +[](const char* n) -> const char* { return std::getenv(n); };
	}
	Options o;
	const char* env = get("KYTY_FLIGHTREC");
	if (env == nullptr || *env == 0 || *env == '0') {
		o.level = 0;
		return o;
	}
	const bool verbose = env[0] == '2';
	o.level            = verbose ? 2 : 1;
	o.records          = ParseU64(get("KYTY_FLIGHTREC_N"), verbose ? (1u << 16) : (1u << 14));
	if (o.records < 64) o.records = 64;
	// a power of two: round up
	uint64_t p = 64;
	while (p < o.records) p <<= 1;
	o.records   = p;
	o.window_ns = ParseU64(get("KYTY_FLIGHTREC_WINDOW_S"), verbose ? 0 : 12) * 1000000000ull;
	if (const char* d = get("KYTY_FLIGHTREC_DIR"); d != nullptr && *d != 0) o.dir = d;
	if (const char* t = get("KYTY_FLIGHTREC_TAG"); t != nullptr && *t != 0) o.tag = t;
	o.max_dumps = static_cast<uint32_t>(ParseU64(get("KYTY_FLIGHTREC_MAXDUMPS"), 12));
	return o;
}

Recorder::Recorder(const Options& options): m_opt(options), m_level(options.level), m_id(g_next_id.fetch_add(1)) {
	if (m_level == 0) {
		return;
	}
	m_rings.assign(std::max<uint32_t>(m_opt.max_rings, 2), nullptr);
	m_shared = NewRing(true);
}

Recorder::~Recorder() {
	for (auto* r: m_rings) {
		if (r != nullptr) {
			delete[] r->rec;
			delete r;
		}
	}
}

Recorder::Ring* Recorder::NewRing(bool shared) noexcept {
	const uint32_t i = m_ring_count.fetch_add(1);
	if (i >= m_rings.size()) {
		m_ring_count.store(static_cast<uint32_t>(m_rings.size()));
		return nullptr;
	}
	auto* r  = new Ring;
	r->rec   = new Record[m_opt.records]();
	r->mask  = m_opt.records - 1;
	r->index = i;
	r->shared = shared ? 1 : 0;
	uint64_t tid = 0;
	pthread_threadid_np(nullptr, &tid);
	r->os_tid = tid;
	std::snprintf(r->name, sizeof(r->name), shared ? "shared" : "t%u", i);
	m_rings[i] = r;
	return r;
}

void Recorder::Rec(uint16_t ev, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3, uint8_t flags) noexcept {
	if (m_level == 0) [[likely]] {
		return;
	}
	auto& cnt = m_count[ev & 63u];
	cnt.store(cnt.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
	if (((kHighRateMask >> (ev & 63u)) & 1u) != 0 && m_level < 2) {
		return;
	}
	Ring* r = nullptr;
	if (t_ring.id == m_id) {
		r = static_cast<Ring*>(t_ring.ring);
	} else {
		r = NewRing(false);
		if (r == nullptr) {
			RecShared(ev, a0, a1, a2, a3); // out of rings: the shared ring
			return;
		}
		t_ring = {m_id, r};
	}
	const uint64_t h = r->head.load(std::memory_order_relaxed);
	Record&        x = r->rec[h & r->mask];
	x.t              = Ticks();
	x.flip           = m_flip.load(std::memory_order_relaxed);
	x.ev             = ev;
	x.tid            = static_cast<uint8_t>(r->index);
	x.flags          = flags;
	x.a[0] = a0; x.a[1] = a1; x.a[2] = a2; x.a[3] = a3;
	r->head.store(h + 1, std::memory_order_release);
}

void Recorder::RecShared(uint16_t ev, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) noexcept {
	if (m_level == 0 || m_shared == nullptr) {
		return;
	}
	Ring*          r = m_shared;
	const uint64_t h = r->head.fetch_add(1, std::memory_order_acq_rel);
	Record&        x = r->rec[h & r->mask];
	x.t              = Ticks();
	x.flip           = m_flip.load(std::memory_order_relaxed);
	x.ev             = ev;
	x.tid            = static_cast<uint8_t>(r->index);
	x.flags          = 0;
	x.a[0] = a0; x.a[1] = a1; x.a[2] = a2; x.a[3] = a3;
}

void Recorder::NoteFlip(uint64_t video_out, uint64_t buffer, uint64_t arg) noexcept {
	if (m_level == 0) {
		return;
	}
	const uint32_t f = m_flip.fetch_add(1, std::memory_order_relaxed) + 1;
	Rec(EvFlip, f, video_out, buffer, arg);
}

void Recorder::NotePresent() noexcept {
	if (m_level == 0) {
		return;
	}
	const uint32_t p = m_present.fetch_add(1, std::memory_order_relaxed) + 1;
	m_present_t.store(Ticks(), std::memory_order_relaxed);
	Rec(EvPresent, p);
}

namespace {

// Allocation-free text builder for paths and messages (the dump may run in a signal handler).
struct Out {
	char   buf[512];
	size_t len = 0;
	void Str(const char* s) noexcept {
		for (; s != nullptr && *s != 0 && len + 1 < sizeof(buf); s++) buf[len++] = *s;
		buf[len] = 0;
	}
	void U64(uint64_t v) noexcept {
		char tmp[24];
		int  n = 0;
		do { tmp[n++] = static_cast<char>('0' + v % 10); v /= 10; } while (v != 0 && n < 24);
		while (n > 0 && len + 1 < sizeof(buf)) buf[len++] = tmp[--n];
		buf[len] = 0;
	}
};

} // namespace

bool Recorder::DumpSafe(const char* why, int sig, char* path_out, size_t cap) noexcept {
	if (path_out != nullptr && cap > 0) path_out[0] = 0;
	if (m_level == 0) {
		return false;
	}
	uint32_t idle = 0;
	if (!m_busy.compare_exchange_strong(idle, 1, std::memory_order_acquire)) {
		return false; // another dump is running (a signal during a dump): one at a time
	}
	struct Release { std::atomic<uint32_t>& b; ~Release() { b.store(0, std::memory_order_release); } } release {m_busy};
	const uint32_t k = m_dumps.fetch_add(1);
	if (k >= m_opt.max_dumps) {
		m_dumps.store(m_opt.max_dumps);
		return false;
	}
	char tag[32];
	SetWhy(tag, sizeof(tag), why);
	Out path;
	path.Str(m_opt.dir.c_str());
	if (!m_opt.tag.empty()) {
		path.Str("/");
		path.Str(m_opt.tag.c_str());
	} else {
		path.Str("/flightrec_");
		path.U64(static_cast<uint64_t>(::getpid()));
	}
	path.Str(".");
	path.U64(k);
	path.Str(".");
	path.Str(tag);
	path.Str(".flightrec");
	(void)::mkdir(m_opt.dir.c_str(), 0755);
	const int fd = ::open(path.buf, O_WRONLY | O_CREAT | O_TRUNC, 0644);
	if (fd < 0) {
		return false;
	}
	mach_timebase_info_data_t tb {};
	mach_timebase_info(&tb);
	uint32_t rings = std::min<uint32_t>(m_ring_count.load(std::memory_order_acquire), static_cast<uint32_t>(m_rings.size()));
	const uint32_t nimg = m_image_n.load(std::memory_order_acquire);
	FileHeader h {};
	std::memcpy(h.magic, "KYFLREC1", 8);
	h.version     = 2;
	h.record_size = sizeof(Record);
	h.rings       = rings;
	h.sig         = sig;
	h.pid         = static_cast<int32_t>(::getpid());
	h.flip        = m_flip.load(std::memory_order_relaxed);
	h.present     = m_present.load(std::memory_order_relaxed);
	h.tb_numer    = tb.numer;
	h.tb_denom    = tb.denom;
	h.dump        = k;
	h.t_dump      = Ticks();
	std::memcpy(h.why, tag, sizeof(tag));
	h.window_ns = m_opt.window_ns;
	h.images    = nimg;
	h.level     = static_cast<uint32_t>(m_level);
	const uint64_t window_ticks = m_opt.window_ns * tb.denom / tb.numer;
	const uint64_t cutoff       = m_opt.window_ns == 0 || h.t_dump < window_ticks ? 0 : h.t_dump - window_ticks;
	bool           ok           = WriteAll(fd, &h, sizeof(h));
	for (uint32_t i = 0; ok && i < rings; i++) {
		Ring* r = m_rings[i];
		RingHeader rh {};
		rh.index    = i;
		rh.shared   = r->shared;
		rh.os_tid   = r->os_tid;
		rh.capacity = r->mask + 1;
		rh.head     = r->head.load(std::memory_order_acquire);
		rh.count    = rh.head < rh.capacity ? rh.head : rh.capacity;
		if (cutoff != 0 && rh.count > 0) {
			uint64_t keep = 0;
			while (keep < rh.count) {
				const Record& x = r->rec[(rh.head - 1 - keep) & r->mask];
				if (x.ev != 0 && x.t < cutoff) {
					break;
				}
				keep++;
			}
			rh.count = keep;
		}
		std::memcpy(rh.name, r->name, sizeof(rh.name));
		ok = WriteAll(fd, &rh, sizeof(rh));
		if (ok && rh.count > 0) {
			const uint64_t first = rh.head - rh.count;
			const uint64_t start = first & r->mask;
			const uint64_t tail  = rh.capacity - start < rh.count ? rh.capacity - start : rh.count;
			ok = WriteAll(fd, r->rec + start, tail * sizeof(Record)) && (tail == rh.count || WriteAll(fd, r->rec, (rh.count - tail) * sizeof(Record)));
		}
		const uint64_t after = r->head.load(std::memory_order_acquire);
		ok                   = ok && WriteAll(fd, &after, sizeof(after));
	}
	for (uint32_t i = 0; ok && i < nimg; i++) { // image table: base + basename
		ok = WriteAll(fd, &m_images[i], sizeof(Image));
	}
	ok = ::close(fd) == 0 && ok;
	Out msg;
	msg.Str(ok ? "[flightrec] wrote " : "[flightrec] FAILED ");
	msg.Str(path.buf);
	msg.Str(" (");
	msg.Str(tag);
	msg.Str(", flip ");
	msg.U64(m_flip.load(std::memory_order_relaxed));
	msg.Str(")\n");
	if (m_opt.announce) {
		(void)!::write(2, msg.buf, msg.len);
	}
	if (ok && path_out != nullptr) {
		std::snprintf(path_out, cap, "%s", path.buf);
	}
	return ok;
}

std::string Recorder::Dump(const char* why, int sig) noexcept {
	char path[512];
	return DumpSafe(why, sig, path, sizeof(path)) ? std::string(path) : std::string();
}

void Recorder::RefreshImages() noexcept {
	const uint32_t n = _dyld_image_count();
	uint32_t       k = 0;
	// Two passes: our own images first, then the system ones, so a full table never drops the GPU library.
	for (uint32_t pass = 0; pass < 2; pass++) {
		for (uint32_t i = 0; i < n && k < kMaxImages; i++) {
			const char* nm = _dyld_get_image_name(i);
			if (nm == nullptr) {
				continue;
			}
			const bool sys = std::strncmp(nm, "/System/", 8) == 0 || std::strncmp(nm, "/usr/lib/", 9) == 0;
			if (sys != (pass == 1)) {
				continue;
			}
			const char* base = std::strrchr(nm, '/'); // basename only: no user paths in a dump
			base             = base != nullptr ? base + 1 : nm;
			m_images[k].base = reinterpret_cast<uint64_t>(_dyld_get_image_header(i));
			std::snprintf(m_images[k].name, sizeof(m_images[k].name), "%s", base);
			k++;
		}
	}
	m_image_n.store(k, std::memory_order_release);
}

void Recorder::Heartbeat() noexcept {
	if (m_level == 0) {
		return;
	}
	static thread_local bool port_set = false;
	if (!port_set) {
		port_set = true;
		m_main_port.store(pthread_mach_thread_np(pthread_self()), std::memory_order_relaxed);
	}
	m_hb_t.store(Ticks(), std::memory_order_relaxed);
}

void Recorder::NoteFrameTime(uint32_t frame_ms) noexcept {
	if (m_level == 0) {
		return;
	}
	uint32_t cur = m_frame_ms_max.load(std::memory_order_relaxed);
	while (frame_ms > cur && !m_frame_ms_max.compare_exchange_weak(cur, frame_ms, std::memory_order_relaxed)) {
	}
}

// ---------------------------------------------------------------------------------------------------------------------
namespace {

void (*g_mem_extra)(MemExtra&) = nullptr;

std::atomic<Recorder*> g_active {nullptr};
struct sigaction       g_old[4];
bool                   g_have[4] {};
constexpr int          kSigs[4] = {SIGABRT, SIGTERM, SIGUSR2, SIGINFO};

int Slot(int sig) {
	for (int i = 0; i < 4; i++) if (kSigs[i] == sig) return i;
	return -1;
}

void Handler(int sig, siginfo_t* info, void* ctx) {
	const int saved_errno = errno;
	if (Recorder* r = g_active.load(std::memory_order_acquire); r != nullptr) {
		const char* why = sig == SIGABRT ? "sigabrt" : sig == SIGTERM ? "sigterm" : sig == SIGUSR2 ? "gpuwatchdog" : "siginfo";
		char        path[512];
		(void)r->DumpSafe(why, sig, path, sizeof(path));
	}
	errno = saved_errno;
	const int i = Slot(sig);
	if (i < 0 || !g_have[i]) {
		return;
	}
	const struct sigaction& old = g_old[i];
	if ((old.sa_flags & SA_SIGINFO) != 0 && old.sa_sigaction != nullptr) {
		old.sa_sigaction(sig, info, ctx);
	} else if (old.sa_handler == SIG_DFL) {
		if (sig == SIGABRT || sig == SIGTERM) { // the default would end the process: restore it and deliver again
			struct sigaction dfl {};
			dfl.sa_handler = SIG_DFL;
			sigemptyset(&dfl.sa_mask);
			sigaction(sig, &dfl, nullptr);
			raise(sig);
		}
	} else if (old.sa_handler != SIG_IGN && old.sa_handler != nullptr) {
		old.sa_handler(sig);
	}
}

} // namespace

bool InstallHandlers(Recorder& recorder) {
	if (!recorder.On()) {
		return false;
	}
	g_active.store(&recorder, std::memory_order_release);
	for (int i = 0; i < 4; i++) {
		if (g_have[i]) {
			continue; // already installed (a second call only switches the recorder)
		}
		struct sigaction sa {};
		sa.sa_sigaction = Handler;
		sa.sa_flags     = SA_SIGINFO;
		sigemptyset(&sa.sa_mask);
		struct sigaction prev {};
		if (sigaction(kSigs[i], &sa, &prev) == 0) {
			g_old[i]  = prev;
			g_have[i] = true;
		}
	}
	return true;
}

void RemoveHandlers() {
	g_active.store(nullptr, std::memory_order_release);
	for (int i = 0; i < 4; i++) {
		if (g_have[i]) {
			sigaction(kSigs[i], &g_old[i], nullptr);
			g_have[i] = false;
		}
	}
}

void SetMemExtraProvider(void (*fn)(MemExtra&)) noexcept {
	g_mem_extra = fn;
}

void ReadMem(MemSample& out) noexcept {
	task_vm_info_data_t info {};
	mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
	if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &cnt) == KERN_SUCCESS) {
		out.footprint  = info.phys_footprint;
		out.resident   = info.resident_size;
		out.compressed = info.compressed;
	}
	xsw_usage sw {};
	size_t    len = sizeof(sw);
	if (sysctlbyname("vm.swapusage", &sw, &len, nullptr, 0) == 0) {
		out.swap_used = sw.xsu_used;
	}
	rusage ru {};
	if (getrusage(RUSAGE_SELF, &ru) == 0) {
		out.majflt = static_cast<uint64_t>(ru.ru_majflt);
		out.minflt = static_cast<uint64_t>(ru.ru_minflt);
	}
}

// ---------------------------------------------------------------------------------------------------------------------
uint64_t Monitor::NowTicks() noexcept {
	return Ticks();
}

uint64_t Monitor::NsToTicks(uint64_t ns) noexcept {
	mach_timebase_info_data_t tb {};
	mach_timebase_info(&tb);
	return ns * tb.denom / tb.numer;
}

namespace {

// Walks the frame-pointer chain of a thread (suspended for the walk). No allocation while it is suspended; reads go through
// vm_read_overwrite so a bad frame pointer cannot fault us.
uint32_t Backtrace(uint32_t port, uint64_t* out, uint32_t cap) noexcept {
#if defined(__arm64__)
	if (port == 0 || cap < 2) {
		return 0;
	}
	const mach_port_t th = static_cast<mach_port_t>(port);
	if (th == pthread_mach_thread_np(pthread_self())) {
		return 0; // a thread cannot walk itself while suspended
	}
	if (thread_suspend(th) != KERN_SUCCESS) {
		return 0;
	}
	uint32_t               n = 0;
	arm_thread_state64_t   st {};
	mach_msg_type_number_t cnt = ARM_THREAD_STATE64_COUNT;
	if (thread_get_state(th, ARM_THREAD_STATE64, reinterpret_cast<thread_state_t>(&st), &cnt) == KERN_SUCCESS) {
		constexpr uint64_t mask = 0x00007fffffffffffull;
		out[n++]                = reinterpret_cast<uint64_t>(arm_thread_state64_get_pc(st)) & mask;
		out[n++]                = reinterpret_cast<uint64_t>(arm_thread_state64_get_lr(st)) & mask;
		uint64_t fp             = reinterpret_cast<uint64_t>(arm_thread_state64_get_fp(st)) & mask;
		for (; n < cap && fp != 0 && (fp & 15u) == 0;) {
			uint64_t  frame[2] = {0, 0};
			vm_size_t got      = 0;
			if (vm_read_overwrite(mach_task_self(), fp, sizeof(frame), reinterpret_cast<vm_address_t>(frame), &got) != KERN_SUCCESS || got != sizeof(frame)) {
				break;
			}
			out[n++] = frame[1] & mask;
			if (frame[0] <= fp) {
				break;
			}
			fp = frame[0] & mask;
		}
	}
	thread_resume(th);
	return n;
#else
	(void)port; (void)out; (void)cap;
	return 0;
#endif
}

} // namespace

Monitor::Monitor(Recorder& recorder): m_rec(recorder) {
	m_last_sample = Ticks();
}

Monitor::~Monitor() {
	Stop();
}

uint32_t Monitor::Step(uint64_t now) {
	if (!m_rec.On()) {
		return 0;
	}
	uint32_t dumps = 0;
	const auto ms = [](uint64_t ticks) {
		mach_timebase_info_data_t tb {};
		mach_timebase_info(&tb);
		return ticks * tb.numer / tb.denom / 1'000'000ull;
	};
	// 1 Hz samples.
	if (now - m_last_sample >= NsToTicks(1'000'000'000ull)) {
		m_last_sample = now;
		MemSample s {};
		ReadMem(s);
		constexpr uint64_t MB = 1048576;
		m_rec.RecShared(EvMem, (s.footprint / MB) << 32 | (s.resident / MB), (s.compressed / MB) << 32 | (s.swap_used / MB), s.majflt, s.minflt);
		MemExtra e {};
		if (g_mem_extra != nullptr) {
			g_mem_extra(e);
			m_rec.RecShared(EvMemExtra, e.direct_alloc_mb, e.direct_mapped_mb, e.flexible_mb, e.value);
		}
		// Counters since the last sample.
		uint64_t d[64];
		for (unsigned i = 0; i < 64; i++) {
			const uint64_t c = m_rec.m_count[i].load(std::memory_order_relaxed);
			d[i]             = c - m_prev_counts[i];
			m_prev_counts[i] = c;
		}
		m_rec.RecShared(EvCounters, d[EvDraw] + d[EvDispatch], d[EvUpload] | d[EvSyncSkip] << 32, d[EvFault] | d[EvSnapRead] << 32, d[EvCpWrite] | d[EvPipeCompile] << 32);
	}
	// A frame over 2 s (NoteFrameTime) or a present gap.
	if (const uint32_t fm = m_rec.m_frame_ms_max.exchange(0, std::memory_order_relaxed); fm > 2000) {
		m_rec.RecShared(EvStall, 3, fm);
		dumps += m_rec.DumpSafe("slowframe", 0, nullptr, 0) ? 1 : 0;
	}
	const uint64_t pt = m_rec.m_present_t.load(std::memory_order_relaxed);
	if (pt != 0 && now > pt) {
		const uint64_t gap = ms(now - pt);
		if (gap < 2000) {
			m_gap2 = m_gap10 = false;
		}
		if (gap > 2000 && !m_gap2) {
			m_gap2 = true;
			m_rec.RecShared(EvStall, 1, gap);
			dumps += m_rec.DumpSafe("presentgap2", 0, nullptr, 0) ? 1 : 0;
		}
		if (gap > 10000 && !m_gap10) {
			m_gap10 = true;
			m_rec.RecShared(EvStall, 1, gap);
			dumps += m_rec.DumpSafe("presentgap10", 0, nullptr, 0) ? 1 : 0;
		}
	}
	// Main thread heartbeat.
	const uint64_t hb = m_rec.m_hb_t.load(std::memory_order_relaxed);
	if (hb != 0 && now > hb) {
		const uint64_t gap = ms(now - hb);
		if (gap < 2000) {
			m_hang = false;
		} else if (!m_hang) {
			m_hang = true;
			m_rec.RecShared(EvStall, 2, gap);
			uint64_t bt[4] = {};
			if (Backtrace(m_rec.m_main_port.load(std::memory_order_relaxed), bt, 4) > 0) {
				m_rec.RecShared(EvBacktrace, bt[0], bt[1], bt[2], bt[3]);
			}
			dumps += m_rec.DumpSafe("mainhang", 0, nullptr, 0) ? 1 : 0;
		}
	}
	return dumps;
}

void Monitor::Start() {
	if (m_thread != nullptr) {
		return;
	}
	m_stop.store(false);
	m_rec.RefreshImages();
	m_thread = new std::thread([this] {
		(void)Threads::Apply(Threads::Role::Diag, "Keel.FlightRec");
		while (!m_stop.load(std::memory_order_relaxed)) {
			Step(Ticks());
			std::this_thread::sleep_for(std::chrono::milliseconds(100));
		}
	});
}

void Monitor::Stop() {
	m_stop.store(true);
	if (auto* t = static_cast<std::thread*>(m_thread); t != nullptr) {
		t->join();
		delete t;
		m_thread = nullptr;
	}
}

} // namespace Keel::Diag::FlightRec
