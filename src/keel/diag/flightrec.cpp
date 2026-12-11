// SPDX-License-Identifier: GPL-2.0-only
// Core of src/common/flightRec.cpp: rings of 48-byte records, one writer each, and the KYFLREC1 v2 dump (decode.py reads it).
// Behaviour kept: KYTY_FLIGHTREC unset or 0 = off; 1 light (16384 records/ring, 12 s window, high-rate events counted only);
// 2 verbose (65536 records, whole history). Signal handlers, the 1 Hz monitor and the image table stay in the process layer.
#include "keel/diag.h"

#include <algorithm>
#include <cstring>
#include <mach/mach_time.h>
#include <pthread.h>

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
	Rec(EvPresent, p);
}

std::string Recorder::Dump(const char* why, int sig) noexcept {
	if (m_level == 0) {
		return {};
	}
	const uint32_t k = m_dumps.fetch_add(1);
	if (k >= m_opt.max_dumps) {
		m_dumps.store(m_opt.max_dumps);
		return {};
	}
	char tag[32];
	SetWhy(tag, sizeof(tag), why);
	std::string path = m_opt.dir;
	path += m_opt.tag.empty() ? "/flightrec_" + std::to_string(::getpid()) : "/" + m_opt.tag;
	path += "." + std::to_string(k) + "." + tag + ".flightrec";
	(void)::mkdir(m_opt.dir.c_str(), 0755);
	const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
	if (fd < 0) {
		return {};
	}
	mach_timebase_info_data_t tb {};
	mach_timebase_info(&tb);
	uint32_t rings = std::min<uint32_t>(m_ring_count.load(std::memory_order_acquire), static_cast<uint32_t>(m_rings.size()));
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
	h.level     = static_cast<uint32_t>(m_level);
	// window in ticks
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
	ok = ::close(fd) == 0 && ok;
	return ok ? path : std::string();
}

} // namespace Keel::Diag::FlightRec
