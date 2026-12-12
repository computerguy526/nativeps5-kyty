// SPDX-License-Identifier: GPL-2.0-only
#include "keel/cap/capReplay.h"

#include <cstdlib>

#include "keel/cap/capRecorder.h"
#include "keel/cap/rangeTable.h"

#include <sys/mman.h>

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <pthread.h>
#include <unordered_map>

namespace Keel::Cap {

namespace {

constexpr uint64_t kPage = 16384;

struct Image {
	uint64_t                bias = 0;
	std::map<uint64_t, uint64_t> mapped; // guest start -> end, page aligned, disjoint

	// Makes [base, base+size) addressable (guest view = base + bias). false: address occupied.
	bool Ensure(uint64_t base, uint64_t size, uint64_t* newly) {
		if (size == 0) {
			return true;
		}
		if (base + size < base || base + size + kPage - 1 < base + size) {
			return false; // a range past the top of the address space (a corrupt record): wrapped, it mapped nothing and was "fine"
		}
		uint64_t s = base & ~(kPage - 1), e = (base + size + kPage - 1) & ~(kPage - 1);
		if (e <= s) {
			return true;
		}
		uint64_t cur = s;
		while (cur < e) {
			auto it = mapped.upper_bound(cur);
			if (it != mapped.begin()) {
				auto p = std::prev(it);
				if (p->second > cur) {
					cur = p->second;
					continue;
				}
			}
			uint64_t gap_end = it == mapped.end() ? e : std::min(e, it->first);
			if (gap_end > cur) {
				void* want = reinterpret_cast<void*>(cur + bias);
				void* got  = mmap(want, gap_end - cur, PROT_READ | PROT_WRITE,
				                  MAP_ANON | MAP_PRIVATE | MAP_NORESERVE, -1, 0);
				if (got == MAP_FAILED) {
					return false;
				}
				if (got != want) {
					munmap(got, gap_end - cur);
					return false;
				}
				mapped[cur] = gap_end;
				*newly += gap_end - cur;
			}
			cur = gap_end;
		}
		return true;
	}
	// Every byte of [base, base+size) is in the image (mapped by a Register / Mem / Submit record before).
	bool Covers(uint64_t base, uint64_t size) const {
		if (size == 0) {
			return true;
		}
		if (base + size < base) {
			return false;
		}
		uint64_t cur = base;
		const uint64_t end = base + size;
		while (cur < end) {
			auto it = mapped.upper_bound(cur);
			if (it == mapped.begin()) {
				return false;
			}
			--it;
			if (it->second <= cur) {
				return false;
			}
			cur = it->second;
		}
		return true;
	}
	~Image() {
		for (auto& [s, e] : mapped) {
			munmap(reinterpret_cast<void*>(s + bias), e - s);
		}
	}
	uint8_t* Ptr(uint64_t guest) const { return reinterpret_cast<uint8_t*>(guest + bias); }
};

struct Replayer {
	const KytyGpuApi*  api = nullptr;
	ReplayOptions      opt;
	ReplayStats*       st = nullptr;
	Image              image;
	RangeTable         ranges;
	KytyGpuHostCallbacks host {};
	KytyGpuHostInfo    info {};
	std::vector<void*> entries;
	std::vector<std::string> nids, fns;
	std::unordered_map<uint64_t, uint64_t> guest_answers; // hash(function,args) -> result
	std::map<uint64_t, uint64_t> watch; // guest page -> mode (4 KiB tracker pages)

	static uint64_t GuestKey(uint64_t fn, const uint64_t* a) {
		uint64_t buf[7] = {fn, a[0], a[1], a[2], a[3], a[4], a[5]};
		return Hash64(buf, sizeof(buf));
	}

	bool InRange(uint64_t a, uint64_t n) const {
		uint64_t base;
		const RangeTable::R* r;
		return ranges.Find(a, &base, &r) && n <= r->size - (a - base);
	}

	void SetupHost() {
		host.struct_size = sizeof(host);
		host.abi_version = KYTY_GPU_ABI_VERSION;
		host.user        = this;
		host.log         = [](void* u, int, const char*) { static_cast<Replayer*>(u)->st->cb_log++; };
		host.add_gpu_event = [](void* u, int64_t, uint32_t, int64_t, void*) {
			static_cast<Replayer*>(u)->st->cb_add++;
			return 0;
		};
		host.delete_gpu_event = [](void* u, int64_t, uint32_t, int64_t) {
			static_cast<Replayer*>(u)->st->cb_del++;
			return 0;
		};
		host.deliver_event = [](void* u, uint32_t, int64_t, uint64_t) {
			static_cast<Replayer*>(u)->st->cb_deliver++;
		};
		host.query_memory = [](void* u, uint64_t a, uint64_t* base, uint64_t* size, uint32_t* flags,
		                       const void** alias) {
			auto* self = static_cast<Replayer*>(u);
			self->st->cb_query++;
			uint64_t b;
			const RangeTable::R* r;
			if (!self->ranges.Find(a, &b, &r)) {
				return -1;
			}
			*base  = b;
			*size  = r->size;
			*flags = r->flags;
			*alias = r->alias;
			return 0;
		};
		host.app0_path = [](void* u) -> const char* {
			auto* self = static_cast<Replayer*>(u);
			return self->opt.app0.empty() ? nullptr : self->opt.app0.c_str();
		};
		host.request_exit = [](void* u, int) { static_cast<Replayer*>(u)->st->cb_exit++; };
		host.host_info    = [](void* u) -> const KytyGpuHostInfo* {
            return &static_cast<Replayer*>(u)->info;
		};
		host.protect_guest = [](void* u, uint64_t a, uint64_t n, uint32_t mode) {
			auto* self = static_cast<Replayer*>(u);
			self->st->cb_protect++;
			if (!self->InRange(a, n)) {
				return -1;
			}
			for (uint64_t p = a; p < a + n; p += 4096) {
				if (mode == KYTY_GPU_WATCH_NONE) {
					self->watch.erase(p);
				} else {
					self->watch[p] = mode;
				}
			}
			return 0;
		};
		host.run_on_main_thread = [](void* u, void (*fn)(void*), void* arg, int wait) {
			auto* self = static_cast<Replayer*>(u);
			self->st->cb_main++;
			if (self->opt.run_on_main != nullptr) {
				return self->opt.run_on_main(fn, arg, wait);
			}
			return -1; // no main queue in a replay
		};
		host.call_guest = [](void* u, uint64_t fn, const uint64_t* a) -> uint64_t {
			auto* self = static_cast<Replayer*>(u);
			self->st->cb_call_guest++;
			uint64_t zero[6] = {};
			auto it = self->guest_answers.find(GuestKey(fn, a != nullptr ? a : zero));
			if (it == self->guest_answers.end()) {
				self->st->cb_call_guest_unknown++;
				return 0;
			}
			return it->second;
		};
	}

	bool Mem(uint64_t addr, const uint8_t* p, uint32_t n, bool rerecord) {
		uint64_t newly = 0;
		if (!image.Ensure(addr, n, &newly)) {
			st->Problem("cannot map guest memory for Mem at " + std::to_string(addr));
			return false;
		}
		st->mapped_bytes += newly;
		std::memcpy(image.Ptr(addr), p, n);
		st->mem_bytes += n;
		if (rerecord) {
			RecordMem(addr, p, n);
		}
		return true;
	}
};

void Expect(ReplayStats* st, const char* what, int64_t recorded, int64_t got) {
	if (recorded != got) {
		char t[160];
		std::snprintf(t, sizeof(t), "%s returned %" PRId64 ", capture has %" PRId64, what, got,
		              recorded);
		st->Problem(t);
	}
}

} // namespace

int DispatchOnMainQueue(void (*fn)(void*), void* arg, int wait) {
	if (pthread_main_np() != 0) {
		fn(arg);
	} else if (wait != 0) {
		dispatch_sync_f(dispatch_get_main_queue(), arg, fn);
	} else {
		dispatch_async_f(dispatch_get_main_queue(), arg, fn);
	}
	return 0;
}

// KEEL_REPLAY_ALLOW_CALLS=a,b: with KEEL_REPLAY_SKIP_CALLS, the Call records whose export name or NID
// contains one of the comma-separated words still replay (shader registration, for instance).
bool CallAllowed(const char* allow, const std::string& nid, const std::string& fn) {
	if (allow == nullptr) {
		return false;
	}
	const std::string list = allow;
	size_t            pos  = 0;
	while (pos <= list.size()) {
		size_t end = list.find(',', pos);
		if (end == std::string::npos) {
			end = list.size();
		}
		const std::string w = list.substr(pos, end - pos);
		if (!w.empty() && (fn.find(w) != std::string::npos || nid.find(w) != std::string::npos)) {
			return true;
		}
		pos = end + 1;
	}
	return false;
}

bool SkipAllCallsFromEnv(const char* v) {
	return v != nullptr && v[0] != 0 && !(v[0] == '0' && v[1] == 0);
}

bool IsDuplicateSubmitExport(const std::string& nid, const std::string& fn) {
	return nid == "AhGvpITrf4M" || nid == "UglJIZjGssM" || nid == "gSRnr79F8tQ" ||
	       fn == "AgcDriverSubmitDcb" || fn == "AgcDriverSubmitAcb";
}

int Replay(Reader& in, const KytyGpuApi* api, const ReplayOptions& opt, ReplayStats* stats) {
	Replayer rp;
	rp.api = api;
	rp.opt = opt;
	rp.st  = stats;
	rp.SetupHost();
	bool    inited = false;
	Record  rec;
	int     rc = 0;
	while (in.Next(&rec)) {
		if (opt.max_records != 0 && stats->records >= opt.max_records) {
			break;
		}
		++stats->records;
		const auto kind = static_cast<uint16_t>(rec.kind);
		if (kind < 32) {
			++stats->by_kind[kind];
		}
		Cur c = rec.Reader();
		const size_t problems_before = stats->problems.size();
		switch (rec.kind) {
		case Kind::Init: {
			const uint32_t abi = c.U32(), cb_size = c.U32(), pmode = c.U32();
			rp.info.struct_size       = sizeof(rp.info);
			rp.info.flags             = c.U32();
			rp.info.guest_bias        = c.U64();
			rp.info.guest_lo          = c.U64();
			rp.info.guest_hi          = c.U64();
			rp.info.host_page_size    = c.U32();
			rp.info.tracker_page_size = c.U32();
			if (SkipAllCallsFromEnv(std::getenv("KEEL_REPLAY_NO_MAIN_QUEUE"))) {
				// a library that runs a window loop on the host's main queue (the real keel_gpu) cannot
				// start in a replay, which has no main queue: it takes its own renderer thread instead
				rp.info.flags &= ~static_cast<uint32_t>(KYTY_GPU_HOST_MAIN_QUEUE);
			}
			(void)c.Str(); // recorded library build
			const uint32_t n = c.U32();
			for (uint32_t i = 0; i < n && !c.Bad(); ++i) {
				rp.nids.push_back(c.Str());
				rp.fns.push_back(c.Str());
			}
			const int32_t recorded = c.I32();
			if (c.Bad()) {
				stats->Problem("Init record is cut");
				return 2;
			}
			if ((abi >> 16) != KYTY_GPU_ABI_VERSION_MAJOR) {
				stats->Problem("capture ABI major differs from this build");
				return 2;
			}
			if (api->pointer_mode != pmode) {
				stats->Problem("pointer_mode differs from the capture");
				return 2;
			}
			rp.image.bias       = rp.info.guest_bias;
			rp.host.struct_size = std::min<uint32_t>(cb_size, sizeof(rp.host));
			// a table recorded by an older host has the newer callbacks null
			if (cb_size < KYTY_GPU_HOST_CALLBACKS_SIZE_1_6) {
				rp.host.host_info = nullptr;
				rp.host.protect_guest = nullptr;
				rp.host.run_on_main_thread = nullptr;
				rp.host.call_guest = nullptr;
			}
			stats->init_result = api->init(&rp.host);
			Expect(stats, "init", recorded, stats->init_result);
			inited = stats->init_result == KYTY_GPU_OK;
			if (inited) {
				rp.entries.assign(n, nullptr);
				for (uint32_t i = 0; i < n; ++i) {
					if (api->nid_entry != nullptr) {
						rp.entries[i] = api->nid_entry(rp.nids[i].c_str());
					}
					if (rp.entries[i] == nullptr) {
						rp.entries[i] = dlsym(RTLD_DEFAULT, rp.nids[i].c_str());
					}
				}
			}
			break;
		}
		case Kind::StartGraphics: {
			Expect(stats, "start_graphics", c.I32(), api->start_graphics());
			break;
		}
		case Kind::Shutdown:
			api->shutdown();
			break;
		case Kind::GuestReady: {
			const int32_t rr = c.I32();
			if (api->guest_ready != nullptr) {
				Expect(stats, "guest_ready", rr, api->guest_ready());
			}
			break;
		}
		case Kind::Register: {
			const uint64_t base = c.U64(), size = c.U64();
			const uint32_t flags = c.U32();
			const bool     alias = c.U8() != 0;
			const int32_t  rr    = c.I32();
			uint64_t       newly = 0;
			if (!rp.image.Ensure(base, size, &newly)) {
				stats->Problem("cannot map the registered range at " + std::to_string(base));
				return 2;
			}
			stats->mapped_bytes += newly;
			const void* ap = alias ? rp.image.Ptr(base) : nullptr;
			rp.ranges.Register(base, size, flags, ap);
			Expect(stats, "register_memory", rr, api->register_memory(base, size, flags, ap));
			break;
		}
		case Kind::Unregister: {
			const uint64_t base = c.U64(), size = c.U64();
			const int32_t  rr   = c.I32();
			Expect(stats, "unregister_memory", rr, api->unregister_memory(base, size));
			rp.ranges.Cut(base, size);
			break;
		}
		case Kind::Invalidate: {
			const uint64_t base = c.U64(), size = c.U64();
			Expect(stats, "invalidate_memory", c.I32(), api->invalidate_memory(base, size));
			break;
		}
		case Kind::Protect: {
			const uint64_t base = c.U64(), size = c.U64();
			const uint32_t flags = c.U32();
			const int32_t  rr    = c.I32();
			rp.ranges.SetFlags(base, size, flags);
			Expect(stats, "protect_memory", rr, api->protect_memory(base, size, flags));
			break;
		}
		case Kind::Discard: {
			const uint64_t base = c.U64(), size = c.U64();
			const int32_t  rr   = c.I32();
			if (api->discard_memory != nullptr) {
				Expect(stats, "discard_memory", rr, api->discard_memory(base, size));
			}
			break;
		}
		case Kind::SubmitDcb:
		case Kind::SubmitAcb: {
			const uint32_t queue = rec.kind == Kind::SubmitAcb ? c.U32() : 0;
			const uint64_t addr  = c.U64();
			const uint32_t dw    = c.U32();
			const uint8_t  flags = c.U8();
			uint32_t       nbytes = 0;
			const uint8_t* words  = c.Bytes(&nbytes);
			const int32_t  rr     = c.I32();
			if (c.Bad()) {
				stats->Problem("submit record is cut");
				break;
			}
			if (nbytes != 0 && static_cast<uint64_t>(dw) * 4u > nbytes) {
				// the words the library would parse run past the bytes the record holds (a corrupt record); a record with no
				// words at all is a counts-only submit (the recorder could not read them) and replays as recorded
				stats->Problem("submit record holds fewer words than its dw_num");
				break;
			}
			if (nbytes == 0 && dw != 0 && !rp.image.Covers(addr, static_cast<uint64_t>(dw) * 4u)) {
				// a counts-only submit (the recorder could not read its words) replays only over memory earlier records put
				// there; elsewhere the library would parse unmapped memory: skipped and counted (not a mismatch)
				++stats->submits_unmapped;
				break;
			}
			if (nbytes != 0 && !rp.Mem(addr, words, nbytes, false)) {
				break;
			}
			KytyGpuPacket pkt {};
			pkt.addr   = reinterpret_cast<uint32_t*>(addr); // a guest value in both pointer modes
			pkt.dw_num = dw;
			pkt.flags  = flags;
			++stats->submits;
			stats->submit_words += dw;
			const int r = rec.kind == Kind::SubmitDcb ? api->submit_dcb(&pkt)
			                                          : api->submit_acb(queue, &pkt);
			Expect(stats, rec.kind == Kind::SubmitDcb ? "submit_dcb" : "submit_acb", rr, r);
			break;
		}
		case Kind::Fault: {
			const uint64_t a = c.U64();
			const uint32_t w = c.U32();
			const int32_t  rr = c.I32();
			++stats->faults;
			Expect(stats, "handle_fault", rr, api->handle_fault(a, static_cast<int>(w)));
			break;
		}
		case Kind::Call: {
			const uint32_t idx = c.U32();
			uint64_t regs[9], stack[8], d[8];
			for (auto& v : regs) {
				v = c.U64();
			}
			for (auto& v : stack) {
				v = c.U64();
			}
			for (auto& v : d) {
				v = c.U64();
			}
			if (c.Bad() || idx >= rp.entries.size() || rp.entries[idx] == nullptr) {
				stats->Problem("call of export " + std::to_string(idx) + " has no entry");
				break;
			}
			if (SkipAllCallsFromEnv(std::getenv("KEEL_REPLAY_SKIP_CALLS")) &&
			    !CallAllowed(std::getenv("KEEL_REPLAY_ALLOW_CALLS"), rp.nids[idx], rp.fns[idx])) {
				// parity replay: only the Submit/Mem/Register/... records drive the library
				++stats->calls_skipped;
				break;
			}
			if (IsDuplicateSubmitExport(rp.nids[idx], rp.fns[idx])) {
				// the capture also holds a SubmitDcb/SubmitAcb record for this call, with the packet
				// words; a Call record has only registers, so its Packet pointer points at nothing
				++stats->calls_skipped_submit;
				break;
			}
			++stats->calls;
			InvokeWithRegs(rp.entries[idx], regs, stack, d);
			break;
		}
		case Kind::Mem: {
			const uint64_t addr = c.U64();
			uint32_t       n    = 0;
			const uint8_t* p    = c.Bytes(&n);
			if (c.Bad()) {
				stats->Problem("Mem record is cut");
				break;
			}
			rp.Mem(addr, p, n, true);
			break;
		}
		case Kind::Frame:
			++stats->frames;
			break;
		case Kind::Note:
			RecordRaw(Kind::Note, rec.payload.data(), rec.payload.size());
			break;
		case Kind::HostCallGuest: {
			const uint64_t fn = c.U64();
			uint64_t a[6];
			for (auto& v : a) {
				v = c.U64();
			}
			rp.guest_answers[Replayer::GuestKey(fn, a)] = c.U64();
			break;
		}
		default:
			break; // host callbacks, notes, digests: nothing to drive
		}
		if (opt.stop_on_error && stats->problems.size() != problems_before) {
			rc = 1;
			break;
		}
		if (!inited && rec.kind != Kind::Init && kind != static_cast<uint16_t>(Kind::Note)) {
			stats->Problem("record before a successful init");
			return 2;
		}
	}
	stats->truncated = in.Truncated();
	if (in.Truncated()) {
		stats->Problem("capture is truncated: " + in.Error());
	}
	return rc != 0 || stats->mismatches != 0 ? 1 : 0;
}

std::string FormatStats(const ReplayStats& s) {
	std::string out;
	char        t[256];
	for (unsigned k = 1; k < 32; ++k) {
		if (s.by_kind[k] != 0) {
			std::snprintf(t, sizeof(t), "  %-14s %" PRIu64 "\n", KindName(static_cast<uint16_t>(k)),
			              s.by_kind[k]);
			out += t;
		}
	}
	std::snprintf(t, sizeof(t),
	              "records %" PRIu64 ", calls %" PRIu64 " (skipped duplicate submits %" PRIu64 ", skipped calls %" PRIu64 "), submits %" PRIu64 " (%" PRIu64
	              " words), faults %" PRIu64 ", frames %" PRIu64 ", mem %" PRIu64
	              " bytes, mismatches %" PRIu64 "%s%s\n",
	              s.records, s.calls, s.calls_skipped_submit, s.calls_skipped, s.submits, s.submit_words, s.faults, s.frames, s.mem_bytes,
	              s.mismatches, s.truncated ? ", TRUNCATED" : "", s.submits_unmapped != 0 ? ", counts-only submits over unmapped memory skipped" : "");
	out += t;
	std::snprintf(t, sizeof(t),
	              "host callbacks: log %" PRIu64 " add %" PRIu64 " del %" PRIu64 " deliver %" PRIu64
	              " query %" PRIu64 " protect %" PRIu64 " call_guest %" PRIu64 " (%" PRIu64
	              " unknown) exit %" PRIu64 " main %" PRIu64 "\n",
	              s.cb_log, s.cb_add, s.cb_del, s.cb_deliver, s.cb_query, s.cb_protect,
	              s.cb_call_guest, s.cb_call_guest_unknown, s.cb_exit, s.cb_main);
	out += t;
	for (auto& p : s.problems) {
		out += "  problem: " + p + "\n";
	}
	return out;
}

} // namespace Keel::Cap
