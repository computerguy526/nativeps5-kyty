// SPDX-License-Identifier: GPL-2.0-only
// keel/gmem watch folding (pure): the renderer arms 4 KiB tracker pages, the host protects 16 KiB host pages. A host
// page is armed with the strongest mode of its 4 KiB pages and opened when all are NONE; the host callback runs only when
// that effective mode changes. A refused callback leaves the page as it was armed (the request stays recorded, the next
// change of the page asks the host again). Tests: tests/keel/KeelGmemWatchTests.cpp.
#pragma once

#include "keel/gmem.h"

#include <cstdint>
#include <unordered_map>

namespace Keel::Gmem {

constexpr uint64_t kTrackerPage = 4096;

class WatchFold {
public:
	// Protect(user, addr, size, mode) -> 0 ok, <0 refused.
	using ProtectFn = int (*)(void* user, uint64_t addr, uint64_t size, uint32_t mode);

	WatchFold(uint32_t host_page, ProtectFn fn, void* user)
	    : host_page_(host_page < kTrackerPage ? 16384 : host_page), per_(host_page_ / kTrackerPage), fn_(fn), user_(user) {}

	// Sets the tracker pages of [addr, addr+size) (multiples of 4096) to `mode`. Returns 0 or the first refusal (< 0).
	int Set(uint64_t addr, uint64_t size, uint32_t mode) {
		if (size == 0 || ((addr | size) & (kTrackerPage - 1)) != 0 || mode > KEEL_WATCH_ACCESS) {
			return -1;
		}
		int rc = 0;
		for (uint64_t hp = addr / host_page_; hp <= (addr + size - 1) / host_page_; hp++) {
			Page& pg = pages_[hp];
			if (pg.sub[0] == 0 && pg.sub[1] == 0 && pg.sub[2] == 0 && pg.sub[3] == 0 && pg.n == 0) {
				pg.n = per_ > kMaxSub ? kMaxSub : per_;
			}
			for (uint64_t t = 0; t < per_ && t < kMaxSub; t++) {
				const uint64_t a = hp * host_page_ + t * kTrackerPage;
				if (a >= addr && a < addr + size) {
					pg.sub[t] = static_cast<uint8_t>(mode);
				}
			}
			uint8_t want = 0;
			for (uint64_t t = 0; t < per_ && t < kMaxSub; t++) {
				want = pg.sub[t] > want ? pg.sub[t] : want;
			}
			if (want == pg.armed) {
				folded_++;
			} else {
				const int r = fn_ != nullptr ? fn_(user_, hp * host_page_, host_page_, want) : 0;
				protect_calls_++;
				if (r < 0) {
					refused_++;
					if (rc == 0) {
						rc = r;
					}
				} else {
					pg.armed = want;
				}
			}
			if (want == 0 && pg.armed == 0) {
				pages_.erase(hp);
			}
		}
		return rc;
	}

	// Effective mode of the host page holding addr, as last armed.
	uint32_t Armed(uint64_t addr) const {
		auto it = pages_.find(addr / host_page_);
		return it == pages_.end() ? 0 : it->second.armed;
	}
	// Requested mode of the 4 KiB page holding addr.
	uint32_t Requested(uint64_t addr) const {
		auto it = pages_.find(addr / host_page_);
		if (it == pages_.end()) {
			return 0;
		}
		const uint64_t t = (addr % host_page_) / kTrackerPage;
		return t < kMaxSub ? it->second.sub[t] : 0;
	}
	size_t   Pages() const { return pages_.size(); }
	uint64_t Folded() const { return folded_; }
	uint64_t ProtectCalls() const { return protect_calls_; }
	uint64_t Refused() const { return refused_; }
	uint32_t HostPage() const { return static_cast<uint32_t>(host_page_); }

	// Drops the watches inside [addr, addr+size) (a range was unregistered): no host call, the host unmaps the pages.
	void Forget(uint64_t addr, uint64_t size) {
		if (size == 0) {
			return;
		}
		for (uint64_t hp = addr / host_page_; hp <= (addr + size - 1) / host_page_; hp++) {
			auto it = pages_.find(hp);
			if (it == pages_.end()) {
				continue;
			}
			for (uint64_t t = 0; t < per_ && t < kMaxSub; t++) {
				const uint64_t a = hp * host_page_ + t * kTrackerPage;
				if (a >= addr && a < addr + size) {
					it->second.sub[t] = 0;
				}
			}
			bool any = false;
			for (uint64_t t = 0; t < per_ && t < kMaxSub; t++) {
				any |= it->second.sub[t] != 0;
			}
			if (!any) {
				pages_.erase(it);
			}
		}
	}

private:
	static constexpr uint64_t kMaxSub = 4;
	struct Page {
		uint8_t sub[kMaxSub] = {0, 0, 0, 0};
		uint8_t armed        = 0;
		uint8_t n            = 0;
	};
	uint64_t                         host_page_;
	uint64_t                         per_;
	ProtectFn                        fn_;
	void*                            user_;
	std::unordered_map<uint64_t, Page> pages_;
	uint64_t                         folded_ = 0, protect_calls_ = 0, refused_ = 0;
};

} // namespace Keel::Gmem
