// psm-src: tests/psm/psm_dispcap_stub.mm
// psm-src: tests/psm/psm_ptrcap_stub.cpp
// The write watch of psm_memory.mm: a store by the CPU must never be missed, whatever else happens at
// the same moment, and what NPS5_PSM_WATCH changes. No GPU work, no game.
// -DPSM_WATCH_CONTROL: the adversarial part only, against a psm_memory.mm from before this test.
#define PSM_MEMORY_TESTS 1
#include "graphics/psm/psm_memory.mm"
#include "psm_test.h"

#include <random>
#include <signal.h>
#include <thread>

namespace Guest {
uint64_t g_bias = 0;
uint64_t (*g_call_guest)(uint64_t, const uint64_t*) = nullptr;
} // namespace Guest

namespace M = Libs::Graphics::Psm::Memory;

namespace {

constexpr uint64_t MB    = 1u << 20u;
constexpr uint64_t Page  = 16384;
constexpr uint64_t Base  = 0x200000000ull;
constexpr uint64_t Arena = uint64_t {1} << 30u;

std::atomic<int> g_traps {0};

void Trap(int sig, siginfo_t* info, void*) {
	const auto host = reinterpret_cast<uint64_t>(info->si_addr);
	g_traps++;
	// The bias wraps when the arena lies below Base (it depends on where mmap puts it).
	if (host - (Guest::g_bias + Base) < Arena && M::HandleFault(host - Guest::g_bias, true)) {
		return;
	}
	signal(sig, SIG_DFL);
}

uint32_t* Words(uint64_t guest) {
	return Guest::Ptr<uint32_t>(guest);
}

void SetUp() {
	static bool done = false;
	if (done) return;
	done    = true;
	void* p = mmap(nullptr, Arena, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
	PSM_CHECK(p != MAP_FAILED);
	Guest::g_bias = reinterpret_cast<uint64_t>(p) - Base;
	M::OnMap(Base, Arena);
	struct sigaction sa {};
	sa.sa_sigaction = Trap;
	sa.sa_flags     = SA_SIGINFO;
	sigaction(SIGBUS, &sa, nullptr);
	sigaction(SIGSEGV, &sa, nullptr);
}

// What a texture keeps and how psm_texture.mm's EnsureCurrent decides to read guest memory again.
struct Copy {
	uint64_t              at = 0, pages = 0;
	bool                  has = false;
	uint64_t              epoch = 0, stamp = 0, version = 0;
	uint64_t              reads = 0;
	std::vector<uint32_t> words; // the first and the last word of each page

	Copy(uint64_t address, uint64_t count): at(address), pages(count), words(count * 2) {}
	void Read() {
		reads++;
		for (uint64_t p = 0; p < pages; p++) {
			words[p * 2]     = __atomic_load_n(Words(at + p * Page), __ATOMIC_RELAXED);
			words[p * 2 + 1] = __atomic_load_n(Words(at + p * Page + Page - 4), __ATOMIC_RELAXED);
		}
	}
	void Ensure() {
		const auto e = M::Epoch();
		if (has && e == epoch) return;
#ifndef PSM_WATCH_CONTROL
		const auto s = M::Stamp(at, pages * Page);
		if (has && s != 0 && s == stamp) {
			epoch = e;
			return;
		}
		stamp = s;
#endif
		epoch        = e;
		const auto v = M::Version(at, pages * Page);
		if (has && v == version) return;
		version = v;
		has     = true;
		Read();
	}
	uint64_t Wrong() const {
		uint64_t n = 0;
		for (uint64_t p = 0; p < pages; p++) {
			n += words[p * 2] != *Words(at + p * Page);
			n += words[p * 2 + 1] != *Words(at + p * Page + Page - 4);
		}
		return n;
	}
};

// Rounds of: writers store at random pages and moments while the reader keeps its copy current; when
// the writers rest, one more check must leave the copy equal to memory.
void Adversary(const char* name, uint32_t mode, int writers, double seconds) {
#ifndef PSM_WATCH_CONTROL
	M::SetWatchMode(mode);
#endif
	constexpr uint64_t Pages = 600; // over three 4 MiB regions
	const uint64_t     at    = Base + 2 * MB + 5 * Page;
	// A second texture over a part of the first (a pool, an atlas), and one behind its last page.
	Copy                  a(at, Pages), b(at + 100 * Page, 300), c(at + Pages * Page, 4);
	std::atomic<uint32_t> value {1};
	std::atomic<uint64_t> round {0};
	std::atomic<int>      busy {0};
	std::atomic<bool>     stop {false};
	std::vector<std::thread> threads;
	for (int w = 0; w < writers; w++) {
		threads.emplace_back([&, w] {
			std::mt19937_64 rng(uint64_t(w) * 977 + 13);
			uint64_t        seen = 0;
			for (;;) {
				uint64_t now;
				while ((now = round.load(std::memory_order_acquire)) == seen) {
					if (stop) return;
				}
				seen = now;
				for (uint64_t spin = rng() % 400; spin != 0; spin--) __asm__ volatile("yield");
				const uint64_t page  = rng() % Pages;
				const auto     store = [&](uint64_t address) {
                    __atomic_store_n(Words(address), value.fetch_add(1), __ATOMIC_RELAXED);
				};
				switch (rng() % 7) {
					case 0: // a walk up
						for (uint64_t p = page; p < std::min(page + 20, Pages); p++) store(at + p * Page);
						break;
					case 1: // a walk down
						for (uint64_t p = page; p > 0 && p + 12 > page; p--) store(at + p * Page);
						break;
					case 2: { // over the border of two pages
						const uint64_t p = std::max<uint64_t>(page, 1);
						struct __attribute__((packed)) Two {
							uint64_t v;
						};
						const uint64_t v = value.fetch_add(1);
						reinterpret_cast<volatile Two*>(Words(at + p * Page - 4))->v = v << 32u | v;
						break;
					}
					case 3: { // the command processor: around the watch
						const uint32_t v = value.fetch_add(1);
						(void)M::Write(at + page * Page, &v, 4);
						break;
					}
					case 4: // a page written again and again
						for (int i = 0; i < 12; i++) store(at + page * Page);
						break;
					case 5: store(at + Pages * Page + (page % 4) * Page); break; // the neighbour
					default: store(at + page * Page); break;
				}
				busy.fetch_sub(1, std::memory_order_acq_rel);
			}
		});
	}
	uint64_t       rounds = 0, missed = 0;
	const int      traps  = g_traps;
	const uint64_t end    = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) + uint64_t(seconds * 1e9);
	const uint64_t last   = end + uint64_t(30e9); // a busy machine: until there were enough rounds to count
	for (uint64_t now = 0; (now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) < end || (rounds <= 100 && now < last);) {
		rounds++;
		busy.store(writers, std::memory_order_release);
		round.fetch_add(1, std::memory_order_acq_rel);
		do {
			a.Ensure();
			b.Ensure();
			c.Ensure();
		} while (busy.load(std::memory_order_acquire) != 0);
		a.Ensure();
		b.Ensure();
		c.Ensure();
		missed += a.Wrong() + b.Wrong() + c.Wrong() != 0;
	}
	stop = true;
	for (auto& t: threads) t.join();
	std::printf("%-28s mode %u, %d writers: %llu rounds, %d traps, %llu/%llu/%llu reads, MISSED in %llu\n", name, mode, writers,
	            (unsigned long long)rounds, g_traps - traps, (unsigned long long)a.reads, (unsigned long long)b.reads,
	            (unsigned long long)c.reads, (unsigned long long)missed);
	PSM_CHECK(rounds > 100);
	PSM_CHECK(missed == 0);
#ifndef PSM_WATCH_CONTROL
	M::SetWatchMode(0);
#endif
}

} // namespace

PSM_TEST(no_store_is_missed) {
	SetUp();
#ifdef PSM_WATCH_CONTROL
	Adversary("control", 0, 1, 3.0);
	Adversary("control", 0, 3, 3.0);
#else
	for (uint32_t mode = 0; mode < 4; mode++) {
		Adversary("stores against checks", mode, 1, 1.5);
		Adversary("stores against checks", mode, 3, 1.5);
	}
#endif
}

#ifndef PSM_WATCH_CONTROL

// Every store into [at, +bytes), one per 4 KiB, counted in traps.
static int Walk(uint64_t at, uint64_t bytes) {
	const int before = g_traps;
	for (uint64_t o = 0; o < bytes; o += 4096) Words(at + o)[1]++;
	return g_traps - before;
}

PSM_TEST(a_store_opens_the_whole_watched_range) {
	SetUp();
	const uint64_t t = Base + 64 * MB, bytes = 2 * MB;
	M::SetWatchMode(0);
	(void)M::Version(t, bytes);
	const int pages = Walk(t, bytes);
	M::SetWatchMode(M::WatchRanges);
	const auto v = M::Version(t, bytes);
	const int ranges = Walk(t, bytes);
	std::printf("2 MiB rewritten: %d traps by page, %d by range\n", pages, ranges);
	PSM_CHECK(pages > 4 && ranges == 1);
	PSM_CHECK(M::Version(t, bytes) != v);
	// In any order.
	const int before = g_traps;
	for (int p = 127; p >= 0; p -= 3) Words(t + uint64_t(p) * Page)[0]++;
	PSM_CHECK(g_traps - before == 1);

	// Two textures and a page they share: each opens its own pages only; the shared page is neither's.
	const uint64_t x = Base + 80 * MB, y = x + 9 * Page;
	(void)M::Version(x, 10 * Page);
	(void)M::Version(y, 10 * Page);
	const auto vy = M::PeekVersion(y, 10 * Page), vx = M::PeekVersion(x, 10 * Page);
	Words(x + 2 * Page)[0]++; // x alone
	PSM_CHECK(M::PeekVersion(x, 10 * Page) != vx);
	PSM_CHECK(M::PeekVersion(y, 10 * Page) == vy);
	Words(x + 9 * Page)[0]++; // the shared page: both, and no other page of y
	PSM_CHECK(M::PeekVersion(y, 10 * Page) == vy + 1);
	PSM_CHECK(M::PeekVersion(y + Page, 9 * Page) == M::PeekVersion(y + Page, 9 * Page));
	const int still = g_traps;
	Words(y + 5 * Page)[0]++;
	PSM_CHECK(g_traps == still + 1); // y's own pages were still watched

	// A range over a region border opens the part in the region of the store.
	const uint64_t z = Base + 100 * MB - 4 * Page;
	(void)M::Version(z, 8 * Page);
	const int at = g_traps;
	for (uint64_t p = 0; p < 8; p++) Words(z + p * Page)[0]++;
	PSM_CHECK(g_traps == at + 2);

	// Memory used again for another texture: the old extent does not count.
	const uint64_t w = Base + 112 * MB;
	(void)M::Version(w, 16 * Page);
	Words(w)[0]++; // all 16 open
	(void)M::Version(w + 4 * Page, 4 * Page);
	const auto vw = M::PeekVersion(w + 4 * Page, 4 * Page);
	Words(w)[0]++;
	Words(w + 12 * Page)[0]++;
	PSM_CHECK(M::PeekVersion(w + 4 * Page, 4 * Page) == vw);
	Words(w + 5 * Page)[0]++;
	PSM_CHECK(M::PeekVersion(w + 4 * Page, 4 * Page) == vw + 4);
	M::SetWatchMode(0);
}

PSM_TEST(a_stamp_stands_for_the_range) {
	SetUp();
	const uint64_t t = Base + 128 * MB, far = Base + 200 * MB;
	M::SetWatchMode(0);
	PSM_CHECK(M::Stamp(t, MB) == 0);
	M::SetWatchMode(M::WatchStamps);
	const auto s0 = M::Stamp(t, 6 * MB);
	(void)M::Version(t, 6 * MB);
	(void)M::Version(far, MB);
	PSM_CHECK(s0 != 0 && M::Stamp(t, 6 * MB) == s0); // being watched is no change
	const auto e0 = M::Epoch();
	Words(far)[0]++; // elsewhere
	PSM_CHECK(M::Epoch() != e0 && M::Stamp(t, 6 * MB) == s0);
	Words(t + 5 * MB)[0]++; // the second region of the range
	const auto s1 = M::Stamp(t, 6 * MB);
	PSM_CHECK(s1 != s0);
	Words(t + 5 * MB)[1]++; // open: not seen until it is watched again
	PSM_CHECK(M::Stamp(t, 6 * MB) == s1);
	(void)M::Version(t, 6 * MB);
	Words(t + 5 * MB)[2]++;
	const auto s2 = M::Stamp(t, 6 * MB);
	PSM_CHECK(s2 != s1);
	M::MarkGpuWritten(t + 4096, 64);
	const auto s3 = M::Stamp(t, 6 * MB);
	PSM_CHECK(s3 != s2);
	PSM_CHECK(M::NoteCpuWrite(t, 4)); // a file read into it, a write of the command processor
	PSM_CHECK(M::Stamp(t, 6 * MB) != s3);
	M::SetWatchMode(0);
}

// A page the host would not protect: every check takes it as written, and no store hangs.
PSM_TEST(a_page_that_cannot_be_watched_counts_as_written) {
	SetUp();
	const uint64_t t = Base + 300 * MB;
	for (uint32_t mode = 0; mode < 4; mode++) {
		M::SetWatchMode(mode);
		M::g_test_refuse = true;
		Copy copy(t, 8);
		copy.Ensure();
		for (uint32_t i = 1; i < 20; i++) {
			Words(t + 3 * Page)[0] = mode * 100 + i;
			copy.Ensure();
			PSM_CHECK(copy.Wrong() == 0);
		}
		M::g_test_refuse = false;
		copy.Ensure();
		const auto reads = copy.reads;
		copy.Ensure();
		copy.Ensure();
		PSM_CHECK(copy.reads == reads); // watched again
		Words(t + 3 * Page)[0] = 7777;
		copy.Ensure();
		PSM_CHECK(copy.Wrong() == 0);
		(void)M::NoteCpuWrite(t, 8 * Page);
	}
	M::SetWatchMode(0);
}

PSM_TEST(what_it_costs) {
	SetUp();
	const auto now = [] { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); };
	const uint64_t t = Base + 400 * MB;
	(void)M::Version(t, 64 * MB);
	uint64_t sum = 0, start = now();
	for (int i = 0; i < 2000; i++) sum += M::Version(t, 64 * MB);
	const double version = double(now() - start) / 2000;
	M::SetWatchMode(M::WatchStamps);
	start = now();
	for (int i = 0; i < 2000; i++) sum += M::Stamp(t, 64 * MB);
	const double stamp = double(now() - start) / 2000;
	M::SetWatchMode(0);
	// A trap and its way back; what arming one page and 4 MiB takes.
	start = now();
	for (int i = 0; i < 2000; i++) Words(t + uint64_t(i % 2000) * 2 * Page)[0] = 1;
	const double trap = double(now() - start) / 2000;
	start = now();
	for (int i = 0; i < 2000; i++) (void)M::Version(t + uint64_t(i) * 2 * Page, Page);
	const double arm = double(now() - start) / 2000;
	(void)M::NoteCpuWrite(t, 64 * MB);
	start = now();
	for (int i = 0; i < 16; i++) (void)M::Version(t + uint64_t(i) * 4 * MB, 4 * MB);
	const double arm4 = double(now() - start) / 16;
	char line[1024];
	M::FormatWatchStats(line, sizeof(line), 1);
	std::printf("64 MiB checked by counters %.0f ns, by stamps %.0f ns; a trap %.2f us, arming a page %.2f us, 4 MiB %.2f us (%llu)\n%s\n",
	            version, stamp, trap * 1e-3, arm * 1e-3, arm4 * 1e-3, (unsigned long long)(sum & 1u), line);
	PSM_CHECK(stamp < version);
}

#endif

PSM_TEST_MAIN()
