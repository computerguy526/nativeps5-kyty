#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWPREP_CERTSETTLE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWPREP_CERTSETTLE_H_

// KYTY_CERT_SETTLE=0|1|2 (default 0 = off, read once): the steady-state settle of reads that fail a
// draw's commit-time certificate ("certunclean", the serial path).
//
// A prepared draw commits from its slot only while every certified read is clean for a backing
// read: no buffer GPU-dirty bytes, no pending backing publication, no GPU-modified image over it.
// Two states make that predicate refuse bytes whose backing is in fact current, for as long as
// nothing else happens to clean them:
//  - A writable binding of a whole buffer marks every byte GPU-dirty and its tracker pages
//  GPU-owned, written or not
//    (a compute shader binding a 1.6-2 MiB per-draw-constant buffer whose write range cannot be
//    proven). Pages the CPU writes afterwards fault, and the fault drains (publishes) the 512 KiB
//    window around them; constants the CPU wrote before the binding and only reads from now on stay
//    GPU-dirty until such a neighbour drain happens to reach them. Whether it does depends on where
//    the title's next CPU writes land, so the same code runs in one of two modes: ~1-13k
//    certunclean fallbacks per 10 s, or 100-195k per 10 s (500-700 draws per frame on the serial
//    path, about +12 ms per frame of command-processor work) for minutes, until the next
//    whole-buffer binding or a lucky drain.
//  - A GPU-modified colour image that a CPU write superseded (cache/supersededImages.h) whose
//  memory the title reuses
//    for constants.
// KYTY_MOVIE_LEAN's exit settle (movieLean.h) fixed both for the memory a lean movie left behind;
// this is the same sweep for the whole run, independent of the movie mode:
//  - The commit notes the 4 KiB page of the first read a certunclean fallback refuses for buffer
//  GPU-dirty bytes or a
//    pending publication (RefusedPages, at most 64 distinct pages per sweep interval; a full set
//    costs nothing).
//  - Every KYTY_CERT_SETTLE_MS (default 10, i.e. every flip; at least 10) of flips the resolver
//  (CommandProcessor::
//    ExecFlip, GPU thread) hands those pages to BufferCache::SettleRefusedPages
//    (cache/settleBufferBytes.h): the GPU-dirty marks of a page the CPU owns go (1, 2), and with 2
//    a GPU-owned page that the previous sweep kept and no GPU write touched since, whose newest
//    writer has completed and over which no publication, readback, address writer or GPU-modified
//    image is pending, is queued for an eager readback at the next submission: the copy a neighbour
//    fault's drain would make, without the drain's GPU wait. A page the GPU keeps writing is never
//    copied (it is not quiet for a whole interval). A sweep costs a few microseconds; every flip it
//    is, because the reaction time is two sweeps plus the copy: a 100 ms period left 12-18 refused
//    frames per binding (title scene: the shader rebinds ~3 times a second).
//  - Every max(KYTY_CERT_SETTLE_MS, 1000) ms the same sweep releases the GPU ownership of
//  superseded images
//    (TextureCache::ReleaseSupersededGpuOwnership, 1 and 2).
// nps5 rylean3: KYTY_SETTLE_WINDOW_KB=<n> (default off, cache/settleBufferBytes.h SweepWindows): a
// refused page that is stuck by its own facts also takes the GPU-dirty pages of its aligned n KiB
// drain window (512 = the read-drain window), inside its cache buffer, into the sweep, under the
// same rules with a 2-sweep quiet watch of their own; a "SettleWindow 10s:" line counts them. Both
// this sweep and the movie-lean buffer settle use it. With KYTY_CERT_SETTLE on, KYTY_MOVIE_LEAN's
// buffer settle and its refused-read publication stand down (they share the buffer cache's
// stuck-page watch and publish queue); its image settle still runs. Every 10 s while on:
// "CertSettle 10s:" (stdout): fallbacks seen, pages noted, the sweep's decisions (dropped, queued,
// copied, and why pages were kept), images released, sweep time.
//
// This header is the switch-independent logic (tests/CertSettleTests.cpp, synthetic
// buffer-ownership model).

#include <array>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace Libs::Graphics::CertSettle {

struct Config {
	uint32_t mode =
	    0; // 0 off, 1 drop CPU-owned marks + release superseded images, 2 also publish stuck pages
	uint32_t period_ms = 10; // buffer sweep period (10: every flip)
	// nps5 ryvx: KYTY_CERT_SETTLE_QUIET=<n> (default 1 = as before, 1..64): mode 2 publishes a
	// GPU-owned page only after n consecutive sweeps found it watched and unwritten (1: one whole
	// interval). A page a GPU pass rewrites every other frame is quiet in every second interval; n
	// >= 2 never publishes it.
	uint32_t quiet_sweeps = 1;
	// nps5 ryvx: KYTY_CERT_SETTLE_LOG=<n> (default 0): the first n publications print a "CertSettle
	// publish:" line at completion (page, owning buffer, dirty bytes, words the copy changes, words
	// the backing changed in flight).
	uint32_t log_lines = 0;
	// nps5 ryvx: KYTY_CERT_SETTLE_GUARD=1 (default 0): a publication writes back only the bytes the
	// backing still holds as at issue; a byte a writer that does not fault changed while the copy
	// was in flight keeps its value.
	bool                   guard = false;
	[[nodiscard]] bool     On() const noexcept { return mode != 0 && period_ms != 0; }
	[[nodiscard]] uint32_t ImagePeriodMs() const noexcept {
		return period_ms > 1000u ? period_ms : 1000u;
	}
};

constexpr uint32_t MinPeriodMs    = 10;
constexpr uint32_t MaxPeriodMs    = 60000;
constexpr uint32_t MaxQuietSweeps = 64;
constexpr uint32_t MaxLogLines    = 100000;

// `env(name)` returns the value or nullptr (std::getenv in the renderer, a map in the tests).
template <typename Env>
[[nodiscard]] Config ParseConfig(Env&& env) {
	Config cfg;
	if (const char* v = env("KYTY_CERT_SETTLE"); v != nullptr) {
		cfg.mode = std::strcmp(v, "1") == 0 ? 1u : std::strcmp(v, "2") == 0 ? 2u : 0u;
	}
	if (const char* v = env("KYTY_CERT_SETTLE_MS"); v != nullptr && *v != '\0') {
		char*      end   = nullptr;
		const auto value = std::strtoull(v, &end, 10);
		if (end != nullptr && *end == '\0') {
			cfg.period_ms = value == 0            ? 0u
			                : value < MinPeriodMs ? MinPeriodMs
			                : value > MaxPeriodMs ? MaxPeriodMs
			                                      : static_cast<uint32_t>(value);
		}
	}
	if (const char* v = env("KYTY_CERT_SETTLE_QUIET"); v != nullptr && *v != '\0') {
		char*      end   = nullptr;
		const auto value = std::strtoull(v, &end, 10);
		if (end != nullptr && *end == '\0') {
			cfg.quiet_sweeps = value < 1                ? 1u
			                   : value > MaxQuietSweeps ? MaxQuietSweeps
			                                            : static_cast<uint32_t>(value);
		}
	}
	if (const char* v = env("KYTY_CERT_SETTLE_LOG"); v != nullptr && *v != '\0') {
		char*      end   = nullptr;
		const auto value = std::strtoull(v, &end, 10);
		if (end != nullptr && *end == '\0') {
			cfg.log_lines = value > MaxLogLines ? MaxLogLines : static_cast<uint32_t>(value);
		}
	}
	if (const char* v = env("KYTY_CERT_SETTLE_GUARD"); v != nullptr) {
		cfg.guard = std::strcmp(v, "1") == 0;
	}
	if (cfg.period_ms == 0) {
		cfg.mode = 0;
	}
	return cfg;
}

// When a flip sweeps. The first flip arms the schedule; a sweep is due once a whole period has
// passed since the previous one (flips are the clock, so a stalled title sweeps at its next flip).
struct Due {
	bool buffers = false;
	bool images  = false;
};
class Schedule {
public:
	[[nodiscard]] Due OnFlip(const Config& cfg, uint64_t now_ns) noexcept {
		Due due;
		if (!cfg.On()) {
			return due;
		}
		if (!m_armed) {
			m_armed       = true;
			m_last_buffer = now_ns;
			m_last_image  = now_ns;
			return due;
		}
		const uint64_t period = uint64_t {cfg.period_ms} * 1'000'000u;
		const uint64_t images = uint64_t {cfg.ImagePeriodMs()} * 1'000'000u;
		if (now_ns - m_last_buffer >= period) {
			m_last_buffer = now_ns;
			due.buffers   = true;
		}
		if (now_ns - m_last_image >= images) {
			m_last_image = now_ns;
			due.images   = true;
		}
		return due;
	}

private:
	bool     m_armed       = false;
	uint64_t m_last_buffer = 0;
	uint64_t m_last_image  = 0;
};

// The distinct 4 KiB pages of refused reads since the last sweep, in first-refusal order (GPU
// thread). Bounded: once full, the commit skips the attribution walk altogether.
class RefusedPages {
public:
	static constexpr size_t   Capacity  = 64;
	static constexpr uint64_t PageBytes = 4096;
	// False when the page is noted already or the set is full.
	bool Add(uint64_t address) noexcept {
		const auto page = address & ~(PageBytes - 1);
		if (m_count >= Capacity) {
			return false;
		}
		for (size_t i = 0; i < m_count; i++) {
			if (m_pages[i] == page) {
				return false;
			}
		}
		m_pages[m_count++] = page;
		return true;
	}
	[[nodiscard]] bool   Full() const noexcept { return m_count >= Capacity; }
	[[nodiscard]] size_t Count() const noexcept { return m_count; }
	// Copies the pages into `out` (oldest first) and empties the set; returns the count.
	size_t Take(std::array<uint64_t, Capacity>& out) noexcept {
		const auto count = m_count;
		for (size_t i = 0; i < count; i++) {
			out[i] = m_pages[i];
		}
		m_count = 0;
		return count;
	}

private:
	std::array<uint64_t, Capacity> m_pages {};
	size_t                         m_count = 0;
};

// The 10 s window's counters (GPU thread).
struct Window {
	uint64_t fallbacks      = 0; // certunclean fallbacks seen at commit
	uint64_t noted          = 0; // distinct pages noted
	uint64_t skipped_full   = 0; // fallbacks not attributed because the set was full
	uint64_t image_refusals = 0; // first refused read: a GPU-modified image only
	uint64_t clean_refusals =
	    0; // first refused read: none any more (cleaned between the check and the walk)
	uint64_t sweeps          = 0;
	uint64_t sweep_ns        = 0;
	uint64_t pages           = 0; // pages the sweeps looked at
	uint64_t dropped         = 0;
	uint64_t dropped_bytes   = 0;
	uint64_t queued          = 0;
	uint64_t copies          = 0;
	uint64_t kept_clean      = 0; // no GPU-dirty bytes on the page now
	uint64_t kept_pending    = 0; // a publication, readback or address writer pending
	uint64_t kept_running    = 0; // the newest writer has not completed
	uint64_t kept_written    = 0; // not watched for a whole interval, or written in it
	uint64_t kept_image      = 0; // a GPU-modified image over the page
	uint64_t kept_other      = 0; // mode 1 (no publication), tracker states without a rule
	uint64_t image_sweeps    = 0;
	uint64_t images_released = 0;
	uint64_t image_bytes     = 0;
};

// "CertSettle 10s: ..." (no newline). Returns the length written (snprintf semantics).
inline int FormatLine(char* out, size_t size, const Config& cfg, const Window& w, double seconds) {
	const double us_per_sweep =
	    w.sweeps != 0 ? static_cast<double>(w.sweep_ns) / 1000.0 / static_cast<double>(w.sweeps)
	                  : 0.0;
	char quiet[32] = "";
	if (cfg.quiet_sweeps != 1) {
		(void)std::snprintf(quiet, sizeof(quiet), " quiet %u", cfg.quiet_sweeps);
	}
	return std::snprintf(out, size,
	                     "CertSettle %.0fs: mode %u period %u ms%s | fallbacks %" PRIu64
	                     " noted %" PRIu64 " pages (set full %" PRIu64 ", image %" PRIu64
	                     ", clean %" PRIu64 ") | sweeps %" PRIu64 " (%.1f us each) pages %" PRIu64
	                     ": dropped %" PRIu64 " (%" PRIu64 " KiB) queued %" PRIu64
	                     " copied %" PRIu64 "; kept: clean %" PRIu64 " pending %" PRIu64
	                     " running %" PRIu64 " written %" PRIu64 " image %" PRIu64 " other %" PRIu64
	                     " | images: sweeps %" PRIu64 " released %" PRIu64 " (%" PRIu64 " KiB)",
	                     seconds, cfg.mode, cfg.period_ms, quiet, w.fallbacks, w.noted,
	                     w.skipped_full, w.image_refusals, w.clean_refusals, w.sweeps, us_per_sweep,
	                     w.pages, w.dropped, w.dropped_bytes >> 10u, w.queued, w.copies,
	                     w.kept_clean, w.kept_pending, w.kept_running, w.kept_written, w.kept_image,
	                     w.kept_other, w.image_sweeps, w.images_released, w.image_bytes >> 10u);
}

// ---- process state (renderer; read once) ----
[[nodiscard]] inline const Config& ProcessConfig() {
	static const Config cfg =
	    ParseConfig([](const char* name) -> const char* { return std::getenv(name); });
	return cfg;
}
[[nodiscard]] inline bool Enabled() {
	return ProcessConfig().On();
}
struct State {
	RefusedPages refused;
	Schedule     schedule;
	Window       window;
	uint64_t     window_start_ns = 0;
	uint64_t     copies_seen     = 0;
};
// GPU thread only (commit and flip).
[[nodiscard]] inline State& ProcessState() {
	static State state;
	return state;
}

} // namespace Libs::Graphics::CertSettle

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWPREP_CERTSETTLE_H_
