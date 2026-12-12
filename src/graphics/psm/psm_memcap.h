#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_MEMCAP_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_MEMCAP_H_

// psmetal: how many shader/pipeline/kernel builds may run at once as the process nears its memory limit (USER 12-13,
// v2.0: a first start with cold caches must not end on the memory guard, and 16 GB Macs must survive it).
//
// The self guard (hybrid/kytyGpuBridge.cpp) samples the footprint every 250 ms (the number it compares with
// NPS5_SELF_MEM_LIMIT_MB, compressed pages counted as it counts them) and hands it here. Far from the limit every build
// runs as before; as the headroom shrinks below the marks the pool steps down: all -> half -> one -> no new background
// builds. Steps down at once, back up one step at a time once the headroom has stayed a margin above the mark for a while.
// A build something waits for (the game's draw or dispatch, the held first draw, what the game asked for) is never held
// at 0: it still builds, alone if need be.
//
//   NPS5_PSM_BUILD_MEMCAP=0           off (default on; without a memory limit it does nothing either)
//   NPS5_PSM_BUILD_MEMCAP_MB=a,b,c    headroom marks in MiB for half / one / pause (default 3072,1536,768)
//   NPS5_PSM_BUILD_MEMCAP_RISE=m,ms   back up: headroom above the mark + m MiB for ms ms (default 512,2000)
//
// Header only, no Metal (tests/psm/psm_memcap_test.cpp).

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace Libs::Graphics::Psm::MemCap {

enum class Level : uint8_t { Full = 0, Half = 1, One = 2, Pause = 3 };

[[nodiscard]] constexpr const char* Name(Level level) noexcept {
	switch (level) {
		case Level::Full: return "all";
		case Level::Half: return "half";
		case Level::One: return "one";
		case Level::Pause: return "paused";
	}
	return "?";
}

// Builds that may run at once at a level, given the count the pool runs with otherwise (full >= 1). needed: something
// waits for the build; it is never held at 0.
[[nodiscard]] constexpr uint32_t Cap(Level level, uint32_t full, bool needed) noexcept {
	full             = std::max(full, 1u);
	uint32_t   cap   = full;
	switch (level) {
		case Level::Full: cap = full; break;
		case Level::Half: cap = std::max(1u, full / 2u); break;
		case Level::One: cap = 1; break;
		case Level::Pause: cap = 0; break;
	}
	return needed ? std::max(cap, 1u) : cap;
}

struct Config {
	bool     enabled   = true;
	uint64_t half_mib  = 3072; // headroom below this: half
	uint64_t one_mib   = 1536; // ... one
	uint64_t pause_mib = 768;  // ... no new background builds
	uint64_t rise_mib  = 512;  // back up one step: headroom >= the mark + this ...
	uint64_t rise_ms   = 2000; // ... for this long
};

namespace Detail {
// "a,b,c" -> up to n unsigned numbers; false when anything does not parse.
inline bool Numbers(const char* text, uint64_t* out, int n) {
	if (text == nullptr || *text == 0) {
		return false;
	}
	const char* p = text;
	for (int i = 0; i < n; i++) {
		char*      end = nullptr;
		const auto v   = std::strtoull(p, &end, 10);
		if (end == p) {
			return false;
		}
		out[i] = v;
		if (i + 1 < n) {
			if (*end != ',') {
				return false;
			}
			p = end + 1;
		} else if (*end != 0) {
			return false;
		}
	}
	return true;
}
} // namespace Detail

// The words. Marks that do not parse or are not strictly falling (half > one > pause) keep the defaults.
[[nodiscard]] inline Config FromEnv(const char* on, const char* marks, const char* rise) {
	Config c;
	c.enabled = !(on != nullptr && on[0] == '0' && on[1] == 0);
	uint64_t m[3] {};
	if (Detail::Numbers(marks, m, 3) && m[0] > m[1] && m[1] > m[2] && m[0] <= 65536) {
		c.half_mib  = m[0];
		c.one_mib   = m[1];
		c.pause_mib = m[2];
	}
	uint64_t r[2] {};
	if (Detail::Numbers(rise, r, 2) && r[0] <= 16384 && r[1] <= 600000) {
		c.rise_mib = r[0];
		c.rise_ms  = r[1];
	}
	return c;
}
[[nodiscard]] inline Config FromEnv() {
	return FromEnv(std::getenv("NPS5_PSM_BUILD_MEMCAP"), std::getenv("NPS5_PSM_BUILD_MEMCAP_MB"), std::getenv("NPS5_PSM_BUILD_MEMCAP_RISE"));
}

// Fed the counted footprint and the limit (MiB) by one thread; the level it gives is read by the pool.
class Controller {
public:
	explicit Controller(Config config = {}): m_config(config) {}

	// True when the level changed. limit 0 (no memory limit) or off: always Full.
	bool Step(uint64_t counted_mib, uint64_t limit_mib, uint64_t now_ms) {
		m_headroom = limit_mib > counted_mib ? limit_mib - counted_mib : 0;
		Level target = Level::Full;
		if (m_config.enabled && limit_mib != 0) {
			target = Target(m_headroom);
		}
		const Level before = m_level;
		if (target > m_level) { // tighter: at once, straight to where the headroom is
			m_level   = target;
			m_rising  = false;
			m_lowest  = std::max(m_lowest, m_level);
		} else if (target < m_level) { // looser: one step, once the headroom stayed above the mark + margin
			const bool clear = !m_config.enabled || limit_mib == 0 || m_headroom >= Mark(m_level) + m_config.rise_mib;
			if (!clear) {
				m_rising = false;
			} else if (!m_rising) {
				m_rising = true;
				m_since  = now_ms;
			}
			if (clear && (now_ms - m_since >= m_config.rise_ms || !m_config.enabled || limit_mib == 0)) {
				m_level  = static_cast<Level>(static_cast<uint8_t>(m_level) - 1);
				m_rising = true; // (the next step up counts from this one)
				m_since  = now_ms;
			}
		} else {
			m_rising = false;
		}
		if (m_level != before) {
			m_steps++;
			return true;
		}
		return false;
	}

	[[nodiscard]] Level    Current() const noexcept { return m_level; }
	[[nodiscard]] Level    Lowest() const noexcept { return m_lowest; } // the tightest level reached
	[[nodiscard]] uint64_t Headroom() const noexcept { return m_headroom; }
	[[nodiscard]] uint32_t Steps() const noexcept { return m_steps; }
	[[nodiscard]] const Config& GetConfig() const noexcept { return m_config; }

	// The headroom mark below which a level starts (Full: none).
	[[nodiscard]] uint64_t Mark(Level level) const noexcept {
		switch (level) {
			case Level::Full: return UINT64_MAX;
			case Level::Half: return m_config.half_mib;
			case Level::One: return m_config.one_mib;
			case Level::Pause: return m_config.pause_mib;
		}
		return 0;
	}

private:
	[[nodiscard]] Level Target(uint64_t headroom) const noexcept {
		if (headroom < m_config.pause_mib) {
			return Level::Pause;
		}
		if (headroom < m_config.one_mib) {
			return Level::One;
		}
		if (headroom < m_config.half_mib) {
			return Level::Half;
		}
		return Level::Full;
	}

	Config   m_config;
	Level    m_level    = Level::Full;
	Level    m_lowest   = Level::Full;
	uint64_t m_headroom = 0, m_since = 0;
	uint32_t m_steps    = 0;
	bool     m_rising   = false;
};

// The line for a step (one per change).
[[nodiscard]] inline int FormatStep(char* out, size_t size, Level was, const Controller& c, uint64_t counted_mib, uint64_t limit_mib,
                                    uint32_t full) {
	return std::snprintf(out, size,
	                     "[psm] builds: %llu MiB below the memory limit (%llu of %llu MiB): %s -> %s (background builds at most %u at once, "
	                     "needed ones at least 1)",
	                     static_cast<unsigned long long>(c.Headroom()), static_cast<unsigned long long>(counted_mib),
	                     static_cast<unsigned long long>(limit_mib), Name(was), Name(c.Current()), Cap(c.Current(), full, false));
}

} // namespace Libs::Graphics::Psm::MemCap

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_MEMCAP_H_
