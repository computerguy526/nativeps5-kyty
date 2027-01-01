#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_MEM_GROWTH_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_MEM_GROWTH_H_

// psm: default-off memory growth diagnostic (NPS5_PSM_MEM_GROWTH=1).
// Logs, every N frames (default 60; NPS5_PSM_MEM_GROWTH=<N> or NPS5_PSM_MEM_GROWTH_EVERY=<N>),
// the top allocation classes by bytes and count with deltas (targets, textures, views, heaps,
// windows), plus the top growing guest surface addresses/shapes.
// Pure C++ (no Metal / Objective-C): unit tested in tests/psm/psm_tex_reuse_test.cpp.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::Psm::MemGrowth {

enum class ClassId : uint8_t { Targets = 0, Textures = 1, Views = 2, Heaps = 3, Windows = 4, Count = 5 };

inline constexpr size_t kClassCount = static_cast<size_t>(ClassId::Count);

[[nodiscard]] constexpr const char* ClassName(ClassId id) noexcept {
	switch (id) {
		case ClassId::Targets: return "targets";
		case ClassId::Textures: return "textures";
		case ClassId::Views: return "views";
		case ClassId::Heaps: return "heaps";
		case ClassId::Windows: return "windows";
		case ClassId::Count: break;
	}
	return "?";
}

struct Config {
	bool     enabled      = false;
	uint32_t every_frames = 60;
};

namespace Detail {
[[nodiscard]] inline int64_t ParseInt(const char* text, int64_t fallback) noexcept {
	if (text == nullptr || *text == 0) {
		return fallback;
	}
	char*      end = nullptr;
	const auto v   = std::strtoll(text, &end, 0);
	return end != text ? v : fallback;
}
} // namespace Detail

[[nodiscard]] inline Config FromEnv(const char* growth, const char* every) noexcept {
	Config        c;
	const int64_t g = Detail::ParseInt(growth, 0);
	if (g <= 0) {
		return c;
	}
	c.enabled = true;
	int64_t n = g > 1 ? g : 60;
	if (const int64_t e = Detail::ParseInt(every, 0); e > 0) {
		n = e;
	}
	c.every_frames = static_cast<uint32_t>(std::clamp<int64_t>(n, 1, 10000));
	return c;
}

[[nodiscard]] inline Config FromEnv() noexcept {
	return FromEnv(std::getenv("NPS5_PSM_MEM_GROWTH"), std::getenv("NPS5_PSM_MEM_GROWTH_EVERY"));
}

struct ClassStat {
	uint64_t count = 0;
	uint64_t bytes = 0;
};

struct AddrStat {
	uint64_t address     = 0;
	uint64_t bytes       = 0;
	uint32_t live        = 0;
	uint32_t ro          = 0;
	uint32_t targets     = 0;
	uint32_t mirrored    = 0;
	uint32_t width       = 0;
	uint32_t height      = 0;
	uint32_t depth_layer = 1;
	uint32_t pixel_format = 0;
};

struct Snapshot {
	uint64_t frame                     = 0;
	uint64_t time_ns                   = 0;
	uint64_t footprint_bytes           = 0;
	uint64_t device_bytes              = 0;
	uint64_t mapped_bytes              = 0;
	uint64_t mirrored_count            = 0;
	uint64_t mirrored_bytes            = 0;
	uint64_t compare_nondepth_lookups  = 0; // ResolveSurface calls with use.depth_compare && !w.format.depth
	uint64_t addr_cap_evictions        = 0;
	uint64_t view_cap_evictions        = 0;
	std::array<ClassStat, kClassCount> classes {};
	std::vector<AddrStat>              addrs;
};

struct ClassDelta {
	ClassId  id          = ClassId::Targets;
	uint64_t count       = 0;
	uint64_t bytes       = 0;
	int64_t  delta_count = 0;
	int64_t  delta_bytes = 0;
};

struct AddrDelta {
	AddrStat now;
	int64_t  delta_bytes = 0;
	int64_t  delta_live  = 0;
};

struct Report {
	uint64_t frame         = 0;
	uint64_t delta_frames  = 0;
	double   delta_sec     = 0.0;
	int64_t  delta_foot    = 0;
	int64_t  delta_device  = 0;
	uint64_t delta_cmp_nd  = 0;
	std::array<ClassDelta, kClassCount> by_bytes {};
	std::array<ClassDelta, kClassCount> by_count {};
	ClassDelta                          top_bytes_grower {};
	ClassDelta                          top_count_grower {};
	std::vector<AddrDelta>              top_addrs;
	std::string                         summary_line;
	std::string                         addrs_line;
};

class Tracker {
public:
	explicit Tracker(Config cfg = {}): m_cfg(cfg) {}

	void Reset(Config cfg) {
		m_cfg      = cfg;
		m_has_prev = false;
		m_prev     = {};
		m_prev_addrs.clear();
	}

	[[nodiscard]] const Config& GetConfig() const noexcept { return m_cfg; }

	[[nodiscard]] bool ShouldSample(uint64_t frame) const noexcept {
		return m_cfg.enabled && m_cfg.every_frames != 0 && frame != 0 && (frame % m_cfg.every_frames) == 0;
	}

	Report Step(const Snapshot& snap) {
		Report r;
		r.frame = snap.frame;
		if (m_has_prev) {
			r.delta_frames = snap.frame > m_prev.frame ? snap.frame - m_prev.frame : 0;
			r.delta_sec    = snap.time_ns > m_prev.time_ns ? double(snap.time_ns - m_prev.time_ns) * 1e-9 : 0.0;
			r.delta_foot   = static_cast<int64_t>(snap.footprint_bytes) - static_cast<int64_t>(m_prev.footprint_bytes);
			r.delta_device = static_cast<int64_t>(snap.device_bytes) - static_cast<int64_t>(m_prev.device_bytes);
			r.delta_cmp_nd = snap.compare_nondepth_lookups - m_prev.compare_nondepth_lookups;
		}
		std::array<ClassDelta, kClassCount> deltas {};
		for (size_t i = 0; i < kClassCount; i++) {
			auto& d       = deltas[i];
			d.id          = static_cast<ClassId>(i);
			d.count       = snap.classes[i].count;
			d.bytes       = snap.classes[i].bytes;
			d.delta_count = m_has_prev ? static_cast<int64_t>(d.count) - static_cast<int64_t>(m_prev.classes[i].count) : 0;
			d.delta_bytes = m_has_prev ? static_cast<int64_t>(d.bytes) - static_cast<int64_t>(m_prev.classes[i].bytes) : 0;
		}
		r.by_bytes = deltas;
		std::sort(r.by_bytes.begin(), r.by_bytes.end(), [](const ClassDelta& a, const ClassDelta& b) {
			if (a.bytes != b.bytes) return a.bytes > b.bytes;
			if (a.delta_bytes != b.delta_bytes) return a.delta_bytes > b.delta_bytes;
			return a.count > b.count;
		});
		r.by_count = deltas;
		std::sort(r.by_count.begin(), r.by_count.end(), [](const ClassDelta& a, const ClassDelta& b) {
			if (a.count != b.count) return a.count > b.count;
			if (a.delta_count != b.delta_count) return a.delta_count > b.delta_count;
			return a.bytes > b.bytes;
		});
		r.top_bytes_grower = *std::max_element(deltas.begin(), deltas.end(), [](const ClassDelta& a, const ClassDelta& b) {
			if (a.delta_bytes != b.delta_bytes) return a.delta_bytes < b.delta_bytes;
			return a.bytes < b.bytes;
		});
		r.top_count_grower = *std::max_element(deltas.begin(), deltas.end(), [](const ClassDelta& a, const ClassDelta& b) {
			if (a.delta_count != b.delta_count) return a.delta_count < b.delta_count;
			return a.count < b.count;
		});

		std::unordered_map<uint64_t, std::pair<uint64_t, uint32_t>> next_addrs;
		next_addrs.reserve(snap.addrs.size());
		for (const auto& a: snap.addrs) {
			next_addrs[a.address] = {a.bytes, a.live};
			int64_t d_bytes = 0;
			int64_t d_live  = 0;
			if (m_has_prev) {
				if (const auto it = m_prev_addrs.find(a.address); it != m_prev_addrs.end()) {
					d_bytes = static_cast<int64_t>(a.bytes) - static_cast<int64_t>(it->second.first);
					d_live  = static_cast<int64_t>(a.live) - static_cast<int64_t>(it->second.second);
				} else {
					d_bytes = static_cast<int64_t>(a.bytes);
					d_live  = static_cast<int64_t>(a.live);
				}
			}
			if (a.bytes > 0 || d_bytes > 0 || a.live > 1) {
				r.top_addrs.push_back({a, d_bytes, d_live});
			}
		}
		std::sort(r.top_addrs.begin(), r.top_addrs.end(), [](const AddrDelta& a, const AddrDelta& b) {
			if (a.delta_bytes != b.delta_bytes) return a.delta_bytes > b.delta_bytes;
			if (a.now.bytes != b.now.bytes) return a.now.bytes > b.now.bytes;
			return a.now.live > b.now.live;
		});
		if (r.top_addrs.size() > 5) {
			r.top_addrs.resize(5);
		}

		constexpr double kMiB = 1048576.0;
		const double foot_rate = r.delta_sec > 0.0 ? (double(r.delta_foot) / kMiB) / r.delta_sec : 0.0;
		char         buf[1024];
		std::snprintf(
		    buf, sizeof(buf),
		    "mem-growth f%llu (+%lluf %.2fs): foot %.1fMB (%+.1fMB %+.1fMB/s) dev %.1fMB (%+.1fMB) | "
		    "top-bytes: %s (%+.1fMB %+lld) top-cnt: %s (%+lld %+.1fMB) | "
		    "mirrored %llu (%.1fMB) cmp_nondepth +%llu | by-bytes:",
		    static_cast<unsigned long long>(r.frame), static_cast<unsigned long long>(r.delta_frames), r.delta_sec,
		    double(snap.footprint_bytes) / kMiB, double(r.delta_foot) / kMiB, foot_rate,
		    double(snap.device_bytes) / kMiB, double(r.delta_device) / kMiB, ClassName(r.top_bytes_grower.id),
		    double(r.top_bytes_grower.delta_bytes) / kMiB, static_cast<long long>(r.top_bytes_grower.delta_count),
		    ClassName(r.top_count_grower.id), static_cast<long long>(r.top_count_grower.delta_count),
		    double(r.top_count_grower.delta_bytes) / kMiB, static_cast<unsigned long long>(snap.mirrored_count),
		    double(snap.mirrored_bytes) / kMiB, static_cast<unsigned long long>(r.delta_cmp_nd));
		r.summary_line = buf;
		for (const auto& c: r.by_bytes) {
			std::snprintf(buf, sizeof(buf), " %s=%.1fMB(%+.1f) n=%llu(%+lld)", ClassName(c.id),
			              double(c.bytes) / kMiB, double(c.delta_bytes) / kMiB,
			              static_cast<unsigned long long>(c.count), static_cast<long long>(c.delta_count));
			r.summary_line += buf;
		}
		if (snap.addr_cap_evictions != 0 || snap.view_cap_evictions != 0) {
			std::snprintf(buf, sizeof(buf), " | evict addr=%llu view=%llu",
			              static_cast<unsigned long long>(snap.addr_cap_evictions),
			              static_cast<unsigned long long>(snap.view_cap_evictions));
			r.summary_line += buf;
		}

		if (!r.top_addrs.empty()) {
			r.addrs_line = "mem-growth top-addrs:";
			for (const auto& a: r.top_addrs) {
				std::snprintf(buf, sizeof(buf),
				              " 0x%llx=%.1fMB(%+.1f) n=%u(%+lld ro=%u tgt=%u mir=%u) %ux%ux%u pf%u;",
				              static_cast<unsigned long long>(a.now.address), double(a.now.bytes) / kMiB,
				              double(a.delta_bytes) / kMiB, a.now.live, static_cast<long long>(a.delta_live),
				              a.now.ro, a.now.targets, a.now.mirrored, a.now.width, a.now.height, a.now.depth_layer,
				              a.now.pixel_format);
				r.addrs_line += buf;
			}
		}

		m_prev       = snap;
		m_prev_addrs = std::move(next_addrs);
		m_has_prev   = true;
		return r;
	}

private:
	Config                                                      m_cfg;
	bool                                                        m_has_prev = false;
	Snapshot                                                    m_prev;
	std::unordered_map<uint64_t, std::pair<uint64_t, uint32_t>> m_prev_addrs;
};

} // namespace Libs::Graphics::Psm::MemGrowth

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_MEM_GROWTH_H_
