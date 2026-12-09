#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWPREP_CERTUNCLEANDIAG_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWPREP_CERTUNCLEANDIAG_H_

// KYTY_CERT_UNCLEAN_DIAG=1 (diagnostic, default off, read once; drawPrep.cpp): at every commit-time
// `certunclean` fallback, the first read range of the certificate that the exact clean predicates
// refuse, and why: buffer GPU-dirty bytes (Dirty), a pending backing publication (Publication), a
// GPU-modified image over it (Image); 0 = every range is clean by the exact predicates now (the
// verdict came from somewhere else). Tallied per 64 KiB block; every 10 s the top blocks
// ("CertUncleanDiag 10s:"), with the age of each block since it was first seen and the
// renderer's description of the range (images, newest buffer writer) added by the caller.
//
// This header is the switch-independent tally (tests/MovieLeanTests.cpp).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::DrawPrep::CertUncleanDiag {

enum Reason : uint32_t {
	Dirty       = 1u << 0u,
	Publication = 1u << 1u,
	Image       = 1u << 2u,
};

constexpr uint32_t BlockShift = 16;

struct Entry {
	uint64_t block      = 0; // range begin >> BlockShift
	uint32_t reasons    = 0;
	uint64_t count      = 0; // this window
	uint64_t begin      = 0; // an example range of the block
	uint64_t size       = 0;
	uint64_t first_seen = 0; // ns, first window the block appeared in
};

class Tally {
public:
	// A certunclean fallback whose first refused range is [begin, begin + size) for `reasons` (0:
	// none refused now).
	void Note(uint64_t begin, uint64_t size, uint32_t reasons, uint64_t now_ns) {
		m_failures++;
		m_by_reason[reasons & 7u]++;
		const auto key = Key(begin >> BlockShift, reasons);
		auto&      e   = m_entries[key];
		if (e.count == 0) {
			e.block   = begin >> BlockShift;
			e.reasons = reasons;
			e.begin   = begin;
			e.size    = size;
		}
		e.count++;
		auto [it, fresh] = m_first_seen.try_emplace(key, now_ns);
		if (fresh && m_first_seen.size() > MaxRemembered) {
			m_first_seen.clear(); // bounded: ages restart
			m_first_seen.emplace(key, now_ns);
			it = m_first_seen.find(key);
		}
		e.first_seen = it->second;
	}

	[[nodiscard]] uint64_t Failures() const noexcept { return m_failures; }
	// Failures by reason mask (index = mask, 0..7).
	[[nodiscard]] uint64_t ByReason(uint32_t mask) const noexcept { return m_by_reason[mask & 7u]; }

	// The `n` blocks with the most failures this window (ties: lower block first).
	[[nodiscard]] std::vector<Entry> Top(size_t n) const {
		std::vector<Entry> all;
		all.reserve(m_entries.size());
		for (const auto& [key, e]: m_entries) {
			all.push_back(e);
		}
		std::sort(all.begin(), all.end(), [](const Entry& a, const Entry& b) {
			return a.count != b.count
			           ? a.count > b.count
			           : (a.block != b.block ? a.block < b.block : a.reasons < b.reasons);
		});
		if (all.size() > n) {
			all.resize(n);
		}
		return all;
	}
	[[nodiscard]] size_t Blocks() const noexcept { return m_entries.size(); }

	// A new window: counts restart, first-seen times stay.
	void ResetWindow() {
		m_entries.clear();
		m_failures = 0;
		for (auto& v: m_by_reason) {
			v = 0;
		}
	}

private:
	static constexpr size_t MaxRemembered = 65536;
	static uint64_t Key(uint64_t block, uint32_t reasons) { return (block << 3u) | (reasons & 7u); }

	std::unordered_map<uint64_t, Entry>    m_entries;
	std::unordered_map<uint64_t, uint64_t> m_first_seen;
	uint64_t                               m_failures = 0;
	uint64_t                               m_by_reason[8] {};
};

// "dirty|pub|image" or "clean-now".
[[nodiscard]] inline const char* ReasonName(uint32_t reasons) noexcept {
	static const char* const names[8] = {"clean-now", "dirty",          "pub",
	                                     "dirty|pub", "image",          "dirty|image",
	                                     "pub|image", "dirty|pub|image"};
	return names[reasons & 7u];
}

} // namespace Libs::Graphics::DrawPrep::CertUncleanDiag

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWPREP_CERTUNCLEANDIAG_H_
