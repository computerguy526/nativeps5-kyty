#ifndef KYTY_GRAPHICS_PSM_PUBLISH_LINEAR_H_
#define KYTY_GRAPHICS_PSM_PUBLISH_LINEAR_H_

// NPS5_PSM_PUBLISH_LINEAR=1 (default off; a profile row): a LINEAR colour image that a dispatch writes as a storage image
// goes to guest memory right after that dispatch (PublishTarget: a blit of the texture into the memory's window).
//
// Why: psm keeps every image in a private MTLTexture; its texels reach guest memory only for a flip or when a later dispatch
// reads that memory as a buffer (NPS5_PSM_PUBLISH). A game that has the GPU write a CPU-mapped readback (a linear image the
// CPU polls, e.g. an occlusion depth readback with a sentinel in its last texel, PPSA03671) never sees the result and waits
// for ever. Only linear (tile mode 0), single-sample, non-depth images: tiled images are not read by the CPU as they are, and
// this keeps the cost (one blit per such dispatch) to the few kernels that write linear images.
//
// Flow (psm_compute): Begin() before the dispatch's resources are resolved; the texture code Note()s every surface the
// binder marks written while collecting; after the dispatch is encoded, Drain() hands each wanted range to PublishTarget.
// A dispatch with pending ranges is not held behind a render pass (the blit must come after it).
// Pure (no Metal): tests/psm/psm_publish_linear_test.cpp.

#include <cstdint>
#include <cstdlib>

namespace Libs::Graphics::Psm::PublishLinear {

struct Image {
	uint64_t address = 0, size = 0;
	uint32_t tile    = 0; // the surface's tile (swizzle) mode; 0 = linear
	uint32_t samples = 1;
	bool     depth   = false; // a depth or stencil plane
};

[[nodiscard]] constexpr bool Wanted(const Image& i) {
	return i.address != 0 && i.size != 0 && i.tile == 0 && i.samples == 1 && !i.depth;
}

class Collector {
public:
	static constexpr int Max = 16;

	void Begin() {
		m_count      = 0;
		m_collecting = true;
	}
	[[nodiscard]] bool Collecting() const { return m_collecting; }
	[[nodiscard]] int  Pending() const { return m_count; }
	// True when the image was taken (wanted, collecting, new, room left).
	bool Note(const Image& i) {
		if (!m_collecting || !Wanted(i)) {
			return false;
		}
		for (int k = 0; k < m_count; k++) {
			if (m_ranges[k].address == i.address && m_ranges[k].size == i.size) {
				return false;
			}
		}
		if (m_count >= Max) {
			m_dropped++;
			return false;
		}
		m_ranges[m_count++] = {i.address, i.size};
		return true;
	}
	// Ends the collection and calls f(address, size) for each range, in the order noted.
	template <typename F>
	void Drain(F&& f) {
		m_collecting = false;
		const int n  = m_count;
		m_count      = 0;
		for (int k = 0; k < n; k++) {
			f(m_ranges[k].address, m_ranges[k].size);
		}
	}
	// Ends the collection without publishing (a dispatch that returned early).
	void Cancel() {
		m_collecting = false;
		m_count      = 0;
	}
	[[nodiscard]] uint64_t Dropped() const { return m_dropped; }

private:
	struct Range {
		uint64_t address = 0, size = 0;
	};
	Range    m_ranges[Max] {};
	int      m_count      = 0;
	bool     m_collecting = false;
	uint64_t m_dropped    = 0;
};

[[nodiscard]] inline bool ParseOn(const char* value) {
	return value != nullptr && value[0] == '1' && value[1] == 0;
}

} // namespace Libs::Graphics::Psm::PublishLinear

#endif // KYTY_GRAPHICS_PSM_PUBLISH_LINEAR_H_
