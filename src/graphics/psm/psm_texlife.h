// psm: when texture objects die (NPS5_PSM_TEXLIFE=1, a diagnosis word, default off). The ring and its question are pure:
// tests/psm/psm_texlife_test.cpp.
//
// A texture or a view that a shader reads through its resource id (argument buffers, the bindless arrays) must be
// alive and resident when the GPU runs the read: a freed or never-resident one is a GPU address fault on Apple GPUs
// (kIOGPUCommandBufferCallbackErrorPageFault; buffers read through a raw address are not: wolvperf13 probes). The
// command buffer keeps what was bound to an encoder, not what an id in a buffer names. With the word on, every texture
// and view psm makes leaves a record when its object is destroyed; at a command buffer error the ones destroyed while
// the faulting tick was recorded or in flight are listed (the suspects).
//
// NPS5_PSM_TEX_IMMORTAL (bits: 1 views, 2 textures; default 0): such objects are never destroyed (leaked): if the fault
// is gone with it, a destroyed object was read; if it stays, none was.
#ifndef KYTY_GRAPHICS_PSM_PSM_TEXLIFE_H_
#define KYTY_GRAPHICS_PSM_PSM_TEXLIFE_H_

#include <array>
#include <cstdint>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Libs::Graphics::Psm::TexLife {

struct Gone {
	uint64_t resource_id = 0;
	uint64_t made        = 0; // the tick recorded when it was made
	uint64_t open        = 0; // the tick recorded when it was destroyed
	uint64_t done        = 0; // the newest completed tick then
	uint32_t width = 0, height = 0, format = 0;
	bool     view = false;
	char     label[24] {};
};

// A committed tick was not complete when the object went.
[[nodiscard]] constexpr bool InFlight(const Gone& g) noexcept {
	return g.open > g.done + 1u;
}
// Could the faulting tick have named it, and was that tick not complete when it went?
[[nodiscard]] constexpr bool Suspect(const Gone& g, uint64_t fault_tick) noexcept {
	return g.made <= fault_tick && g.done < fault_tick;
}

class Ring {
public:
	static constexpr size_t Size = 4096;
	void Push(const Gone& g) noexcept {
		m_ring[m_count % Size] = g;
		m_count++;
		m_in_flight += InFlight(g) ? 1u : 0u;
	}
	[[nodiscard]] uint64_t Count() const noexcept { return m_count; }
	[[nodiscard]] uint64_t InFlightCount() const noexcept { return m_in_flight; }
	// Newest first, at most `limit`.
	[[nodiscard]] std::vector<Gone> Suspects(uint64_t fault_tick, size_t limit) const {
		std::vector<Gone> out;
		const size_t      held = m_count < Size ? static_cast<size_t>(m_count) : Size;
		for (size_t i = 0; i < held && out.size() < limit; i++) {
			const auto& g = m_ring[(m_count - 1u - i) % Size];
			if (Suspect(g, fault_tick)) {
				out.push_back(g);
			}
		}
		return out;
	}

private:
	std::array<Gone, Size> m_ring {};
	uint64_t               m_count = 0, m_in_flight = 0;
};

[[nodiscard]] constexpr bool ImmortalViews(int64_t word) noexcept { return (word & 1) != 0; }
[[nodiscard]] constexpr bool ImmortalTextures(int64_t word) noexcept { return (word & 2) != 0; }

#ifdef __OBJC__
// After a texture or view was made (any thread). Off: nothing.
void Track(id<MTLTexture> texture, bool view);
// ReportCommandBufferError: the suspects of the faulting tick. Off: nothing.
void DumpAtError(uint64_t fault_tick);
#endif

} // namespace Libs::Graphics::Psm::TexLife

#endif // KYTY_GRAPHICS_PSM_PSM_TEXLIFE_H_
