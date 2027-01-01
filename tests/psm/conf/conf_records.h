// Indirect draws whose records a kernel writes (conf_meshsafe_test.mm, conf_meshwatch_test.mm).
#pragma once
#include "conf/conf_case.h"

#include <algorithm>
#include <chrono>
#include <vector>

namespace Conf {

using Counts = std::vector<uint32_t>; // a record

constexpr uint32_t Wide = 16, High = 16;
constexpr V4f      Green = {{0, 1, 0, 1}}, Black = {{0, 0, 0, 1}};
constexpr uint32_t Huge = (1u << 24u) + 3u, NotANumber = 0x7fc00000u, One = 0x3f800000u, All = 0xffffffffu;

inline double Ms() {
	return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// A frame of the game's ends.
inline bool Flip() {
	static int         handle = 0;
	static Cmd::Target buffer;
	if (handle == 0) {
		buffer.w = 320, buffer.h = 180, buffer.type = 6, buffer.format = 130;
		buffer.address           = Alloc(1024 * 1024, 65536);
		const uint64_t attribute = Alloc(128, 16), list = Alloc(64, 16);
		*HostAs<uint64_t>(list)  = buffer.address;
		CpuWrote(list, 64);
		using Open      = int (*)(int, int, int, const void*);
		using SetAttr   = void (*)(uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint64_t, uint32_t, uint64_t);
		using Register  = int (*)(int, int, int, uint64_t, int, uint64_t, int, uint64_t);
		const auto open = reinterpret_cast<Open>(Entry("VideoOutOpen"));
		const auto attr = reinterpret_cast<SetAttr>(Entry("VideoOutSetBufferAttribute2"));
		const auto reg  = reinterpret_cast<Register>(Entry("VideoOutRegisterBuffers2"));
		if (open == nullptr || attr == nullptr || reg == nullptr) return false;
		handle = open(255, 0, 0, nullptr);
		if (handle <= 0) return false;
		attr(attribute, 0x8000000022000000ull, 0, buffer.w, buffer.h, 0, 0, 0);
		if (reg(handle, 0, 0, list, 1, attribute, 0, 0) != 0) return false;
	}
	static uint32_t k = 0;
	Cmd             c = Begin(buffer);
	Fill(c, {{0, 0, 1, 1}});
	c.Barrier();
	c.w.insert(c.w.end(), {0xc004105cu, static_cast<uint32_t>(handle), 0u, 1u, k++, 0u});
	return SubmitAndWait(c.w);
}

// Records that a kernel of the game writes, at one place, frame after frame.
struct Records {
	uint32_t stride = 0, count = 0;
	bool     indexed = false;
	uint64_t at = 0;
	std::vector<uint32_t> which; // those that are drawn; none: all
	uint32_t elements = 6;       // of the index buffer, at most 24
	Records(uint32_t stride_, uint32_t count_, bool indexed_, uint64_t at_ = 0)
	    : stride(stride_), count(count_), indexed(indexed_), at(at_ != 0 ? at_ : Alloc(stride_ * count_, 256)) {}

	void ByKernel(Cmd& c, const std::vector<Counts>& records) const {
		std::vector<uint32_t> words(count * stride / 4u, All);
		for (size_t k = 0; k < records.size(); k++) std::copy(records[k].begin(), records[k].end(), words.begin() + static_cast<long>(k * stride / 4u));
		const auto n = static_cast<uint32_t>(words.size());
		c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(Upload(words.data(), n * 4u), 4, n, F32_UINT)), W(BufferSharp(at, 4, n, F32_UINT)), {0u}}), 64, 1, 1, 1);
		c.Dispatch((n + 63u) / 64u, 1, 1);
		c.Barrier();
	}
	// Column k of the target is made green by the draw of record k (of which[k]).
	void Draw(Cmd& c) const {
		static const uint16_t idx[] = {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2};
		static const uint64_t list  = Upload(idx, sizeof idx);
		const auto columns = which.empty() ? count : static_cast<uint32_t>(which.size());
		for (uint32_t k = 0; k < columns; k++) {
			c.Scissor(k * Wide, 0, Wide, High);
			c.Vs(CONF_VS(vs_full), W({0.0f}));
			c.Ps(CONF_PS(ps_color), W({0, 1, 0, 1}));
			if (indexed) c.IndexBase(list, elements, 0);
			c.DrawIndirect(at, indexed, -1, -1, (which.empty() ? k : which[k]) * stride);
		}
		c.Scissor(0, 0, columns * Wide, High);
	}
};

// The columns that are green: bit k.
inline uint32_t Columns(const Image& img, uint32_t count) {
	uint32_t out = 0;
	for (uint32_t k = 0; k < count; k++) {
		const auto p = img.At(k * Wide + Wide / 2, High / 2);
		out |= NearPixel(p, Green, 0.01f) ? 1u << k : 0u;
		if (!NearPixel(p, Green, 0.01f) && !NearPixel(p, Black, 0.01f)) out |= 1u << 31u;
	}
	return out;
}

// One frame of these records: the columns that are green. slow: more than two seconds.
inline uint32_t Frame(const Records& r, const std::vector<Counts>& records, bool& slow, const char* name = nullptr) {
	static const auto t = NewTarget(16 * Wide, High);
	const auto        start = Ms();
	Cmd               c = Begin(t);
	Fill(c, Black);
	r.ByKernel(c, records);
	r.Draw(c);
	const auto img = Render(c, t, name);
	slow |= Ms() - start > 2000;
	return Columns(img, r.count);
}

} // namespace Conf
