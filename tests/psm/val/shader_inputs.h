// shader_inputs.h: made-up (seeded) or captured inputs for one shader, independent of the graphics API.
#pragma once

#include "shader_iface.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <utility>

namespace val {

struct Rng {
	uint64_t s;
	explicit Rng(uint64_t seed): s(seed * 0x9e3779b97f4a7c15ull + 0x1234567ull) {}
	uint64_t Next() {
		uint64_t z = (s += 0x9e3779b97f4a7c15ull);
		z          = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ull;
		z          = (z ^ (z >> 27u)) * 0x94d049bb133111ebull;
		return z ^ (z >> 31u);
	}
	uint32_t Below(uint32_t n) { return n == 0 ? 0u : uint32_t(Next() % n); }
	float    Unit() { return float(Next() >> 40u) / float(1u << 24u); }
	bool     Chance(float p) { return Unit() < p; }
};

// The values of a case.
//  unit    floats [0, 1), integers 0..3                       (plain, well-behaved)
//  signed  floats [-2, 2] with exact 0 / 1 / -1 / 0.5
//  hdr     floats 1e-4 .. 1e6 (either sign), textures up to 1000
//  ints    every dword a small integer
//  edge    a quarter of everything special: NaN, infinities, signed zeros, denormals, huge, all ones
//  oob     signed values, buffers far smaller than what the shader reads (0, 4, 16 .. 256 bytes)
//  screen  floats [0, 1); integers small (tile indices) or like a screen size (compute passes that
//          switch every lane off outside their screen)
enum class Profile { Unit, Signed, Hdr, Ints, Edge, Oob, Screen };
constexpr int ProfileCount = 7;

inline const char* ProfileName(Profile p) {
	static const char* const names[ProfileCount] = {"unit", "signed", "hdr", "ints", "edge", "oob", "screen"};
	return names[int(p)];
}

inline uint32_t Bits(float f) { return std::bit_cast<uint32_t>(f); }

inline float FloatOf(Rng& r, Profile p) {
	switch (p) {
		case Profile::Screen:
		case Profile::Unit: return r.Unit();
		case Profile::Hdr: return std::pow(10.0f, r.Unit() * 10.0f - 4.0f) * (r.Chance(0.2f) ? -1.0f : 1.0f);
		case Profile::Ints: return float(r.Below(8));
		case Profile::Edge:
			if (r.Chance(0.25f)) {
				static const uint32_t special[] = {0x7fc00000u, 0xffc00001u, 0x7f800000u, 0xff800000u, 0u,
				                                   0x80000000u, 1u,          0x807fffffu, 0x7f7fffffu, 0xff7fffffu,
				                                   0x00800000u, 0x33800000u, 0x477fe000u, 0x477ff000u, 0x47800000u, 0x38800000u};
				return std::bit_cast<float>(special[r.Below(16)]);
			}
			[[fallthrough]];
		default: {
			const float u = r.Unit();
			if (u < 0.04f) return 0.0f;
			if (u < 0.08f) return 1.0f;
			if (u < 0.10f) return -1.0f;
			if (u < 0.12f) return 0.5f;
			return r.Unit() * 4.0f - 2.0f;
		}
	}
}

inline uint32_t IntOf(Rng& r, Profile p) {
	if (p == Profile::Edge && r.Chance(0.25f)) {
		static const uint32_t special[] = {0xffffffffu, 0x7fffffffu, 0x80000000u, 0x10000u, 0xffffu, 0x100u, 31u, 32u};
		return special[r.Below(8)];
	}
	if (p == Profile::Screen && r.Chance(0.5f)) {
		static const uint32_t sizes[] = {32, 64, 256, 1024, 1920, 2160, 3840};
		return sizes[r.Below(7)];
	}
	return r.Below(p == Profile::Ints ? 8 : 4);
}

inline uint32_t Dword(Rng& r, Profile p, Use use) {
	switch (use) {
		case Use::Float: return Bits(FloatOf(r, p));
		case Use::Int: return IntOf(r, p);
		case Use::PtrLo: return uint32_t(r.Next()) & 0xffffff00u;
		case Use::PtrHi: return r.Below(200);
		case Use::Zero: return p == Profile::Edge && r.Chance(0.1f) ? uint32_t(r.Next()) : 0u;
		default: break;
	}
	if (p == Profile::Ints) return IntOf(r, p);
	return r.Chance(0.7f) ? Bits(FloatOf(r, p)) : IntOf(r, p);
}

struct BufIn {
	std::vector<uint32_t> data;      // the whole allocation (poison past `range`)
	uint32_t              range = 0; // bytes the descriptor says
	bool                  big = false; // the BDA page table: not here
};

struct TexIn {
	uint32_t dim = 1;
	bool     arrayed = false, depth = false, storage = false;
	uint32_t w = 32, h = 32, d = 1, layers = 1, mips = 1, texel = 8; // texel bytes
	std::vector<std::vector<uint8_t>> levels;
};

struct SampIn {
	bool     linear = true, mip_linear = true, compare = false;
	uint32_t address = 0; // 0 repeat, 1 mirror, 2 clamp to edge
};

using Slot = std::pair<uint32_t, uint32_t>; // binding, element

struct Inputs {
	std::map<Slot, BufIn>  buffers;
	std::map<Slot, TexIn>  textures;
	std::map<Slot, SampIn> samplers;
	uint32_t               push[32] {};
	std::vector<float>     vertices; // pixel: 6 x (position, 12 x vec4); vertex shaders: attributes
	std::vector<uint32_t>  bda_page; // 64 KiB
};

constexpr uint32_t VaryingCount  = 16; // pass.vert
constexpr uint32_t VertexCount   = 48; // vertex shaders
constexpr uint32_t AttributeSlots = 16;
constexpr uint32_t BufferBytes   = 16384;

inline uint16_t Half(float f) { // nearest even
	const uint32_t b = Bits(f), sign = b >> 16u & 0x8000u, a = b & 0x7fffffffu;
	if (a > 0x7f800000u) return uint16_t(sign | 0x7e00u);
	if (a >= 0x477ff000u) return uint16_t(sign | 0x7c00u);
	if (a < 0x33000001u) return uint16_t(sign);
	const float    m = std::bit_cast<float>(a);
	if (a < 0x38800000u) return uint16_t(sign | uint32_t(std::nearbyint(m * 16777216.0f)));
	const uint32_t r = a - 0x38000000u + 0xfffu + (a >> 13u & 1u);
	return uint16_t(sign | (r >> 13u));
}

inline float FromHalf(uint32_t h) {
	const uint32_t s = (h & 0x8000u) << 16u, e = h >> 10u & 31u, m = h & 0x3ffu;
	if (e == 0) return std::bit_cast<float>(s | Bits(float(m) / 16777216.0f));
	if (e == 31) return std::bit_cast<float>(s | 0x7f800000u | m << 13u);
	return std::bit_cast<float>(s | (e + 112u) << 23u | m << 13u);
}

inline Inputs MakeInputs(const Iface& f, Profile p, uint64_t seed) {
	Inputs in;
	Rng    r(seed * 131 + uint64_t(p) * 7 + 1);
	const Profile tex = p == Profile::Ints ? Profile::Unit : p;
	for (const auto& b: f.bindings) {
		for (uint32_t e = 0; e < std::max(b.count, 1u); e++) {
			const Slot slot {b.binding, e};
			if (b.res == Res::Ssbo) {
				BufIn x;
				if (b.Kind() == 51) {
					x.big = true;
					in.buffers[slot] = x;
					continue;
				}
				uint32_t bytes = BufferBytes;
				if (b.Kind() == 52) bytes = 8u << 20u;
				if (b.Kind() == 50) bytes = 65536;
				x.data.assign(bytes / 4, 0u);
				x.range = bytes;
				const bool zero = b.Kind() == 52 || b.Kind() == 55;
				if (!zero) {
					const auto use = f.uses.find(UseKey(b.binding, e));
					for (uint32_t d = 0; d < x.data.size(); d++) {
						Use u = Use::Unknown;
						if (use != f.uses.end()) {
							if (const auto k = use->second.find(d); k != use->second.end()) u = k->second;
						}
						x.data[d] = Dword(r, p, u);
					}
				}
				if (p == Profile::Oob && (b.Kind() == 0 || b.Kind() == 57)) {
					static const uint32_t sizes[] = {0, 4, 12, 16, 48, 64, 112, 252, 256, 1020};
					x.range = sizes[r.Below(10)];
					for (uint32_t d = x.range / 4; d < x.data.size(); d++) x.data[d] = Bits(7.7e7f); // neighbours
				}
				in.buffers[slot] = std::move(x);
			} else if (b.res == Res::Sampler) {
				SampIn s;
				const uint32_t k = r.Below(4);
				s.compare    = f.depth_samplers.contains(e);
				s.linear     = k != 0;
				s.mip_linear = k != 1;
				s.address    = s.compare ? 2u : r.Below(3);
				in.samplers[slot] = s;
			} else {
				TexIn t;
				t.dim     = b.dim;
				t.arrayed = b.arrayed;
				t.depth   = b.depth;
				t.storage = b.res == Res::Storage;
				if (b.dim == 2) t.w = t.h = t.d = 16;
				if (b.arrayed) t.layers = 6;
				t.mips  = t.storage ? 1u : (b.dim == 2 ? 5u : 6u);
				t.texel = t.storage ? 16u : (t.depth ? 4u : 8u);
				for (uint32_t m = 0; m < t.mips; m++) {
					const uint32_t w = std::max(t.w >> m, 1u), h = std::max(t.h >> m, 1u), d = std::max(t.d >> m, 1u);
					const size_t   texels = size_t(w) * h * d * t.layers;
					std::vector<uint8_t> bytes(texels * t.texel);
					for (size_t i = 0; i < texels; i++) {
						if (t.storage) {
							const float v[4] = {0.125f, 0.25f, 0.5f, 1.0f};
							std::memcpy(&bytes[i * 16], v, 16);
						} else if (t.depth) {
							const float v = r.Unit();
							std::memcpy(&bytes[i * 4], &v, 4);
						} else {
							for (uint32_t c = 0; c < 4; c++) {
								float v = tex == Profile::Hdr ? std::pow(10.0f, r.Unit() * 5.0f - 2.0f) : FloatOf(r, tex);
								if (tex == Profile::Signed || tex == Profile::Oob) v = std::clamp(v, -1.0f, 1.0f);
								const uint16_t half = Half(v);
								std::memcpy(&bytes[i * 8 + c * 2], &half, 2);
							}
						}
					}
					t.levels.push_back(std::move(bytes));
				}
				in.textures[slot] = std::move(t);
			}
		}
	}
	const auto use = f.uses.find(UseKey(PushKey, 0));
	for (uint32_t d = 0; d < 32; d++) {
		Use u = Use::Unknown;
		if (use != f.uses.end()) {
			if (const auto k = use->second.find(d); k != use->second.end()) u = k->second;
		}
		in.push[d] = Dword(r, p, u);
	}
	in.bda_page.resize(16384);
	for (auto& d: in.bda_page) d = Dword(r, p, Use::Unknown);
	if (f.model == 4) {
		// Two triangles over the whole target; every vertex with its own attributes.
		static const float xy[6][2] = {{-1, -1}, {1, -1}, {-1, 1}, {-1, 1}, {1, -1}, {1, 1}};
		std::vector<std::vector<float>> corner(4, std::vector<float>(VaryingCount * 4));
		for (auto& c: corner) for (auto& v: c) v = FloatOf(r, p);
		static const uint32_t ci[6] = {0, 1, 2, 2, 1, 3};
		for (uint32_t v = 0; v < 6; v++) {
			const float pos[4] = {xy[v][0], xy[v][1], 0.25f + 0.1f * float(ci[v]), 1.0f};
			in.vertices.insert(in.vertices.end(), pos, pos + 4);
			in.vertices.insert(in.vertices.end(), corner[ci[v]].begin(), corner[ci[v]].end());
		}
	} else if (f.model == 0) {
		in.vertices.resize(VertexCount * AttributeSlots * 4);
		for (uint32_t v = 0; v < VertexCount; v++) {
			for (const auto& a: f.inputs) {
				if (a.location >= AttributeSlots) continue;
				for (uint32_t c = 0; c < 4; c++) {
					const uint32_t bits = a.component == 0 ? Bits(FloatOf(r, p)) : IntOf(r, p);
					in.vertices[(v * AttributeSlots + a.location) * 4 + c] = std::bit_cast<float>(bits);
				}
			}
		}
	}
	return in;
}

// Captured inputs (work/psmetal/shaderval_real.py's .inp file) over made-up ones. False: not such a file.
inline bool OverlayCaptured(const std::vector<uint32_t>& w, Inputs& in) {
	if (w.empty() || w[0] != 0x49565350u) return false;
	for (size_t i = 1; i < w.size() && w[i] != 0;) {
		const size_t left = w.size() - i;
		if (w[i] == 1) {
			if (left < 5 || left - 5 < w[i + 4]) return false;
			const auto b = in.buffers.find({w[i + 1], w[i + 2]});
			const auto n = w[i + 4];
			if (b != in.buffers.end() && !b->second.big) {
				b->second.data.assign(w.begin() + long(i) + 5, w.begin() + long(i) + 5 + n);
				b->second.range = std::min(w[i + 3], n * 4) & ~3u;
			}
			i += 5 + n;
		} else if (w[i] == 2) {
			if (left < 33) return false;
			std::copy_n(w.begin() + long(i) + 1, 32, in.push);
			i += 33;
		} else if (w[i] == 3) {
			if (left < 5) return false;
			const size_t n = size_t(w[i + 3]) * w[i + 4] * 2;
			if (left - 5 < n) return false;
			const auto t = in.textures.find({w[i + 1], w[i + 2]});
			if (t != in.textures.end() && t->second.dim == 1 && !t->second.arrayed && !t->second.depth && !t->second.storage && n != 0) {
				t->second.w = w[i + 3], t->second.h = w[i + 4], t->second.mips = 1;
				std::vector<uint8_t> bytes(n * 4);
				std::memcpy(bytes.data(), &w[i + 5], bytes.size());
				t->second.levels = {std::move(bytes)};
			}
			i += 5 + n;
		} else if (w[i] == 4) { // a vertex attribute: location, vertices, 4 words each (repeated to fill)
			if (left < 3 || w[i + 2] == 0 || left - 3 < size_t(w[i + 2]) * 4) return false;
			const uint32_t location = w[i + 1], n = w[i + 2];
			for (uint32_t v = 0; location < AttributeSlots && v < VertexCount && in.vertices.size() == VertexCount * AttributeSlots * 4; v++) {
				std::memcpy(&in.vertices[(v * AttributeSlots + location) * 4], &w[i + 3 + (v % n) * 4], 16);
			}
			i += 3 + n * 4;
		} else {
			return false;
		}
	}
	return true;
}

// ---- comparison -------------------------------------------------------------------------------

struct Cmp {
	uint64_t words = 0, same = 0, nan_both = 0, half1 = 0, near = 0, diff = 0, nan_one = 0, inf_one = 0;
	uint32_t max_half_ulp = 0;
	uint64_t live = 0;    // distinct reference values
	std::string where;    // first difference
	uint32_t r = 0, p = 0;
	std::map<uint32_t, int> seen;
	void Note(const std::string& at, uint32_t rb, uint32_t pb) {
		if (diff == 0) where = at, r = rb, p = pb;
		diff++;
	}
};

inline int32_t HalfOrder(uint16_t h) { return (h & 0x8000u) != 0 ? -int32_t(h & 0x7fffu) : int32_t(h & 0x7fffu); }

// A float written to a render target, a storage image or a position.
inline void CompareFloat(Cmp& c, uint32_t rb, uint32_t pb, const char* name, uint32_t index) {
	c.words++;
	if (c.seen.size() < 64) c.seen[rb]++;
	if (rb == pb) {
		c.same++;
		return;
	}
	const float r = std::bit_cast<float>(rb), p = std::bit_cast<float>(pb);
	const bool  rn = std::isnan(r), pn = std::isnan(p);
	if (rn && pn) {
		c.nan_both++;
		return;
	}
	const auto at = [&] { return std::string(name) + "[" + std::to_string(index) + "]"; };
	if (rn != pn) {
		c.nan_one++;
		c.Note(at(), rb, pb);
		return;
	}
	if (std::isinf(r) != std::isinf(p)) {
		c.inf_one++;
		c.Note(at(), rb, pb);
		return;
	}
	if (r == p) { // signed zeros
		c.near++;
		return;
	}
	const auto ulps = uint32_t(std::abs(HalfOrder(Half(r)) - HalfOrder(Half(p))));
	if (ulps <= 1) {
		c.half1++;
		return;
	}
	const float big = std::max(std::fabs(r), std::fabs(p)), delta = std::fabs(r - p);
	if (delta <= 4e-3f * big || delta <= 1e-4f) {
		c.near++;
		c.max_half_ulp = std::max(c.max_half_ulp, ulps);
		return;
	}
	c.max_half_ulp = std::max(c.max_half_ulp, ulps);
	c.Note(at(), rb, pb);
}

// A dword of a buffer: float, two halves, four bytes or an integer.
inline void CompareWord(Cmp& c, uint32_t rb, uint32_t pb, const char* name, uint32_t index) {
	if (rb == pb) {
		c.words++, c.same++;
		if (c.seen.size() < 64) c.seen[rb]++;
		return;
	}
	const float r = std::bit_cast<float>(rb), p = std::bit_cast<float>(pb);
	if ((std::isnan(r) && std::isnan(p)) || (rb >> 23u & 255u) > 40u) {
		Cmp one;
		CompareFloat(one, rb, pb, name, index);
		if (one.diff == 0) {
			c.words++, c.nan_both += one.nan_both, c.near += one.near, c.half1 += one.half1;
			return;
		}
	}
	if (const uint32_t e = rb >> 23u & 255u; e >= 1 && e <= 40u && (rb >> 31u) == (pb >> 31u) && std::fabs(r - p) <= 1e-4f * std::fabs(r)) {
		c.words++, c.near++; // a float below 1e-26 (or an integer of eight digits off by a rounding)
		return;
	}
	const auto h = [](uint32_t a, uint32_t b) { return std::abs(HalfOrder(uint16_t(a)) - HalfOrder(uint16_t(b))); };
	c.words++;
	if (h(rb & 0xffffu, pb & 0xffffu) <= 4 && h(rb >> 16u, pb >> 16u) <= 4) {
		c.near++;
		return;
	}
	bool bytes = true;
	for (uint32_t k = 0; k < 32; k += 8) bytes &= std::abs(int(rb >> k & 255u) - int(pb >> k & 255u)) <= 1;
	if (bytes) {
		c.near++;
		return;
	}
	c.Note(std::string(name) + "[" + std::to_string(index) + "]", rb, pb);
}

inline const char* Verdict(const Cmp& c) {
	if (c.words == 0) return "NOOUT";
	if (c.diff == 0) return c.near == 0 && c.half1 == 0 ? "IDENTICAL" : "NEAR";
	return double(c.diff) < 0.005 * double(c.words) ? "FEW" : "DIFFERENT";
}

} // namespace val
