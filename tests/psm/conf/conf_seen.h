// The stream of the NPS5_PSM_SEEN cases (psm_seen.h): plants drawn into the depth first, all of them at once, then a wall
// before some of them, then their colours behind an equal test, by two draws that have their instances in another order.
#pragma once
#include "conf/conf_case.h"

#include <unistd.h>

namespace Conf {

struct Plants {
	static constexpr uint32_t Side = 6, Count = 12; // cells of a plant, plants
	Cmd::Target               target;
	uint64_t                  depth, vertices, indices, wide, texture, wall, wall_indices;
	uint64_t                  all, some[2];
	uint32_t                  index_count = Side * Side * 6;
};
// Where the plants stand in picture k.
inline void Place(Plants& p, int k) {
	struct Matrix { // 64 bytes each
		float v[16];
	};
	std::vector<Matrix> m(Plants::Count);
	for (uint32_t i = 0; i < Plants::Count; i++) {
		m[i] = {};
		m[i].v[0] = m[i].v[5] = 0.9f, m[i].v[10] = m[i].v[15] = 1;
		m[i].v[12] = -0.75f + 0.5f * float(i % 4) + 0.03f * float(k), m[i].v[13] = -0.6f + 0.6f * float(i / 4), m[i].v[14] = 0.25f + 0.05f * float((i * 5 + uint32_t(k)) % 12);
	}
	p.all = Upload(m.data(), m.size() * sizeof(Matrix), 256);
	std::vector<Matrix> part[2];
	for (uint32_t i = 0; i < Plants::Count; i++) part[i % 3 == 0 ? 1 : 0].push_back(m[Plants::Count - 1 - i]);
	for (int n = 0; n < 2; n++) p.some[n] = Upload(part[n].data(), part[n].size() * sizeof(Matrix), 256);
}
inline Plants NewPlants() {
	Plants p;
	p.target = NewTarget(128, 96);
	p.depth  = Alloc(128ull * 128 * 4, 65536);
	std::vector<Vertex>   v;
	std::vector<uint16_t> n;
	constexpr uint32_t    S = Plants::Side;
	for (uint32_t y = 0; y <= S; y++) {
		for (uint32_t x = 0; x <= S; x++) {
			const float u = float(x) / S, w = float(y) / S;
			v.push_back({{u - 0.5f, w - 0.5f, 0.1f * std::fabs(u - w), 1}, {u, w, 0, 1}});
		}
	}
	for (uint32_t y = 0; y < S; y++) {
		for (uint32_t x = 0; x < S; x++) {
			const auto a = static_cast<uint16_t>(y * (S + 1) + x), b = static_cast<uint16_t>(a + S + 1);
			for (const int i : {int(a), a + 1, int(b), int(b), a + 1, b + 1}) n.push_back(static_cast<uint16_t>(i));
		}
	}
	p.vertices = Upload(v.data(), v.size() * sizeof(Vertex), 256);
	p.indices  = Upload(n.data(), n.size() * 2, 256);
	p.wall     = Quad(-0.2f, -1, 1, 0.3f, 0.2f);
	const uint16_t six[] = {0, 1, 2, 3, 4, 5};
	p.wall_indices       = Upload(six, sizeof(six), 256);
	std::vector<uint32_t> px(64 * 64);
	for (uint32_t i = 0; i < px.size(); i++) px[i] = 0xff000000u | (i * 2654435u | 0x101010u);
	p.texture = Upload(px.data(), px.size() * 4, 65536);
	std::vector<uint32_t> n32(n.begin(), n.end());
	p.wide = Upload(n32.data(), n32.size() * 4, 256);
	Place(p, 0);
	return p;
}
// One view: the plants of `all` before those of `some` behind an equal test, in the target. wide: with 32-bit indices, which
// are never cut short. x: the view's place. once: the colours at once, and then once more behind an equal test.
// nothing: the depth's pixel program has no outputs. trap: the buffer with the view's place has 64 bytes an instance, too
// (1), and looks like matrices (2).
struct PlantsView {
	const Plants& p;
	bool          wide = false, nothing = false;
	float         x    = 0;
	int           trap = 0;
	[[nodiscard]] std::vector<uint32_t> Place(uint32_t count) const {
		std::vector<float> v(count * 16u, 0.25f);
		for (uint32_t i = 0; trap == 2 && i < count; i++) {
			std::fill_n(&v[i * 16u], 16, 0.0f);
			v[i * 16u + 1u] = float(i), v[i * 16u + 15u] = 1;
		}
		for (uint32_t i = 0; trap == 1 && i < count; i++) v[i * 16u + 1u] = float(i);
		v[0] = x;
		return W(BufferSharp(Upload(v.data(), v.size() * 4, 256), 16, trap != 0 ? count * 4u : 1u, F32x4_FLOAT));
	}
	void          Plant(Cmd& c, uint64_t instances, uint32_t count, bool kills) const {
		c.Cx(Pm4::DB_SHADER_CONTROL, (1u << 4u) | (kills ? 1u << 6u : 0u));
		c.Vs(CONF_VS(vs_plants), Words({W(BufferSharp(p.vertices, 32, 49, F32x4_FLOAT)), W(BufferSharp(instances, 16, count * 4u, F32x4_FLOAT)), Place(count)}));
		const auto tex = Words({W(TextureSharp(p.texture, 64, 64, F8888_UNORM, 0)), W(SamplerSharp(false))});
		if (kills) c.Ps(CONF_PS(ps_tex_kill), tex);
		else c.Ps(CONF_PS(ps_tex), tex);
		c.Instances(count);
		c.DrawIndexed(wide ? p.wide : p.indices, p.index_count, wide ? 1 : 0);
		c.Instances(1);
		c.Cx(Pm4::DB_SHADER_CONTROL, 1u << 4u);
	}
	void Wall(Cmd& c) const {
		c.Vs(CONF_VS(vs_pull), VertexSharp(p.wall, 6));
		c.Ps(CONF_PS(ps_color), W({1, 1, 1, 1}));
		c.DrawIndexed(p.wall_indices, 6, 0);
	}
	void Draw(Cmd& c, const Cmd::Target& target, bool once = false) const {
		c.Cx(Pm4::DB_DEPTH_CONTROL, 0u);
		c.Color(0, target);
		c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
		Fill(c, {{0, 0, 0.5f, 1}});
		if (!once) c.Cx(Pm4::CB_TARGET_MASK, 0u);
		if (!once && nothing) c.Cx(Pm4::SPI_SHADER_COL_FORMAT, 0u);
		c.Depth(p.depth, 128, 96, 7, true, true, 1.0f);
		Fill(c, {{0, 0, 0.5f, 1}}, 1.0f);
		c.Depth(p.depth, 128, 96, 3, true);
		Plant(c, p.all, Plants::Count, true);
		Wall(c);
		c.Cx(Pm4::SPI_SHADER_COL_FORMAT, 0x99999999u);
		(void)CopyOut(c, target); // (a kernel in between, or both were one pass)
		c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
		c.Depth(p.depth, 128, 96, 2, true);
		Plant(c, p.some[0], Plants::Count - Plants::Count / 3, false);
		Plant(c, p.some[1], Plants::Count / 3, false);
	}
};
inline Image DrawPlants(const Plants& p, const char* record, bool wide = false, bool nothing = false, int trap = 0) {
	Cmd c = Begin(p.target);
	PlantsView {p, wide, nothing, 0, trap}.Draw(c, p.target);
	return Render(c, p.target, record);
}
// How many pixels of two pictures are not the same; says where.
inline uint32_t Differ(const Image& a, const Image& b, const char* what, int k) {
	uint32_t n = 0, x = 0, y = 0;
	for (uint32_t i = 0; i < a.w * a.h; i++) {
		if (std::memcmp(&a.px[i * 4u], &b.px[i * 4u], 16) != 0 && n++ == 0) x = i % a.w, y = i / a.w;
	}
	if (n != 0) std::fprintf(stderr, "%s %d: %u pixels differ, (%u,%u) %s and %s\n", what, k, n, x, y, PixelText(a.At(x, y)).c_str(), PixelText(b.At(x, y)).c_str());
	return n;
}
// The colour behind the plants, and what the wall keeps of it.
inline bool IsBare(const Image& img, uint32_t x, uint32_t y) { return NearPixel(img.At(x, y), {{0, 0, 0.5f, 1}}, 0.003f); }
inline uint32_t Bare(const Image& img) {
	uint32_t n = 0;
	for (uint32_t y = 0; y < img.h; y++) {
		for (uint32_t x = 0; x < img.w; x++) n += IsBare(img, x, y) ? 1u : 0u;
	}
	return n;
}

} // namespace Conf
