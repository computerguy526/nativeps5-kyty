// psm-src: tests/psm/conf/conf_host.mm
// Streams for the draw stage (NPS5_PSM_THREADS=1, psm_stage.h): run the suite with it 0 and 1 and compare the result files
// (PSM_CONF_OUT) byte by byte; each case also prints a hash of its pictures.
//   threads_many_draws     frames of PSM_CONF_DRAWS (5000) small draws, timed ("BENCH" lines; PSM_CONF_FRAMES, default 12)
//   threads_storing_draws  the same, and every sixth writes memory from its vertex shader, every third has a vertex table
//   threads_random_streams random draws, waits, labels, CPU and GPU writes into what draws read, targets that become others,
//                          memory that is mapped and unmapped
#include "conf/conf_case.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <string>
#include <vector>
using namespace Conf;

namespace {

uint32_t EnvCount(const char* name, uint32_t fallback) {
	const char* value = std::getenv(name);
	return value != nullptr && *value != 0 ? static_cast<uint32_t>(std::atoi(value)) : fallback;
}
double NowMs() {
	return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
uint64_t Hash(const Image& img, uint64_t h = 0xcbf29ce484222325ull) {
	for (const float f : img.px) h = (h ^ std::bit_cast<uint32_t>(f)) * 0x100000001b3ull;
	return h;
}

struct Rng {
	uint32_t s;
	uint32_t operator()() {
		s ^= s << 13u;
		s ^= s >> 17u;
		s ^= s << 5u;
		return s;
	}
	uint32_t operator()(uint32_t n) { return (*this)() % n; }
	float    unit() { return static_cast<float>((*this)(256)) / 255.0f; }
};

using Six = std::array<Vertex, 6>;
Six QuadVertices(float x0, float y0, float x1, float y1) {
	const Vertex a {{x0, y1, 0, 1}, {0, 0, 0, 1}}, b {{x1, y1, 0, 1}, {1, 0, 0, 1}}, d {{x0, y0, 0, 1}, {0, 1, 0, 1}},
	    e {{x1, y0, 0, 1}, {1, 1, 0, 1}};
	return {a, b, d, d, b, e};
}
std::vector<uint32_t> TexSharps(const Cmd::Target& t) {
	return Words({W(TextureSharp(t.address, t.w, t.h, t.format, t.tile)), W(SamplerSharp(false))});
}
std::vector<uint32_t> Pointer(uint64_t a) { return {static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32u)}; }

// `stores`, as a game's: the vertex shader of every sixth writes memory, which nobody reads, and every third has a table
// of vertex buffers in memory; every twentieth is behind a wait packet whose word is there. (Not a label's: the GPU has so
// little to do here that each label would end a command buffer.)
void ManyDraws(bool stores) {
	const std::string  name = stores ? "threads_storing_draws" : "threads_many_draws";
	constexpr uint32_t W_ = 320, H_ = 160;
	const uint32_t     draws = EnvCount("PSM_CONF_DRAWS", 5000), frames = EnvCount("PSM_CONF_FRAMES", 12);
	const Cmd::Target  out[2] = {NewTarget(W_, H_), NewTarget(W_, H_, Rgba16F)};
	const Cmd::Target  src[3] = {NewTarget(64, 64), NewTarget(64, 64, Rgba16F), NewTarget(64, 64)};
	{
		Cmd c;
		for (uint32_t i = 0; i < 3; i++) {
			Cmd b = Begin(src[i]);
			Fill(b, {{0.25f * static_cast<float>(i + 1), 0.5f, 0.125f, 0.5f}});
			b.Barrier();
			c.w.insert(c.w.end(), b.w.begin(), b.w.end());
		}
		PSM_CHECK(SubmitAndWait(c.w));
	}
	// Ten tables of three textures and two samplers.
	std::vector<uint64_t> tables;
	for (uint32_t i = 0; i < 10; i++) {
		const auto& a = src[i % 3];
		const auto& b = src[(i + 1) % 3];
		const auto& d = src[(i + 2) % 3];
		const auto  words = Words({W(TextureSharp(a.address, 64, 64, a.format, a.tile)), W(TextureSharp(b.address, 64, 64, b.format, b.tile)),
		                           W(TextureSharp(d.address, 64, 64, d.format, d.tile)), W(SamplerSharp(false)), W(SamplerSharp(true))});
		tables.push_back(Upload(words.data(), words.size() * 4, 256));
	}
	// Each draw has vertices of its own: a tile of 16 x 16 pixels somewhere.
	std::vector<Six> quads(draws);
	for (uint32_t i = 0; i < draws; i++) {
		const float x = -1.0f + 0.1f * static_cast<float>(i % 20), y = -1.0f + 0.2f * static_cast<float>((i / 20) % 10);
		quads[i] = QuadVertices(x, y, x + 0.1f, y + 0.2f);
	}
	const uint64_t vertices = Upload(quads.data(), quads.size() * sizeof(Six), 256);
	const uint64_t stored = Alloc(8 * 256, 256), word = Alloc(8, 256);
	// The tables: 64 tiles of two vertex attributes each.
	std::vector<uint64_t> vertex_tables;
	for (uint32_t i = 0; i < 64 && stores; i++) {
		const float         x = -1.0f + 0.1f * static_cast<float>(i % 20), y = -1.0f + 0.2f * static_cast<float>(i % 10);
		std::vector<Vertex> v;
		for (const auto& [a, b] : {std::pair<float, float> {0, 0}, {1, 0}, {0, 1}, {0, 1}, {1, 0}, {1, 1}}) v.push_back({{x + 0.1f * a, y + 0.2f * b, 0, 1}, {a, b, 0.5f, 1}});
		const uint64_t at    = Upload(v.data(), v.size() * sizeof(Vertex));
		const auto     words = Words({W(BufferSharp(at, 32, 6, F32x4_FLOAT)), W(BufferSharp(at + 16, 32, 6, F32x4_FLOAT))});
		vertex_tables.push_back(Upload(words.data(), words.size() * 4, 256));
	}
	const uint32_t attribs[] = {0u | (311u << 5u), 1u | (311u << 5u)};
	const uint64_t semantics = Upload(attribs, sizeof attribs);
	const uint64_t vs_tables = VertexTableShader(Sh::vs_table, std::size(Sh::vs_table), 0, 2, {0, 12});
	Cmd            c;
	const uint32_t in_pass = std::max(draws / 20u, 1u);
	for (uint32_t i = 0; i < draws; i++) {
		if (i % in_pass == 0) {
			c.Barrier();
			c.DrawDefaults();
			c.Color(0, out[(i / in_pass) % 2]);
			c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
			c.Viewport(W_, H_);
		}
		if (stores && i % 20 == 19) {
			c.w.insert(c.w.end(), {0xc0053c00u, 0x13u, static_cast<uint32_t>(word), static_cast<uint32_t>(word >> 32u), 0u, 0xffffffffu, 10u});
		}
		if (stores && i % 6 == 0) {
			c.Vs(CONF_VS(vs_counted), W(BufferSharp(stored + (i / 6 % 8) * 256, 4, 1, F32_UINT)));
			c.Scissor(i % 64, i % 32, 8, 8);
			c.Ps(CONF_PS(ps_color), W({0, 0.5f, 1, 1}));
			c.DrawAuto(3);
			c.Scissor(0, 0, W_, H_);
			continue;
		}
		if (stores && i % 3 == 1) {
			c.Vs(vs_tables, Words({Pointer(vertex_tables[i % vertex_tables.size()]), Pointer(semantics)}));
			c.Ps(CONF_PS(ps_attr), {0u});
			c.DrawAuto(6);
			continue;
		}
		c.Vs(CONF_VS(vs_pull), VertexSharp(vertices + uint64_t {i} * sizeof(Six), 6));
		switch (i % 3) {
			case 0: {
				const float f = static_cast<float>(i % 64) / 63.0f;
				c.Ps(CONF_PS(ps_color), W({f, 1 - f, 0.5f, 1}));
				break;
			}
			case 1: c.Ps(CONF_PS(ps_tex), TexSharps(src[i % 2])); break;
			default: c.Ps(CONF_PS(ps_composite), Pointer(tables[i % tables.size()])); break;
		}
		c.DrawAuto(6);
	}
	const auto waits = reinterpret_cast<uint64_t (*)()>(Symbol("_ZN4Libs8Graphics3Psm17CountPrepareWaitsEv"));
	const auto waited = waits != nullptr ? waits() : 0;
	// psm.h Counters: command buffers, waits for the GPU, render passes.
	const auto counters = reinterpret_cast<const std::atomic<uint64_t>* (*)()>(Symbol("_ZN4Libs8Graphics3Psm11GetCountersEv"));
	uint64_t   was[3] {};
	for (int i = 0; i < 3 && counters != nullptr; i++) was[i] = counters()[i];
	std::vector<double> ms;
	for (uint32_t f = 0; f < frames; f++) {
		const double begin = NowMs();
		PSM_CHECK(SubmitAndWait(c.w, 20000));
		ms.push_back(NowMs() - begin);
	}
	const double first = ms[0];
	if (ms.size() > 2) ms.erase(ms.begin(), ms.begin() + 2);
	std::sort(ms.begin(), ms.end());
	std::fprintf(stderr, "BENCH %s threads=%s draws %u: first %.2f ms, then min %.2f median %.2f max %.2f ms a frame (%.2f us a draw), %.1f waits for the third\n",
	             name.c_str(), std::getenv("NPS5_PSM_THREADS") != nullptr ? std::getenv("NPS5_PSM_THREADS") : "0", draws, first, ms.front(),
	             ms[ms.size() / 2], ms.back(), ms[ms.size() / 2] * 1000.0 / draws, waits != nullptr ? static_cast<double>(waits() - waited) / frames : 0.0);
	if (counters != nullptr) {
		std::fprintf(stderr, "BENCH %s a frame: %.1f command buffers, %.1f waits for the GPU, %.1f passes\n", name.c_str(), static_cast<double>(counters()[0] - was[0]) / frames,
		             static_cast<double>(counters()[1] - was[1]) / frames, static_cast<double>(counters()[2] - was[2]) / frames);
	}
	uint64_t hash = 0xcbf29ce484222325ull;
	for (uint32_t i = 0; i < 2; i++) {
		Cmd r;
		hash = Hash(Render(r, out[i], (name + (i == 0 ? "_0" : "_1")).c_str()), hash);
	}
	std::fprintf(stderr, "HASH %s %016llx\n", name.c_str(), static_cast<unsigned long long>(hash));
}

constexpr uint32_t Side = 128, Targets = 4, Slots_ = 24;

// Every stream is a function of its seed: the CPU writes what draws read only after it waited for them.
uint64_t Stream(uint32_t seed) {
	Rng         rng {seed * 0x9e3779b9u | 1u};
	Cmd::Target t[Targets];
	const auto  format = [&](Cmd::Target& x, Format f) {
        x.layout = f.layout, x.type = f.type, x.swap = f.swap, x.format = f.format, x.bpe = f.bpe;
	};
	for (uint32_t i = 0; i < Targets; i++) {
		t[i] = NewTarget(Side, Side, Rgba16F); // room for either format
		if ((i & 1u) != 0) format(t[i], Rgba8);
	}
	const uint64_t slots = Alloc(Slots_ * sizeof(Six), 256), consts = Alloc(256 * 32, 256);
	const auto     new_quad = [&] {
        const float x = -1.0f + 1.5f * rng.unit(), y = -1.0f + 1.5f * rng.unit();
        return QuadVertices(x, y, x + 0.1f + 0.4f * rng.unit(), y + 0.1f + 0.4f * rng.unit());
	};
	const auto write_slot = [&](uint32_t i) {
		const auto q = new_quad();
		std::memcpy(Host(slots + i * sizeof(Six)), q.data(), sizeof q);
		CpuWrote(slots + i * sizeof(Six), sizeof q);
	};
	for (uint32_t i = 0; i < Slots_; i++) write_slot(i);
	for (uint32_t i = 0; i < 256; i++) {
		auto* f = HostAs<float>(consts + i * 32);
		for (uint32_t k = 0; k < 8; k++) f[k] = rng.unit();
	}
	CpuWrote(consts, 256 * 32);
	const uint64_t extra      = ExtraBase + (uint64_t {seed} << 26u);
	constexpr auto ExtraBytes = uint64_t {64} << 10u;
	bool           mapped     = false;
	const uint64_t label      = Alloc(8, 8);
	// What a vertex shader writes to (the first word), and behind it, in the same buffer, a table of a later draw.
	const uint64_t stored = Alloc(64, 256);
	const auto     table  = W(BufferSharp(consts + 9 * 32, 32, 1, F32x4_FLOAT));
	std::memcpy(HostAs<uint32_t>(stored + 32), table.data(), table.size() * 4);
	CpuWrote(stored, 64);

	Cmd        c;
	uint32_t   bound = 0;
	const auto bind  = [&](uint32_t i) {
        c.DrawDefaults();
        c.Color(0, t[i]);
        c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
        c.Viewport(Side, Side);
        bound = i;
	};
	const auto fresh = [&](uint32_t i) {
		c.Barrier();
		bind(i);
		Fill(c, {{rng.unit(), rng.unit(), rng.unit(), 1}});
	};
	const auto wait = [&] {
		PSM_CHECK(SubmitAndWait(c.w));
		c = {};
		bind(bound);
	};
	for (uint32_t i = 0; i < Targets; i++) fresh(i);
	uint64_t hash = 0xcbf29ce484222325ull;
	for (uint32_t op = 0; op < 1800; op++) {
		switch (rng(60)) {
			case 0: c.Barrier(); bind(rng(Targets)); break;
			case 1: c.Barrier(); break;
			case 2: // the CPU waits, then uses the memory for something else
				wait();
				for (uint32_t k = 0; k < 6; k++) write_slot(rng(Slots_));
				break;
			case 3: // a submit nobody waits for
				c.Label(label, op + 1);
				Submit(c.w);
				c = {};
				bind(bound);
				break;
			case 4: { // the command processor writes a constant
				const float v = rng.unit();
				c.WriteData(consts + rng(256) * 32 + 16, {std::bit_cast<uint32_t>(v)});
				break;
			}
			case 5: { // ... copies vertices
				const auto a = rng(Slots_), b = rng(Slots_);
				c.Barrier();
				if (a != b) c.DmaCopy(slots + a * sizeof(Six), slots + b * sizeof(Six), sizeof(Six));
				break;
			}
			case 6: { // a compute shader copies constants
				c.Barrier();
				const uint64_t dst = consts + rng(128) * 32;
				const float    v   = rng.unit();
				c.Cs(CONF_CS(cs_fill_sdk), Words({W(BufferSharp(dst, 4, 8, F32_UINT)), {std::bit_cast<uint32_t>(v), std::bit_cast<uint32_t>(1 - v), std::bit_cast<uint32_t>(v), std::bit_cast<uint32_t>(1.0f), 8u}}), 64, 1, 1, 1);
				c.Dispatch(1, 1, 1);
				c.Barrier();
				break;
			}
			case 7: { // a target's memory becomes a target of another format
				const auto i = rng(Targets);
				format(t[i], rng(2) != 0 ? Rgba8 : Rgba16F);
				fresh(i);
				break;
			}
			case 8: // memory that comes and goes
				if (mapped) {
					wait();
					UnmapExtra(extra, ExtraBytes);
				} else {
					wait();
					if (!MapExtra(extra, ExtraBytes)) break;
					const auto q = new_quad();
					std::memcpy(Extra(extra), q.data(), sizeof q);
					CpuWrote(extra, sizeof q);
				}
				mapped = !mapped;
				break;
			case 9: // a whole target is looked at
				hash = Hash(Render(c, t[rng(Targets)], nullptr), hash);
				c    = {};
				bind(bound);
				break;
			case 10: c.Scissor(rng(64), rng(64), 32 + rng(64), 32 + rng(64)); break;
			case 11: c.Scissor(0, 0, Side, Side); break;
			case 12: c.Cx(Pm4::CB_BLEND0_CONTROL, rng(2) != 0 ? 4u | (5u << 8u) | (1u << 30u) : 0u); break;
			case 13: // a draw that writes memory, and one that reads its table there
			case 14:
				c.Vs(CONF_VS(vs_counted), W(BufferSharp(stored, 4, 16, F32_UINT)));
				c.Ps(CONF_PS(ps_color), W({rng.unit(), rng.unit(), rng.unit(), 0.5f}));
				c.DrawAuto(3);
				if (rng(8) == 0) {
					c.Vs(CONF_VS(vs_pull), VertexSharp(slots + rng(Slots_) * sizeof(Six), 6));
					c.Ps(CONF_PS(ps_cbuf_table), Pointer(stored + 32));
					c.DrawAuto(6);
				}
				break;
			default: {
				const uint64_t v = mapped && rng(8) == 0 ? extra : slots + rng(Slots_) * sizeof(Six);
				c.Vs(CONF_VS(vs_pull), VertexSharp(v, 6));
				switch (rng(3)) {
					case 0: c.Ps(CONF_PS(ps_color), W({rng.unit(), rng.unit(), rng.unit(), 0.5f})); break;
					case 1: c.Ps(CONF_PS(ps_cbuf), W(BufferSharp(consts + rng(256) * 32, 32, 1, F32x4_FLOAT))); break;
					default: {
						const auto from = (bound + 1 + rng(Targets - 1)) % Targets;
						c.Ps(CONF_PS(ps_tex), TexSharps(t[from]));
						break;
					}
				}
				c.DrawAuto(6);
				break;
			}
		}
	}
	for (uint32_t i = 0; i < Targets; i++) {
		const auto name = "threads_stream_" + std::to_string(seed) + "_" + std::to_string(i);
		hash            = Hash(Render(c, t[i], name.c_str()), hash);
		c               = {};
	}
	if (mapped) UnmapExtra(extra, ExtraBytes);
	return hash;
}

} // namespace

PSM_TEST(threads_many_draws) {
	CONF_START();
	ManyDraws(false);
}

PSM_TEST(threads_storing_draws) {
	CONF_START();
	ManyDraws(true);
}

PSM_TEST(threads_random_streams) {
	CONF_START();
	const uint32_t seeds = EnvCount("PSM_CONF_SEEDS", 4);
	for (uint32_t seed = 1; seed <= seeds; seed++) {
		std::fprintf(stderr, "HASH threads_stream_%u %016llx\n", seed, static_cast<unsigned long long>(Stream(seed)));
	}
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
