// psm-src: tests/psm/conf/conf_host.mm
// One node test of the ray hardware, as the recompiler writes it out in shader code: random rays against random triangles
// (all four of a node's) and boxes (16-bit, 32-bit, shared exponents), against the recompiler's own model (BvhReference.h).
#include "conf/conf_rays.h"

#include "graphics/shader/recompiler/BvhReference.h"

#include <cmath>
#include <random>
#include <string>
using namespace Conf;
namespace Ref = Libs::Graphics::ShaderRecompiler::BvhReference;

namespace {

constexpr uint32_t Cases = 4096;

struct Case {
	uint32_t node = 0;
	float    extent = 0, origin[3] {}, dir[3] {}, inv[3] {}, unused[5] {};
};
static_assert(sizeof(Case) == 64);

uint64_t ShaderVisible(uint64_t bytes) { // memory a kernel has read (it is in the page table)
	const uint64_t at = Alloc(bytes, 65536), out = Alloc(bytes, 65536);
	std::memset(Host(at), 0, bytes);
	CpuWrote(at, bytes);
	const auto n = static_cast<uint32_t>(bytes / 4u);
	Cmd        c;
	c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(at, 4, n, F32_UINT)), W(BufferSharp(out, 4, n, F32_UINT)), {0u}}), 64, 1, 1, 1);
	c.Dispatch(n / 64u, 1, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	return at;
}

struct Random {
	std::mt19937 engine {7};
	float        F(float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(engine); }
	uint32_t     U(uint32_t n) { return static_cast<uint32_t>(engine() % n); }
};

uint16_t Half(float f) { // in the normal range, rounded towards zero
	const uint32_t bits = Ref::B(f);
	if (std::fabs(f) < 6.2e-5f) return static_cast<uint16_t>((bits >> 16u) & 0x8000u);
	return static_cast<uint16_t>(((bits >> 16u) & 0x8000u) | ((((bits >> 23u) & 0xffu) - 112u) << 10u) | ((bits >> 13u) & 0x3ffu));
}
void SetBits(uint32_t* node, uint32_t first, uint32_t count, uint32_t value) {
	for (uint32_t i = 0; i < count; i++) {
		const uint32_t at = first + i;
		node[at / 32u] = (node[at / 32u] & ~(1u << (at % 32u))) | (((value >> i) & 1u) << (at % 32u));
	}
}

// A node of the type at (0, 0, 0) +- 4; the cases' rays start outside and go towards it, or near it.
void Node(uint32_t* n, uint32_t type, Random& r) {
	if (type < 4) {
		for (uint32_t i = 0; i < 15; i++) n[i] = Ref::B(r.F(-4, 4));
		n[15] = r.engine();
		return;
	}
	for (uint32_t c = 0; c < 4; c++) {
		float lo[3], hi[3];
		for (uint32_t k = 0; k < 3; k++) {
			lo[k] = r.F(-4, 3);
			hi[k] = lo[k] + r.F(0.2f, 4);
		}
		if (type == 6) {
			SetBits(n, 29u + 3u * c, 3, std::array<uint32_t, 4> {0, 4, 5, 6}[r.U(4)]);
			SetBits(n, 41u + 2u * c, 2, r.U(8) == 0 ? 3u : 0u);
			for (uint32_t k = 0; k < 3; k++) { // exponent 130: a field's unit is 2^(130 - 127 - 16) = 2^-13
				SetBits(n, 56u + 8u * k, 8, 130);
				const auto field = [](float f) {
					const auto m = static_cast<uint32_t>(std::min(std::fabs(f) * 8192.0f, 131071.0f));
					return (f < 0 ? 1u << 17u : 0u) | m;
				};
				SetBits(n, 80u + 18u * (6u * c + k), 18, field(lo[k]));
				SetBits(n, 80u + 18u * (6u * c + 3u + k), 18, field(hi[k]));
			}
			continue;
		}
		n[c] = r.U(8) == 0 ? 0xffffffffu : (r.U(1000) << 3u) | 5u;
		for (uint32_t k = 0; k < 6; k++) {
			const float f = k < 3 ? lo[k] : hi[k - 3];
			if (type == 4) {
				auto& word = n[4 + c * 3 + k / 2];
				word       = k % 2 == 0 ? (word & 0xffff0000u) | Half(f) : (word & 0xffffu) | (uint32_t {Half(f)} << 16u);
			} else {
				n[4 + c * 6 + k] = Ref::B(f);
			}
		}
	}
	if (type == 6) SetBits(n, 0, 29, r.U(1u << 20u));
}

void Run(uint32_t type, bool sort, bool lengths) {
	const uint64_t nodes = ShaderVisible(Cases * 128u), cases = Alloc(Cases * 64u, 256), out = Alloc(Cases * 16u, 256);
	Random         r;
	r.engine.seed(type * 4u + (sort ? 2u : 0u) + (lengths ? 1u : 0u));
	for (uint32_t i = 0; i < Cases; i++) {
		Node(HostAs<uint32_t>(nodes + i * 128u), type, r);
		Case  c;
		float target[3];
		c.node   = ((i * 2u) << 3u) | type;
		c.extent = r.U(4) == 0 ? r.F(1, 12) : 1e30f;
		for (int k = 0; k < 3; k++) {
			c.origin[k] = r.F(-8, 8);
			target[k]   = r.F(-3, 3);
			c.dir[k]    = target[k] - c.origin[k];
		}
		const float scale = lengths ? r.F(0.01f, 10) : 1 / std::sqrt(c.dir[0] * c.dir[0] + c.dir[1] * c.dir[1] + c.dir[2] * c.dir[2]);
		for (int k = 0; k < 3; k++) {
			c.dir[k] *= scale;
			c.inv[k] = 1 / c.dir[k];
		}
		*HostAs<Case>(cases + i * 64u) = c;
	}
	CpuWrote(nodes, Cases * 128u);
	CpuWrote(cases, Cases * 64u);
	std::memset(Host(out), 0xee, Cases * 16u);
	CpuWrote(out, Cases * 16u);
	const std::vector<uint32_t> sharp {static_cast<uint32_t>(nodes >> 8u), static_cast<uint32_t>(nodes >> 40u) | (sort ? 1u << 31u : 0u),
	                                   Cases * 2u - 1u, 8u << 28u};
	Cmd c;
	c.Cs(CONF_CS(cs_bvh), Words({sharp, W(BufferSharp(cases, 64, Cases, F32_UINT)), W(BufferSharp(out, 16, Cases, F32_UINT))}), 64, 1, 1, 1);
	c.Dispatch(Cases / 64u, 1, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(out, Cases * 16u);
	uint32_t hits = 0, wrong = 0, first = 0, lane[2] {};
	for (uint32_t i = 0; i < Cases; i++) {
		const auto& k = *HostAs<Case>(cases + i * 64u);
		Ref::Ray    ray;
		ray.extent = k.extent;
		for (int a = 0; a < 3; a++) ray.origin[a] = k.origin[a], ray.dir[a] = k.dir[a], ray.inv[a] = k.inv[a];
		const auto  want = Ref::Intersect({sharp[0], sharp[1], sharp[2], sharp[3]}, k.node, ray,
		                                  [](uint64_t at) { return *HostAs<uint32_t>(at); }, Ref::Math {.flush = false});
		const auto* got  = HostAs<uint32_t>(out + i * 16u);
		bool        same = true;
		if (type < 4) {
			const bool miss = want[0] == Ref::PlusInf, got_miss = got[0] == Ref::PlusInf;
			hits += miss ? 0u : 1u;
			same = miss == got_miss;
			for (int d = 0; d < 2 && same && !miss; d++) same = std::fabs(Ref::F(want[d]) - Ref::F(got[d])) <= 1e-3f * std::fabs(Ref::F(want[d])) + 1e-3f;
		} else {
			for (int d = 0; d < 4; d++) {
				hits += want[d] != Ref::InvalidNode ? 1u : 0u;
				same = same && want[d] == got[d];
			}
		}
		if (!same) {
			first = wrong++ == 0 ? i : first;
			lane[(i / 32u) % 2u]++;
		}
	}
	PsmTest::Checks()++;
	if (hits < Cases / 16u) PsmTest::Fail(__FILE__, __LINE__, ("only " + std::to_string(hits) + " hits").c_str());
	if (wrong > Cases / 256u) { // rays along an edge may go either way
		const auto* got = HostAs<uint32_t>(out + first * 16u);
		char        text[256];
		std::snprintf(text, sizeof(text), "type %u sort %d: %u of %u wrong (lanes 0-31 %u, 32-63 %u), the first %u: %08x %08x %08x %08x",
		              type, sort ? 1 : 0, wrong, Cases, lane[0], lane[1], first, got[0], got[1], got[2], got[3]);
		PsmTest::Fail(__FILE__, __LINE__, text);
	}
}

} // namespace

PSM_TEST(bvh_triangles) {
	CONF_START();
	for (uint32_t type = 0; type < 4; type++) {
		Run(type, false, false);
		Run(type, false, true);
	}
}

PSM_TEST(bvh_boxes) {
	CONF_START();
	for (const uint32_t type: {4u, 5u}) {
		for (const bool sort: {false, true}) Run(type, sort, false);
	}
}

PSM_TEST(bvh_boxes_shared_exponents) {
	CONF_START();
	for (const bool sort: {false, true}) Run(6, sort, false);
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int        main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
