#include "graphics/psm/psm_mesh_dissolve.h"

#include <array>
#include <cassert>
#include <cstdio>
#include <vector>

using namespace Libs::Graphics::Psm;

static void Check(uint32_t n, uint32_t base, uint32_t count, Dissolve::Decision decision) {
	Dissolve::Draw draw {Dissolve::Vertex, Dissolve::Pixel, 1280, 720, 115, 1, 7, 1, count, n,
	                     true, 4, 0, 1, true, true, false, 3, false};
	assert(Dissolve::MatchesState(draw));
	const bool matches = Dissolve::Matches(draw, decision.tail_budget);
	assert(matches == (count == 1 && (decision.tail_budget ? n > decision.tail_budget : n >= 8192)));
	std::vector<uint32_t> cpu, gpu;
	const auto effective = matches ? decision : Dissolve::Decision {};
	effective.IssueRanges(n, [&](uint32_t offset, uint32_t length) {
		for (uint32_t i = 0; i < length; ++i) cpu.push_back(base + offset + i);
	});

	std::array<uint32_t, 36> src {n ? 1u : 0u, n, 1, 0, count, 17, base, 4, 50, 19};
	for (unsigned i = 10; i < src.size(); ++i) src[i] = 100 + i;
	const auto selection = MeshDissolve::Select(decision);
	for (uint32_t i = 0; i < selection.runs; ++i) {
		auto dst = src;
		if (selection.reduced) {
			dst.fill(0);
			MeshDissolve::Record(src.data(), dst.data(), {decision.stride, Dissolve::Minimum(decision.tail_budget)},
			                     selection.first + i, decision.tail_budget != 0);
		}
		for (unsigned k = 0; k < src.size(); ++k)
			if (k != 1 && k != 6) assert(src[k] == dst[k]);
		if (!matches && i == 0) assert(src == dst);
		for (uint32_t j = 0; j < dst[1]; ++j) gpu.push_back(dst[6] + j);
	}
	assert(cpu == gpu);
}

static void FallingTail() {
	const auto options = Dissolve::Select(nullptr, nullptr, nullptr, "4", nullptr, nullptr, "1", "1");
	assert(options.tail_budget == 3000);
	Dissolve::Governor governor(options);
	const auto active = governor.Plan(1, 1, 1);
	assert(active.tail_budget == 3000 && active.stride == 4);
	Dissolve::Draw draw {Dissolve::Vertex, Dissolve::Pixel, 1280, 720, 115, 1, 7, 1, 1, 0,
	                     true, 4, 0, 1, true, true, false, 3, false};
	uint32_t previous = 5500;
	std::array<bool, 12000> visible {};
	for (int n = 22000; n >= 0; --n) {
		draw.instances = n;
		const auto d = Dissolve::Matches(draw, active.tail_budget) ? active : Dissolve::Decision {};
		const auto kept = d.Instances(n);
		assert(kept == uint32_t(n >= 12000 ? (n + 3) / 4 : std::min(n, 3000)));
		assert(kept <= previous && previous - kept <= 1);
		previous = kept;

		std::array<uint32_t, 36> src {1, uint32_t(n), 1, 0, 1, 0, 37}, dst {};
		uint32_t slot = 0, end = 0, sum = 0;
		d.IssueRanges(n, [&](uint32_t start, uint32_t length) {
			assert(start >= end && length && start + length <= draw.instances);
			MeshDissolve::Record(src.data(), dst.data(), {4, Dissolve::Minimum(3000)}, slot++, true);
			assert(dst[6] == 37 + start && dst[1] == length);
			if (n <= 12000) {
				// No previously selected, surviving index may land in a gap.
				for (uint32_t i = end; i < start; ++i) assert(!visible[i]);
				std::fill(visible.begin() + start, visible.begin() + start + length, true);
			}
			end = start + length;
			sum += length;
		});
		if (n <= 12000)
			for (uint32_t i = end; i < draw.instances; ++i) assert(!visible[i]);
		assert(sum == kept);
	}
}

int main() {
	FallingTail();
	for (uint32_t budget : {16u, 2048u, 3001u, 8192u}) {
		for (uint32_t stride = 2; stride <= 8; ++stride) {
			for (uint32_t n : {0u, budget, budget + 1, 8191u, 8192u, budget * stride - 1, 65535u}) {
				Check(n, 37, 1, {.stride = stride, .tail_budget = budget});
				Check(n, 37, 2, {.stride = stride, .tail_budget = budget});
			}
		}
	}
	for (uint32_t base: {0u, 37u, UINT32_MAX - 100u}) {
		for (uint32_t n: {0u, 1u, 17u, 8191u, 8192u, 8193u, 8194u, 8195u, 8200u, 12345u, 32768u, 65535u}) {
			Check(n, base, 1, {});
			Check(n, base, 1, {.cap = true});
			for (uint32_t stride = 2; stride <= 8; ++stride) {
				Check(n, base, 1, {.stride = stride});
				Check(n, base, 1, {.stride = stride, .skip = true});
				Check(n, base, 2, {.stride = stride});
			}
		}
	}
	std::puts("psm_mesh_dissolve_test: all tests passed");
}
