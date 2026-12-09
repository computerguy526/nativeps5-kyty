// nps5 ryhitch2: KYTY_WRITE_RANGE_GATHER_GPU_READS (renderer/pipeline/gatherGpuReads.h): where a gather Load reads the
// bytes the dispatch will read. Truth table, and a page model (CPU-dirty / clean / GPU-owned pages, lagging marks,
// writers with ticks: completed, submitted, in the recording; address writers without marks; pending publications):
// every non-refused read must equal what the dispatch reads after its bindings' uploads. Mutants must be caught.
// Synthetic data only, no GPU.
#include "graphics/host_gpu/renderer/pipeline/gatherGpuReads.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

using namespace Libs::Graphics::GatherGpuReads;

static int g_checks = 0, g_failures = 0;
static void Check(bool ok, const char* what) {
	g_checks++;
	if (!ok) {
		std::printf("FAIL: %s\n", what);
		g_failures++;
	}
}

static Range Ok() {
	Range r;
	r.one_buffer = true;
	return r;
}
static Page Gpu(uint64_t newest) {
	Page p;
	p.known     = true;
	p.gpu_owned = true;
	p.has_exact = true;
	p.newest    = newest;
	return p;
}

static void TestTable() {
	Check(ParseLive(nullptr) == 0 && ParseLive("") == 0 && ParseLive("0") == 0 && ParseLive("on") == 0 &&
	          ParseLive("1") == 1 && ParseLive("11") == 0,
	      "parse: only 1 is on");
	Page cpu;
	cpu.known     = true;
	cpu.cpu_dirty = true;
	Check(PageSource(Ok(), cpu, 10) == Source::Backing, "CPU-dirty page: backing");
	Page clean;
	clean.known = true;
	Check(PageSource(Ok(), clean, 10) == Source::Backing, "clean page: backing");
	Page lag = clean;
	lag.has_exact = true;
	lag.newest    = 99;
	Check(PageSource(Ok(), lag, 10) == Source::Backing, "lagging marks on a CPU-owned page: backing");
	Check(PageSource(Ok(), Gpu(10), 10) == Source::Buffer, "GPU-owned, writer complete (== known): buffer");
	Check(PageSource(Ok(), Gpu(11), 10) == Source::Refuse, "GPU-owned, writer not known complete: refuse");
	Page noex = Gpu(0);
	noex.has_exact = false;
	noex.newest    = 50;
	Check(PageSource(Ok(), noex, 10) == Source::Buffer, "GPU-owned without exact bytes: buffer (tick not used)");
	Page both = Gpu(1);
	both.cpu_dirty = true;
	Check(PageSource(Ok(), both, 10) == Source::Refuse, "CPU-dirty and GPU-owned: refuse");
	Page unk = Gpu(1);
	unk.known = false;
	Check(PageSource(Ok(), unk, 10) == Source::Refuse && PageSource(Ok(), Page {}, 10) == Source::Refuse,
	      "tracker did not answer: refuse");
	auto r = Ok();
	r.unbounded_pending = true;
	Check(PageSource(r, Gpu(1), 10) == Source::Refuse && PageSource(r, cpu, 10) == Source::Backing,
	      "address writer pending: GPU-owned refused, CPU-owned still backing");
	r = Ok();
	r.pending = true;
	Check(PageSource(r, cpu, 10) == Source::Refuse && PageSource(r, Gpu(1), 10) == Source::Refuse, "pending: refuse");
	r = Ok();
	r.gpu_image = true;
	Check(PageSource(r, clean, 10) == Source::Refuse, "image: refuse");
	r = Ok();
	r.one_buffer = false;
	Check(PageSource(r, clean, 10) == Source::Refuse, "not one buffer: refuse");
}

// Page model. Each page: backing bytes, buffer bytes (the cache buffer's current content), ownership, writers.
namespace Model {
constexpr int Bytes = 16;
struct W {
	uint64_t tick;
	int      at;
	uint8_t  value;
	bool     marked;
};
struct P {
	std::vector<uint8_t> backing, buffer;
	bool                 cpu_dirty = false, gpu_owned = false, lagging = false;
	std::vector<W>       writers; // writes into the buffer of this page
};
enum class Mutant { None, IgnoreTick, BackingForGpu, BufferForBoth, IgnoreUnbounded };

static Source Decide(Mutant m, const Range& r, const Page& p, uint64_t known) {
	switch (m) {
		case Mutant::IgnoreTick: {
			auto q = p;
			q.has_exact = false;
			return PageSource(r, q, known);
		}
		case Mutant::BackingForGpu:
			if (p.gpu_owned && !p.cpu_dirty) return Source::Backing;
			return PageSource(r, p, known);
		case Mutant::BufferForBoth:
			if (p.gpu_owned && p.cpu_dirty && r.one_buffer && !r.pending && !r.gpu_image) return Source::Buffer;
			return PageSource(r, p, known);
		case Mutant::IgnoreUnbounded: {
			auto q              = r;
			q.unbounded_pending = false;
			return PageSource(q, p, known);
		}
		default: return PageSource(r, p, known);
	}
}

struct Result {
	uint64_t reads = 0, buffer = 0, backing = 0, refused = 0, wrong = 0;
};

static Result Run(Mutant m, uint32_t seeds) {
	Result res;
	for (uint32_t s = 0; s < seeds; s++) {
		std::mt19937 rng(7000 + s);
		const uint64_t current = 20 + rng() % 10, done = rng() % current, known = done - std::min<uint64_t>(done, rng() % 3);
		P p;
		p.backing.resize(Bytes);
		p.buffer.resize(Bytes);
		for (int i = 0; i < Bytes; i++) p.backing[i] = static_cast<uint8_t>(rng());
		const int kind = static_cast<int>(rng() % 5); // 0 clean, 1 CPU-dirty, 2 GPU-owned, 3 lagging, 4 both
		p.buffer = p.backing;
		if (kind == 1 || kind == 4) {
			for (int i = 0; i < Bytes; i++) p.backing[i] ^= static_cast<uint8_t>(rng() | 1); // CPU wrote after the upload
			p.cpu_dirty = true;
		}
		bool unbounded = false;
		if (kind == 2 || kind == 4) {
			p.gpu_owned = true;
			const int n = 1 + static_cast<int>(rng() % 3);
			for (int k = 0; k < n; k++) {
				W w {1 + rng() % current, static_cast<int>(rng() % Bytes), static_cast<uint8_t>(rng() | 1), rng() % 6 != 0};
				p.writers.push_back(w);
				if (!w.marked && w.tick > done) unbounded = true;
			}
			// Earlier completed writes are already in the buffer; the backing is stale there.
			for (const auto& w: p.writers) if (w.tick <= done) p.buffer[w.at] = w.value;
		}
		if (kind == 3) p.lagging = true; // marks on a CPU-owned page: the backing is current
		Range r;
		r.one_buffer        = true;
		r.unbounded_pending = unbounded;
		Page pg;
		pg.known     = true;
		pg.cpu_dirty = p.cpu_dirty;
		pg.gpu_owned = p.gpu_owned;
		for (const auto& w: p.writers) {
			if (w.marked) {
				pg.has_exact = true;
				pg.newest    = std::max(pg.newest, w.tick);
			}
		}
		if (p.lagging) {
			pg.has_exact = true;
			pg.newest    = current; // even a recent lagging mark does not matter on a CPU-owned page
		}
		// Truth: what the dispatch (recorded now, in `current`) reads.
		std::vector<uint8_t> truth;
		bool                 defined = true;
		if (p.gpu_owned && p.cpu_dirty) {
			defined = false; // the model does not define it: any non-refused answer is wrong
		} else if (p.gpu_owned) {
			truth = p.buffer;
			for (const auto& w: p.writers) if (w.tick > done && w.tick <= current) truth[w.at] = w.value;
		} else {
			truth = p.backing; // the upload copies a CPU-dirty page in; a clean page's buffer equals it
		}
		const auto src = Decide(m, r, pg, known);
		res.reads++;
		if (src == Source::Refuse) {
			res.refused++;
			continue;
		}
		(src == Source::Buffer ? res.buffer : res.backing)++;
		const auto& got = src == Source::Buffer ? p.buffer : p.backing;
		if (!defined || got != truth) res.wrong++;
	}
	return res;
}
} // namespace Model

static void TestModel() {
	using Model::Mutant;
	const auto r = Model::Run(Mutant::None, 20000);
	std::printf("  model: %llu reads, buffer %llu backing %llu refused %llu, wrong %llu\n",
	            static_cast<unsigned long long>(r.reads), static_cast<unsigned long long>(r.buffer),
	            static_cast<unsigned long long>(r.backing), static_cast<unsigned long long>(r.refused),
	            static_cast<unsigned long long>(r.wrong));
	Check(r.wrong == 0, "model: every non-refused read equals what the dispatch reads");
	Check(r.buffer > 1000 && r.backing > 1000 && r.refused > 1000, "model: all three outcomes happen");
	struct {
		Mutant      m;
		const char* name;
	} mutants[] = {{Mutant::IgnoreTick, "writer tick ignored"},
	               {Mutant::BackingForGpu, "backing for a GPU-owned page"},
	               {Mutant::BufferForBoth, "buffer for a CPU-dirty GPU-owned page"},
	               {Mutant::IgnoreUnbounded, "address writer ignored"}};
	for (const auto& mu: mutants) {
		const auto mr = Model::Run(mu.m, 20000);
		char       what[128];
		std::snprintf(what, sizeof(what), "mutant caught: %s (%llu wrong)", mu.name,
		              static_cast<unsigned long long>(mr.wrong));
		std::printf("  %s\n", what);
		Check(mr.wrong > 0, what);
	}
}

int main() {
	TestTable();
	TestModel();
	std::printf("gather_gpu_reads_tests: %d checks, %d failures\n", g_checks, g_failures);
	return g_failures == 0 ? 0 : 1;
}
