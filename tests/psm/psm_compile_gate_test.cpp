// NPS5_PSM_COMPILE_GATE (psm_compile_gate.h): admission of Metal compiles by estimated service memory.
#include "graphics/psm/psm_compile_gate.h"
#include "psm_test.h"

#include <atomic>
#include <thread>
#include <vector>

namespace CG = Libs::Graphics::Psm::CompileGate;

namespace {
constexpr uint64_t MB = uint64_t {1} << 20u, GB = uint64_t {1} << 30u;
}

PSM_TEST(word_and_budget) {
	PSM_CHECK(CG::ParseOn("1"));
	PSM_CHECK(!CG::ParseOn("0"));
	PSM_CHECK(CG::ParseOn(""));      // default on
	PSM_CHECK(CG::ParseOn(nullptr)); // default on
	PSM_CHECK(CG::BudgetFor(16 * GB) == 3 * GB);
	PSM_CHECK(CG::BudgetFor(24 * GB) == 4 * GB + 512 * MB);
	PSM_CHECK(CG::BudgetFor(8 * GB) == 1 * GB + 512 * MB);
	PSM_CHECK(CG::BudgetFor(16 * GB, "2048") == 2 * GB);
	PSM_CHECK(CG::BudgetFor(16 * GB, "0") == 3 * GB);  // not a budget: the RAM's
	PSM_CHECK(CG::BudgetFor(16 * GB, "-5") == 3 * GB);
	PSM_CHECK(CG::BudgetFor(16 * GB, "") == 3 * GB);
}

PSM_TEST(estimate_is_200_per_msl_byte) {
	PSM_CHECK(CG::Estimate(13 * MB) == 2600 * MB);    // the 13 MB RT kernel: measured 2.35 GB
	PSM_CHECK(CG::Estimate(1000) == 200000);
	PSM_CHECK(CG::Estimate(0) == CG::UnknownBytes);    // a pipeline of unknown texts
}

PSM_TEST(interrupted_is_the_service_dropping) {
	PSM_CHECK(CG::Interrupted("msl: Compiler encountered XPC_ERROR_CONNECTION_INTERRUPTED"));
	PSM_CHECK(CG::Interrupted("Connection interrupted"));
	PSM_CHECK(!CG::Interrupted("msl: program_source:12:3: error: use of undeclared identifier"));
	PSM_CHECK(!CG::Interrupted(""));
	PSM_CHECK(!CG::Interrupted("XPC_ERROR_CONNECTION_INVALID"));
}

PSM_TEST(always_one_however_big) {
	CG::Gate g(3 * GB);
	auto     big = g.TryEnter(CG::Estimate(22 * MB), false); // 4.4 GB > budget
	PSM_CHECK(big.held);
	PSM_CHECK(g.Snapshot().over_budget == 1);
	auto second = g.TryEnter(CG::Estimate(13 * MB), false); // a second huge one waits
	PSM_CHECK(!second.held);
	g.Leave(big);
	second = g.TryEnter(CG::Estimate(13 * MB), false);
	PSM_CHECK(second.held);
	g.Leave(second);
	PSM_CHECK(g.Running() == 0);
}

PSM_TEST(budget_admits_until_full) {
	CG::Gate g(3 * GB);
	auto a = g.TryEnter(1400 * MB, false), b = g.TryEnter(1400 * MB, false), c = g.TryEnter(1400 * MB, false);
	PSM_CHECK(a.held && b.held && !c.held); // 2.8 GB fit, 4.2 do not
	auto d = g.TryEnter(150 * MB, false); // 2.95 GB: fits
	PSM_CHECK(d.held);
	const auto s = g.Snapshot();
	PSM_CHECK(s.peak_bytes == 2950 * MB && s.peak_running == 3);
	g.Leave(a);
	g.Leave(b);
	g.Leave(d);
	PSM_CHECK(g.Running() == 0);
}

PSM_TEST(small_compiles_pass_beside_a_huge_one) {
	CG::Gate g(3 * GB); // small lane: 256 MB
	auto big = g.TryEnter(CG::Estimate(21 * MB), false);
	PSM_CHECK(big.held);
	std::vector<CG::Gate::Ticket> small;
	for (int i = 0; i < 4; i++) small.push_back(g.TryEnter(CG::Estimate(300 * 1024), false)); // 60 MB each
	PSM_CHECK(small[0].held && small[1].held && small[2].held && small[3].held);              // 240 MB
	PSM_CHECK(!g.TryEnter(CG::Estimate(300 * 1024), false).held);                              // 300: lane full
	PSM_CHECK(!g.TryEnter(CG::Estimate(1 * MB), false).held); // a 1 MB text is not small: waits for the big one
	for (auto& t: small) g.Leave(t);
	g.Leave(big);
	PSM_CHECK(g.Running() == 0);
}

PSM_TEST(exclusive_retry_runs_alone) {
	CG::Gate g(3 * GB);
	auto small = g.TryEnter(10 * MB, false);
	PSM_CHECK(small.held);
	PSM_CHECK(!g.TryEnter(CG::Estimate(13 * MB), true).held); // something runs: the retry waits
	// A waiting retry stops new compiles from starting.
	std::atomic<bool> in {false};
	std::thread       retry([&] {
        auto t = g.Enter(CG::Estimate(13 * MB), true);
        in     = true;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        g.Leave(t);
    });
	for (int i = 0; i < 200 && g.Snapshot().exclusive == 0; i++) {
		// the retry thread is waiting now (or soon); a new small compile must not be admitted while it waits
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
		if (i == 20) {
			PSM_CHECK(!g.TryEnter(1 * MB, false).held);
			break;
		}
	}
	PSM_CHECK(!in.load());
	g.Leave(small); // the last one running ends: the retry starts alone
	for (int i = 0; i < 500 && !in.load(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(1));
	PSM_CHECK(in.load());
	PSM_CHECK(!g.TryEnter(1 * MB, false).held); // nothing beside it, not even a small one
	retry.join();
	auto after = g.TryEnter(1 * MB, false);
	PSM_CHECK(after.held);
	g.Leave(after);
	PSM_CHECK(g.Snapshot().exclusive == 1);
}

PSM_TEST(many_threads_never_exceed_the_budget_beyond_one) {
	CG::Gate              g(3 * GB);
	std::atomic<uint64_t> now_bytes {0}, worst {0};
	std::atomic<int>      now_big {0}, worst_big {0};
	std::vector<std::thread> threads;
	const uint64_t sizes[] = {13 * MB, 15 * MB, 20 * MB, 20 * MB, 22 * MB, 1 * MB, 1 * MB, 200 * 1024, 50 * 1024};
	for (int i = 0; i < 36; i++) {
		threads.emplace_back([&, i] {
			const uint64_t est = CG::Estimate(sizes[i % 9]);
			auto           t   = g.Enter(est, false);
			const bool     big = sizes[i % 9] >= 13 * MB; // the RT kernels
			if (big) {
				const int n = ++now_big;
				for (int w = worst_big.load(); n > w && !worst_big.compare_exchange_weak(w, n);) {}
			}
			if (!t.lane) {
				const uint64_t b = now_bytes += est;
				for (uint64_t w = worst.load(); b > w && !worst.compare_exchange_weak(w, b);) {}
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(2));
			if (!t.lane) now_bytes -= est;
			if (big) --now_big;
			g.Leave(t);
		});
	}
	for (auto& t: threads) t.join();
	PSM_CHECK(worst_big.load() == 1);           // two of these huge kernels never ran at once (each > budget / 2)
	PSM_CHECK(worst.load() <= CG::Estimate(22 * MB)); // over the budget only by one alone
	PSM_CHECK(g.Snapshot().admitted == 36 && g.Running() == 0);
}

PSM_TEST(word_off_changes_nothing) {
	// Off (=0): no gate, and a scope is nothing (no wait, no count), nested or not.
	PSM_CHECK(CG::Scope::Depth() == 0);
	{
		CG::Scope a(nullptr, 22 * MB);
		CG::Scope b(nullptr, 22 * MB, true);
		PSM_CHECK(CG::Scope::Depth() == 2);
	}
	PSM_CHECK(CG::Scope::Depth() == 0);
	setenv("NPS5_PSM_COMPILE_GATE", "0", 1); // the word's off value
	PSM_CHECK(CG::Global(16 * GB) == nullptr);
}

PSM_TEST(nested_scope_on_one_thread_is_free) {
	CG::Gate g(3 * GB);
	{
		CG::Scope outer(&g, 20 * MB); // a pipeline build...
		PSM_CHECK(g.Running() == 1);
		CG::Scope inner(&g, 20 * MB); // ...that makes a linked library: would deadlock if counted
		PSM_CHECK(g.Running() == 1);
	}
	PSM_CHECK(g.Running() == 0 && g.Snapshot().admitted == 1);
}

PSM_TEST_MAIN()
