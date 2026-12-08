// nps5 ryhitch2: KYTY_UNMAP_HOST_READBACK (renderer/cache/unmapHostReadback.h): mode parse, the part classes, the
// unmap decision (golden table against an independent spec over every fact combination), and a GPU timeline model
// (writers with ticks, a stale known tick, address-writing shaders without marks, unbacked ranges) in which every
// precise action must leave the backing exactly as the full drain does. Mutants of the rules must be caught.
// Synthetic data only, no GPU.
#include "graphics/host_gpu/renderer/cache/unmapHostReadback.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace Libs::Graphics::UnmapHostReadback;

static int g_failures = 0;
static int g_checks   = 0;

static void Check(bool ok, const char* what) {
	g_checks++;
	if (!ok) {
		std::printf("FAIL: %s\n", what);
		g_failures++;
	}
}

static void TestParse() {
	Check(ParseMode(nullptr) == Mode::Off && ParseMode("") == Mode::Off && ParseMode("0") == Mode::Off &&
	          ParseMode("on") == Mode::Off && ParseMode("4") == Mode::Off && ParseMode("12") == Mode::Off &&
	          ParseMode("Verify") == Mode::Off && ParseMode("counts") == Mode::Off,
	      "parse: default off, unknown values off");
	Check(ParseMode("1") == Mode::Complete && ParseMode("2") == Mode::WaitWriter && ParseMode("3") == Mode::Drop &&
	          ParseMode("count") == Mode::Count && ParseMode("verify") == Mode::Verify,
	      "parse: 1 2 3 count verify");
	for (const char* v: {"0", "1", "2", "3", "count", "verify", "x"}) {
		Check(FromLive(ParseLive(v)) == ParseMode(v), "live: parse round trip");
	}
	Check(FromLive(-1) == Mode::Off && FromLive(6) == Mode::Off && FromLive(99) == Mode::Off, "live: out of range off");
	Check(std::strcmp(ModeName(ParseMode("verify")), "verify") == 0 && std::strcmp(ModeName(Mode::Drop), "3") == 0,
	      "mode names");
}

static PartFacts Ready() {
	PartFacts p;
	p.gpu_owned = true;
	p.has_dirty = true;
	p.newest    = 90;
	p.known     = 95;
	p.current   = 100;
	return p;
}

static void TestClassify() {
	auto p = Ready();
	Check(Classify(p) == Class::Complete, "writer done -> complete");
	p.newest = p.known;
	Check(Classify(p) == Class::Complete, "newest == known -> complete");
	p.newest = 96;
	Check(Classify(p) == Class::Queued, "known < newest < current -> queued");
	p.newest = 99;
	Check(Classify(p) == Class::Queued, "newest == current - 1 -> queued");
	p.newest = 100;
	Check(Classify(p) == Class::Current, "newest == current -> current");
	p.newest = 101;
	Check(Classify(p) == Class::Current, "newest past current -> current");
	p = Ready();
	p.has_dirty = false;
	Check(Classify(p) == Class::NoDirty, "GPU-owned without exact bytes -> nodirty");
	p.gpu_image = true;
	Check(Classify(p) == Class::Image, "image before nodirty");
	p.pending = true;
	Check(Classify(p) == Class::Pending, "pending before image");
	p.unbounded_pending = true;
	Check(Classify(p) == Class::Unbounded, "unbounded before pending");
	p.aligned = false;
	Check(Classify(p) == Class::Unaligned, "unaligned before unbounded");
	p.gpu_owned = false;
	Check(Classify(p) == Class::Clean, "no GPU-owned page -> clean, whatever else");
	p = Ready();
	p.newest = 200;
	p.unbounded_pending = true;
	Check(Classify(p) == Class::Unbounded, "unbounded wins over current");
	// Worst.
	Check(Worst(Class::Complete, Class::Queued) == Class::Queued && Worst(Class::Current, Class::Clean) == Class::Current &&
	          Worst(Class::Image, Class::NoDirty) == Class::NoDirty && Worst(Class::Clean, Class::Clean) == Class::Clean,
	      "worst = later in the enum");
}

// Independent spec of Decide (written as a table of rules, not by calling the header).
struct Spec {
	Action would, taken;
	bool   verify, eligible;
};
static Spec SpecDecide(Mode mode, const Facts& f) {
	if (mode == Mode::Off) return {Action::FullDrain, Action::FullDrain, false, false};
	const bool guards = f.active && f.valid && f.gpu_thread && f.dirty;
	const bool other  = f.image || f.publication || f.label || f.unchecked;
	if (!guards || other) return {Action::FullDrain, Action::FullDrain, false, false};
	const auto level = (mode == Mode::Count || mode == Mode::Verify) ? 3 : static_cast<int>(mode);
	Action     a     = Action::FullDrain;
	const bool c_cl  = f.worst == Class::Clean || f.worst == Class::Complete;
	const bool c_q   = f.worst == Class::Queued;
	const bool c_cu  = f.worst == Class::Current || f.worst == Class::Unbounded;
	const bool drop  = level == 3 && f.unbacked && f.skip_invalid;
	if ((c_cl || c_q || c_cu) && drop) {
		a = Action::Drop;
	} else if (c_cl) {
		a = Action::HostCopy;
	} else if (c_q && level >= 2) {
		a = Action::WaitThenCopy;
	}
	if (mode == Mode::Count || mode == Mode::Verify) return {a, Action::FullDrain, mode == Mode::Verify, true};
	return {a, a, false, true};
}

static void TestGolden() {
	uint64_t combos = 0, mismatches = 0, eligible = 0;
	uint64_t taken[5] {};
	for (int m = 0; m <= 5; m++) {
		for (uint32_t bits = 0; bits < (1u << 10); bits++) {
			for (int c = 0; c < static_cast<int>(Class::Count); c++) {
				Facts f;
				f.active       = (bits & 1) != 0;
				f.valid        = (bits & 2) != 0;
				f.gpu_thread   = (bits & 4) != 0;
				f.dirty        = (bits & 8) != 0;
				f.image        = (bits & 16) != 0;
				f.publication  = (bits & 32) != 0;
				f.label        = (bits & 64) != 0;
				f.unchecked    = (bits & 128) != 0;
				f.unbacked     = (bits & 256) != 0;
				f.skip_invalid = (bits & 512) != 0;
				f.worst        = static_cast<Class>(c);
				const auto mode = static_cast<Mode>(m);
				const auto d    = Decide(mode, f);
				const auto s    = SpecDecide(mode, f);
				combos++;
				if (d.would != s.would || d.taken != s.taken || d.verify != s.verify || d.eligible != s.eligible) {
					if (mismatches++ < 8) {
						std::printf("  golden mismatch mode %d bits %x class %s: would %s/%s taken %s/%s\n", m, bits,
						            ClassName(f.worst), ActionName(d.would), ActionName(s.would), ActionName(d.taken),
						            ActionName(s.taken));
					}
				}
				eligible += d.eligible ? 1 : 0;
				taken[static_cast<int>(d.taken)]++;
			}
		}
	}
	Check(mismatches == 0, "golden: Decide equals the spec over 6 modes x 1024 fact sets x 9 classes");
	Check(combos == 6u * 1024u * 9u && eligible > 0 && taken[1] > 0 && taken[2] > 0 && taken[3] > 0,
	      "golden: every action is reached");
	// Spot checks of the rules that matter most.
	Facts f;
	f.active = f.valid = f.gpu_thread = f.dirty = true;
	f.worst                                     = Class::Current;
	Check(Decide(Mode::WaitWriter, f).taken == Action::FullDrain, "current writer: never waited for (mode 2)");
	f.unbacked = true;
	Check(Decide(Mode::WaitWriter, f).taken == Action::FullDrain, "unbacked current, mode 2: drain");
	Check(Decide(Mode::Drop, f).taken == Action::FullDrain, "unbacked current, mode 3 without SKIP_INVALID: drain");
	f.skip_invalid = true;
	Check(Decide(Mode::Drop, f).taken == Action::Drop, "unbacked current, mode 3 + SKIP_INVALID: drop");
	f.unbacked = false;
	Check(Decide(Mode::Drop, f).taken == Action::FullDrain, "backed current, mode 3: drain");
	f.worst = Class::Queued;
	Check(Decide(Mode::Complete, f).taken == Action::FullDrain, "queued, mode 1: drain");
	Check(Decide(Mode::WaitWriter, f).taken == Action::WaitThenCopy, "queued, mode 2: wait for the writer");
	Check(Decide(Mode::Count, f).taken == Action::FullDrain && Decide(Mode::Count, f).would == Action::WaitThenCopy,
	      "count: drain, would wait");
	Check(Decide(Mode::Verify, f).verify && Decide(Mode::Verify, f).taken == Action::FullDrain, "verify: drain + check");
	for (auto c: {Class::Unaligned, Class::Pending, Class::Image, Class::NoDirty}) {
		f.worst    = c;
		f.unbacked = true;
		Check(Decide(Mode::Drop, f).taken == Action::FullDrain, "unaligned / pending / image / nodirty: always drain");
	}
	f.worst = Class::Complete;
	f.image = true;
	Check(Decide(Mode::Drop, f).taken == Action::FullDrain && !Decide(Mode::Drop, f).eligible,
	      "GPU-modified image over the range: drain, not eligible");
}

// ---- GPU timeline model ----------------------------------------------------------------------------------------
// Parts of 32 bytes. Writers carry a tick; ticks <= done have run on the GPU; the recording's tick is `current`
// (never runs before a submit); `known` <= done is the renderer's (possibly stale) view. Marked writers make their
// bytes GPU-dirty with their tick (the write tick map keeps the max); address-writing ("unbounded") writers write
// without marks. The full drain submits and completes everything, then publishes the dirty bytes into the backing
// (or drops them when the range is unbacked: SKIP_INVALID, else the session exits).
namespace Model {
constexpr int PartBytes = 32;
struct Writer {
	uint64_t tick;
	int      part, begin, end;
	uint8_t  value;
	bool     unbounded;
};
struct World {
	int                                    parts = 1;
	std::vector<std::vector<uint8_t>>      initial;   // buffer contents before any writer in the list
	std::vector<std::vector<uint8_t>>      backing;   // guest backing
	std::vector<std::vector<uint64_t>>     mark_tick; // 0 = not GPU-dirty; else max write tick (>= 1)
	std::vector<Writer>                    writers;
	uint64_t                               done = 0, known = 0, current = 0;
	bool                                   backed = true, skip_invalid = true;
};
enum class Mutant { None, MinTick, IgnoreUnbounded, CurrentAsQueued, DropWhenBacked, DropWithoutSkip, WorstIsMin };

static std::vector<std::vector<uint8_t>> Contents(const World& w, uint64_t up_to) {
	auto c = w.initial;
	for (const auto& wr: w.writers) {
		if (wr.tick <= up_to) {
			for (int i = wr.begin; i < wr.end; i++) c[wr.part][i] = wr.value;
		}
	}
	return c;
}

static World Random(std::mt19937& rng) {
	World w;
	w.parts   = 1 + static_cast<int>(rng() % 3);
	w.current = 20 + rng() % 20;
	w.done    = rng() % w.current; // < current
	w.known   = w.done - std::min<uint64_t>(w.done, rng() % 4);
	w.backed  = (rng() % 3) != 0;
	w.skip_invalid = (rng() % 5) != 0;
	w.initial.assign(w.parts, std::vector<uint8_t>(PartBytes));
	w.backing.assign(w.parts, std::vector<uint8_t>(PartBytes));
	w.mark_tick.assign(w.parts, std::vector<uint64_t>(PartBytes, 0));
	for (int p = 0; p < w.parts; p++) {
		for (int i = 0; i < PartBytes; i++) {
			w.initial[p][i] = static_cast<uint8_t>(rng());
			w.backing[p][i] = static_cast<uint8_t>(rng());
		}
		// Some parts are clean (no GPU-dirty byte), the rest get writers.
		if (rng() % 5 == 0) continue;
		const int n = 1 + static_cast<int>(rng() % 4);
		for (int k = 0; k < n; k++) {
			Writer wr;
			wr.tick      = 1 + rng() % w.current; // 1..current
			wr.part      = p;
			wr.begin     = static_cast<int>(rng() % PartBytes);
			wr.end       = std::min(PartBytes, wr.begin + 1 + static_cast<int>(rng() % 12));
			wr.value     = static_cast<uint8_t>(rng() | 1u);
			wr.unbounded = rng() % 7 == 0;
			w.writers.push_back(wr);
			if (!wr.unbounded) {
				for (int i = wr.begin; i < wr.end; i++) w.mark_tick[p][i] = std::max(w.mark_tick[p][i], wr.tick);
			}
		}
	}
	return w;
}

// What the gather sees (with mutants of the facts).
static Facts Gather(const World& w, Mutant m, std::vector<PartFacts>& parts) {
	Facts f;
	f.active = f.valid = f.gpu_thread = true;
	f.skip_invalid = w.skip_invalid;
	uint64_t unb   = 0;
	for (const auto& wr: w.writers) {
		if (wr.unbounded) unb = std::max(unb, wr.tick);
	}
	bool any_dirty = false;
	f.worst        = Class::Clean;
	bool first     = true;
	for (int p = 0; p < w.parts; p++) {
		PartFacts pf;
		uint64_t  newest = 0, oldest = UINT64_MAX;
		for (int i = 0; i < PartBytes; i++) {
			if (w.mark_tick[p][i] != 0) {
				pf.gpu_owned = true;
				newest       = std::max(newest, w.mark_tick[p][i]);
				oldest       = std::min(oldest, w.mark_tick[p][i]);
			}
		}
		pf.has_dirty         = pf.gpu_owned;
		pf.newest            = m == Mutant::MinTick && pf.gpu_owned ? oldest : newest;
		pf.known             = w.known;
		pf.current           = w.current;
		pf.unbounded_pending = m == Mutant::IgnoreUnbounded ? false : unb > w.done;
		any_dirty |= pf.gpu_owned;
		parts.push_back(pf);
		const auto c = Classify(pf);
		if (m == Mutant::WorstIsMin && pf.gpu_owned) {
			f.worst = first ? c : (static_cast<uint8_t>(c) < static_cast<uint8_t>(f.worst) ? c : f.worst);
			first   = false;
		} else if (m != Mutant::WorstIsMin) {
			f.worst = Worst(f.worst, c);
		}
	}
	f.dirty    = any_dirty;
	f.unbacked = any_dirty && !w.backed;
	if (m == Mutant::DropWhenBacked || m == Mutant::DropWithoutSkip) {
		// handled in the decision
	}
	return f;
}

struct Outcome {
	bool exited = false, hung = false;
	std::vector<std::vector<uint8_t>> backing;
};

static Outcome Drain(const World& w) {
	Outcome o;
	o.backing        = w.backing;
	const auto final = Contents(w, w.current); // submit + complete everything
	bool       any   = false;
	for (int p = 0; p < w.parts; p++) {
		for (int i = 0; i < PartBytes; i++) {
			if (w.mark_tick[p][i] == 0) continue;
			any = true;
			if (w.backed) o.backing[p][i] = final[p][i];
		}
	}
	if (any && !w.backed && !w.skip_invalid) o.exited = true;
	return o;
}

static Outcome Precise(const World& w, Action a, const std::vector<PartFacts>& parts) {
	Outcome o;
	o.backing = w.backing;
	if (a == Action::FullDrain) return Drain(w);
	if (a == Action::Drop) return o; // marks dropped, nothing written
	uint64_t up_to = w.done;
	if (a == Action::WaitThenCopy) {
		for (const auto& pf: parts) {
			if (!pf.gpu_owned) continue;
			if (pf.newest >= w.current) {
				o.hung = true; // a wait for the unsubmitted recording never returns
				return o;
			}
			up_to = std::max(up_to, pf.newest);
		}
	}
	const auto now = Contents(w, up_to);
	bool       any = false;
	for (int p = 0; p < w.parts; p++) {
		for (int i = 0; i < PartBytes; i++) {
			if (w.mark_tick[p][i] == 0) continue;
			any = true;
			if (w.backed) o.backing[p][i] = now[p][i];
		}
	}
	if (any && !w.backed && !w.skip_invalid) o.exited = true;
	return o;
}

struct Result {
	uint64_t scenarios = 0, violations = 0, taken[5] {};
};

static Result Run(Mode mode, Mutant m, uint32_t seeds, uint32_t seed0) {
	Result r;
	for (uint32_t s = 0; s < seeds; s++) {
		std::mt19937           rng(seed0 + s);
		const auto             w = Random(rng);
		std::vector<PartFacts> parts;
		const auto             f = Gather(w, m, parts);
		auto                   d = Decide(mode, f);
		if (m == Mutant::CurrentAsQueued && f.worst == Class::Current && mode >= Mode::WaitWriter &&
		    d.taken == Action::FullDrain) {
			d.taken = Action::WaitThenCopy;
		}
		if (m == Mutant::DropWhenBacked && mode == Mode::Drop && f.dirty && !f.unbacked && f.skip_invalid &&
		    (f.worst == Class::Current || f.worst == Class::Queued || f.worst == Class::Complete)) {
			d.taken = Action::Drop;
		}
		if (m == Mutant::DropWithoutSkip && mode == Mode::Drop && f.dirty && f.unbacked && !f.skip_invalid &&
		    f.worst <= Class::Unbounded) {
			d.taken = Action::Drop;
		}
		r.scenarios++;
		r.taken[static_cast<int>(d.taken)]++;
		const auto truth = Drain(w);
		const auto got   = Precise(w, d.taken, parts);
		if (got.hung || got.exited != truth.exited || (!truth.exited && got.backing != truth.backing)) {
			r.violations++;
		}
	}
	return r;
}
} // namespace Model

static void TestModel() {
	using Model::Mutant;
	for (auto mode: {Mode::Complete, Mode::WaitWriter, Mode::Drop}) {
		const auto r = Model::Run(mode, Mutant::None, 4000, 1000);
		char       what[160];
		std::snprintf(what, sizeof(what),
		              "model mode %s: 0 differences to the drain over %llu scenarios (drain %llu copy %llu wait %llu "
		              "drop %llu)",
		              ModeName(mode), static_cast<unsigned long long>(r.scenarios),
		              static_cast<unsigned long long>(r.taken[0]), static_cast<unsigned long long>(r.taken[1]),
		              static_cast<unsigned long long>(r.taken[2]), static_cast<unsigned long long>(r.taken[3]));
		Check(r.violations == 0, what);
		std::printf("  %s\n", what);
		Check(r.taken[1] > 100, "model: host copies happen");
		if (mode != Mode::Complete) Check(r.taken[2] > 100, "model: writer waits happen (modes 2, 3)");
		if (mode == Mode::Drop) Check(r.taken[3] > 100, "model: drops happen (mode 3)");
		if (mode == Mode::Complete) Check(r.taken[2] == 0 && r.taken[3] == 0, "model: mode 1 never waits or drops");
	}
	// Mutants of the rules: each must make the model differ from the drain.
	struct M {
		Mutant      m;
		Mode        mode;
		const char* name;
	} mutants[] = {
	    {Mutant::MinTick, Mode::WaitWriter, "oldest instead of newest write tick"},
	    {Mutant::IgnoreUnbounded, Mode::Complete, "address-writing shader ignored"},
	    {Mutant::CurrentAsQueued, Mode::WaitWriter, "current writer waited for like a queued one"},
	    {Mutant::DropWhenBacked, Mode::Drop, "drop with a backing"},
	    {Mutant::DropWithoutSkip, Mode::Drop, "drop without KYTY_SKIP_INVALID"},
	    {Mutant::WorstIsMin, Mode::WaitWriter, "mildest part instead of the worst"},
	};
	for (const auto& mu: mutants) {
		const auto r = Model::Run(mu.mode, mu.m, 4000, 1000);
		char       what[160];
		std::snprintf(what, sizeof(what), "mutant caught: %s (%llu differences)", mu.name,
		              static_cast<unsigned long long>(r.violations));
		Check(r.violations > 0, what);
		std::printf("  %s\n", what);
	}
}

static void TestCountsAndLine() {
	Counts a, b;
	a.unmaps = 3;
	a.by_class[static_cast<int>(Class::Queued)] = 2;
	a.taken[static_cast<int>(Action::WaitThenCopy)] = 2;
	a.wait_ns = 1500000;
	a.copied_bytes = 2048;
	b.unmaps = 1;
	b.refused = 4;
	b.by_class[static_cast<int>(Class::Queued)] = 1;
	b.verify_miss_bytes = 7;
	Add(a, b);
	Check(a.unmaps == 4 && a.refused == 4 && a.by_class[2] == 3 && a.verify_miss_bytes == 7, "Add sums");
	char line[1024];
	const int n = FormatLine(line, sizeof(line), "10s", Mode::WaitWriter, a);
	const std::string s(line);
	Check(n > 0 && static_cast<size_t>(n) < sizeof(line), "line fits");
	Check(s.rfind("UnmapHostReadback 10s: mode 2 | unmaps 4 refused 4 | clean 0 complete 0 queued 3", 0) == 0,
	      "line head");
	Check(s.find("wait 2 (1.5 ms)") != std::string::npos && s.find("KiB copied 2.0") != std::string::npos &&
	          s.find("miss 7 B") != std::string::npos,
	      "line fields");
}

int main() {
	TestParse();
	TestClassify();
	TestGolden();
	TestModel();
	TestCountsAndLine();
	std::printf("unmap_host_readback_tests: %d checks, %d failures\n", g_checks, g_failures);
	return g_failures == 0 ? 0 : 1;
}
