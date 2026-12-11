// SPDX-License-Identifier: GPL-2.0-only
// keel_cp front over random VALID streams (tests/keel/cp/gen): never fatal, deterministic, and the dirty mask is SOUND:
//  - at every snapshot-taking op, every byte of the three register files that changed since the previous snapshot of the stream
//    belongs to a group whose bit is set in the op's mask (or the mask is all ones);
//  - the byte -> group map, learned from register packets that write one group only, never gives one byte two groups (a write
//    cannot reach into another group's data).
// The differential against Kyty's own front is tests/keel/cp/kyty_front_diff_test.cpp (needs the Kyty headers).
// Usage: cp_front_diff_test [streams] [first seed]   (default 4000 from seed 1; KEEL_CP_FRONT_N overrides the count). Seeds are printed.
#include "../check.h"
#include "front_test_util.h"
#include "gen.h"

#include <cstdlib>
#include <map>
#include <set>
#include <unordered_map>

using namespace Keel::Cp;
using namespace Keel::Cp::ftest;

namespace {

constexpr size_t kCtx = sizeof(Libs::Graphics::HW::Context), kUc = sizeof(Libs::Graphics::HW::UserConfig), kSh = sizeof(Libs::Graphics::HW::Shader);
constexpr size_t kBytes = kCtx + kUc + kSh;

void Capture(const FrontState& s, std::vector<uint8_t>& out) {
	out.resize(kBytes);
	std::memcpy(out.data(), &s.ctx, kCtx);
	std::memcpy(out.data() + kCtx, &s.ucfg, kUc);
	std::memcpy(out.data() + kCtx + kUc, &s.sh, kSh);
}

const char* Where(size_t b, size_t* off) {
	if (b < kCtx) { *off = b; return "ctx"; }
	if (b < kCtx + kUc) { *off = b - kCtx; return "ucfg"; }
	*off = b - kCtx - kUc; return "sh";
}

uint64_t AnswerFor(const Rec& r, bool may_skip) { // the owner's answer to a lockstep op (the same rule the Kyty differential uses)
	switch (r.Kind()) {
		case OpKind::Predication: return may_skip ? (r.h.packet * 2654435761ull >> 7) & 1u : 0u;
		case OpKind::CondExec: return (r.h.packet % 3) != 0;
		case OpKind::Branch: return (r.h.packet & 1) != 0;
		default: return 0; // waits pass
	}
}

struct Totals {
	uint64_t streams = 0, packets = 0, ops = 0, snapshots = 0, byte_checks = 0, conflicts = 0, missing_bits = 0, stuck = 0, nondeterministic = 0;
	std::unordered_map<size_t, uint8_t> byte_group; // learned attribution
	std::set<std::pair<uint8_t, uint8_t>> conflict_pairs;
	uint32_t printed = 0;
};

bool SingleGroup(const uint32_t* p, uint32_t opcode, uint32_t* group) {
	Front::Space sp = opcode == 0x69 ? Front::Space::Cx : opcode == 0x76 ? Front::Space::Sh : Front::Space::Uc;
	const uint32_t body = ((p[0] >> 16) & 0x3fff) + 1; // body words: offset + values
	uint32_t off = p[1];
	if (opcode == 0x7A) off &= 0x0fffffffu; else off &= ~0x70000000u;
	if (body < 2) return false;
	const uint32_t g = RegisterGroup(sp, off);
	if (g == kGroupOther) return false;
	for (uint32_t i = 1; i + 1 < body; i++) if (RegisterGroup(sp, off + i) != g) return false;
	*group = g;
	return true;
}

// Runs one stream. `check` enables the dirty-soundness bookkeeping. Returns the op stream for the determinism comparison.
std::vector<uint64_t> RunStream(uint64_t seed, uint32_t* mem, Totals& t, bool check, std::vector<Rec>* keep) {
	gen::Options o;
	o.seed = seed;
	o.arena_base = reinterpret_cast<uint64_t>(mem);
	if (std::getenv("KEEL_CP_FRONT_CTX") == nullptr) o.families &= ~gen::kFamContext; // TEMP: generator pushes twice (reported to shadow); KEEL_CP_FRONT_CTX=1 re-enables
	const gen::Stream s = gen::Generate(o);
	std::memcpy(mem, s.arena.data(), gen::kArenaDwords * 4);
	// A skipped (predicated) push with its unpredicated pop is a fatal in Kyty too: streams with context-state packets are never skipped.
	bool may_skip = true;
	for (const auto& pk : s.packets) if (((pk.header >> 8) & 0xff) == 0x10 && ((pk.header >> 2) & 0x3f) == 0x1A) may_skip = false;
	VecSink sink;
	HostReader reader;
	Front front(sink, reader, 0);
	Execution e;
	front.BeginStream(e, std::span<const uint32_t>(mem, s.root_dwords));
	std::vector<uint8_t> prev, cur, pre;
	bool have_prev = false;
	if (check) {
		sink.on_emit = [&](const OpHeader& h) {
			if ((h.flags & FlagHasSnapshot) == 0) return;
			Capture(front.State(), cur);
			t.snapshots++;
			if (have_prev && h.dirty != ~0ull) {
				for (size_t b = 0; b < kBytes; b++) {
					if (cur[b] == prev[b]) continue;
					t.byte_checks++;
					auto it = t.byte_group.find(b);
					const bool ok = it != t.byte_group.end() ? ((h.dirty >> it->second) & 1u) != 0 : h.dirty != 0;
					if (!ok) {
						t.missing_bits++;
						if (t.printed++ < 8) { size_t off; const char* w = Where(b, &off); std::printf("seed %llu: byte %s+%zu changed, group %d bit missing (dirty %016llx)\n", (unsigned long long)seed, w, off, it != t.byte_group.end() ? it->second : -1, (unsigned long long)h.dirty); }
					}
				}
			}
			prev = cur; have_prev = true;
		};
	}
	uint32_t guard = 0;
	while (!e.Done()) {
		const uint32_t* where = e.stack.back().commands.data() + e.stack.back().offset_dw;
		const bool at_packet = e.stack.back().offset_dw < e.stack.back().commands.size();
		uint32_t g = 0, opc = at_packet ? (where[0] >> 8) & 0xff : 0;
		const bool learn = check && at_packet && (where[0] >> 30) == 3 && (opc == 0x69 || opc == 0x76 || opc == 0x79 || opc == 0x7A) && (where[0] & 1u) == 0 &&
		                   SingleGroup(where, opc, &g);
		if (learn) Capture(front.State(), pre);
		const size_t ops_before = sink.ops.size();
		if (!front.Step(e)) {
			if (e.exit_requested || sink.ops.size() == ops_before || !IsLockstep(sink.ops.back().Kind()) || ++guard > 1000000) { t.stuck++; break; }
			front.Answer(sink.ops.back().Kind(), AnswerFor(sink.ops.back(), may_skip));
			continue;
		}
		if (learn && !have_prev) { /* attribution works with or without a previous snapshot */ }
		if (learn) {
			Capture(front.State(), cur);
			for (size_t b = 0; b < kBytes; b++) {
				if (cur[b] == pre[b]) continue;
				auto [it, fresh] = t.byte_group.try_emplace(b, static_cast<uint8_t>(g));
				if (!fresh && it->second != g) {
					t.conflicts++;
					if (t.conflict_pairs.insert({it->second, static_cast<uint8_t>(g)}).second && t.printed++ < 8) {
						size_t off; const char* w = Where(b, &off);
						std::printf("seed %llu: byte %s+%zu written by groups %u and %u\n", (unsigned long long)seed, w, off, it->second, g);
					}
				}
			}
		}
	}
	t.streams++; t.packets += e.packets; t.ops += sink.ops.size();
	std::vector<uint64_t> sig;
	for (auto& r : sink.ops) {
		uint64_t h = (static_cast<uint64_t>(r.h.kind) << 56) ^ (r.h.packet << 20) ^ r.h.dirty ^ (r.h.flags << 8);
		for (uint8_t b : r.payload) h = h * 1099511628211ull ^ b;
		for (uint8_t b : r.data) h = h * 1099511628211ull ^ b;
		sig.push_back(h);
	}
	if (keep) *keep = std::move(sink.ops);
	return sig;
}

} // namespace

int main(int argc, char** argv) {
	uint64_t n = 4000, first = 1;
	if (const char* env = std::getenv("KEEL_CP_FRONT_N")) n = std::strtoull(env, nullptr, 10);
	if (argc > 1) n = std::strtoull(argv[1], nullptr, 10);
	if (argc > 2) first = std::strtoull(argv[2], nullptr, 10);
	std::printf("cp_front_diff_test: seeds %llu..%llu\n", (unsigned long long)first, (unsigned long long)(first + n - 1));
	auto* mem = static_cast<uint32_t*>(std::aligned_alloc(4096, gen::kArenaDwords * 4));
	Totals t;
	for (uint64_t seed = first; seed < first + n; seed++) {
		const auto a = RunStream(seed, mem, t, true, nullptr);
		if (seed < first + 200) { Totals scratch; const auto b = RunStream(seed, mem, scratch, false, nullptr); if (a != b) { t.nondeterministic++; std::printf("seed %llu: second run differs\n", (unsigned long long)seed); } }
	}
	std::printf("streams %llu packets %llu ops %llu snapshots %llu byte-checks %llu mapped-bytes %zu\n", (unsigned long long)t.streams,
	            (unsigned long long)t.packets, (unsigned long long)t.ops, (unsigned long long)t.snapshots, (unsigned long long)t.byte_checks, t.byte_group.size());
	CHECK(t.streams == n);
	CHECK_EQ(t.stuck, 0u);
	CHECK_EQ(t.nondeterministic, 0u);
	CHECK_EQ(t.conflicts, 0u);
	CHECK_EQ(t.missing_bits, 0u);
	CHECK(t.snapshots > n);
	std::free(mem);
	return Finish("cp_front_diff_test");
}
