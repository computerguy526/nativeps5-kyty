// SPDX-License-Identifier: GPL-2.0-only
// Owner: part shadow. Canonical tuples, comparator, dirty soundness, text format.
#include "../check.h"
#include "keel/cp/shadow.h"
#include "keel/cp/shadow_watch.h"
#include <cstring>
using namespace Keel::Cp;
using namespace Keel::Cp::shadow;

struct Log { int match = 0, miss = 0; std::string last; };
static void Rep(void* c, bool m, const std::string& d) { auto* l = static_cast<Log*>(c); if (m) l->match++; else { l->miss++; l->last = d; } }

int main() {
	DrawIndexOp d{}; d.index_addr = 0x1000; d.index_count = 3; d.instance_count = 1;
	const Tuple base = MakeTuple(OpKind::DrawIndex, 12, &d, sizeof d, nullptr, 0);
	CHECK(Compare(base, base).Equal());
	// a one-field change is caught and named, for every field of every kind that has fields
	{
		DrawIndexOp e = d; e.index_count = 4;
		const Diff x = Compare(base, MakeTuple(OpKind::DrawIndex, 12, &e, sizeof e, nullptr, 0));
		CHECK(x.where == Diff::Where::Field && std::strcmp(x.field, "index_count") == 0 && x.a == 3 && x.b == 4);
	}
	{ // flip each payload byte of each kind: always a Field diff, the named field covers it
		const OpKind kinds[] = {OpKind::DrawIndex, OpKind::DrawAuto, OpKind::DrawIndirect, OpKind::DispatchDirect, OpKind::DispatchIndirect, OpKind::EndOfPipe, OpKind::ReleaseMem, OpKind::EventWrite, OpKind::WriteData, OpKind::ReferenceClock, OpKind::DmaData, OpKind::LodStats, OpKind::Flip, OpKind::WaitRegMem, OpKind::WaitFlipDone, OpKind::DumpConstRam, OpKind::Predication, OpKind::CondExec, OpKind::Branch, OpKind::ReadCheck, OpKind::BundleCompact};
		for (OpKind k : kinds) {
			uint8_t zero[kMaxPayload] = {}; const uint32_t ps = PayloadSize(k);
			const Tuple a = MakeTuple(k, 1, zero, ps, nullptr, 0);
			uint32_t n = 0; const FieldInfo* f = Fields(k, &n); CHECK(n > 0);
			uint32_t covered = 0; for (uint32_t i = 0; i < n; i++) covered += f[i].size;
			CHECK(covered >= ps - 8); // every kind's fields cover its payload (up to the trailing reserved word)
			for (uint32_t i = 0; i < ps; i++) {
				uint8_t p2[kMaxPayload] = {}; p2[i] = 1;
				const Diff x = Compare(a, MakeTuple(k, 1, p2, ps, nullptr, 0));
				CHECK(x.where == Diff::Where::Field);
			}
		}
	}
	CHECK(Compare(base, MakeTuple(OpKind::DrawAuto, 12, &d, sizeof d, nullptr, 0)).where == Diff::Where::Kind);
	CHECK(Compare(base, MakeTuple(OpKind::DrawIndex, 13, &d, sizeof d, nullptr, 0)).where == Diff::Where::Packet);
	CHECK(Compare(base, MakeTuple(OpKind::DrawIndex, 12, &d, sizeof d, nullptr, 0, FlagInheritInstances)).where == Diff::Where::Flags);
	CHECK(Compare(base, MakeTuple(OpKind::DrawIndex, 12, &d, sizeof d, nullptr, 0, FlagHasSnapshot | FlagAdvanceEpoch)).Equal()); // transport flags ignored
	{ const uint32_t w1[2] = {1, 2}, w2[2] = {1, 3}; WriteDataOp wd{}; wd.dw_num = 2;
		Tuple a = MakeTuple(OpKind::WriteData, 1, &wd, sizeof wd, w1, 8), b = MakeTuple(OpKind::WriteData, 1, &wd, sizeof wd, w2, 8), c = MakeTuple(OpKind::WriteData, 1, &wd, sizeof wd, w1, 4);
		CHECK(Compare(a, b).where == Diff::Where::DataHash); CHECK(Compare(a, c).where == Diff::Where::DataSize); CHECK(Compare(a, a).Equal()); }
	// padding / transport fields of the Keel header are not part of the tuple
	{ OpHeader h1{}, h2{}; h1.kind = h2.kind = OpKind::DrawIndex; h1.packet = h2.packet = 5; h1.sequence = 1; h2.sequence = 99; h1.snapshot = 3; h2.snapshot = 8; h1.queue = 0; h2.queue = 4; h1.dirty = 1; h2.dirty = 2;
		OpView v1{&h1, reinterpret_cast<const uint8_t*>(&d), nullptr}, v2{&h2, reinterpret_cast<const uint8_t*>(&d), nullptr};
		CHECK(Compare(MakeTuple(v1), MakeTuple(v2)).Equal()); }
	// comparator: counts, first mismatch detail, stream goes quiet after a mismatch, next stream is followed again
	{
		Log log; Comparator c(Rep, &log);
		c.BeginStream(1);
		CHECK(c.Op(base, base));
		DrawIndexOp e = d; e.index_count = 9; const Tuple bad = MakeTuple(OpKind::DrawIndex, 13, &e, sizeof e, nullptr, 0);
		CHECK(!c.Op(MakeTuple(OpKind::DrawIndex, 13, &d, sizeof d, nullptr, 0), bad));
		CHECK(log.miss == 1 && log.last.find("index_count") != std::string::npos && log.last.find("stream 1 op 1") != std::string::npos);
		CHECK(c.Op(base, bad)); // ignored: out of step
		CHECK(c.Stopped()); CHECK_EQ(log.miss, 1);
		c.BeginStream(2); CHECK(!c.Stopped()); CHECK(c.Op(base, base));
		CHECK_EQ(c.Totals().ops, 3u); CHECK_EQ(c.Totals().op_mismatches, 1u); CHECK_EQ(c.Totals().streams, 2u); CHECK(c.AnyMismatch());
		c.ReadDivergence(); CHECK_EQ(c.Totals().read_divergences, 1u); CHECK_EQ(c.Totals().Mismatches(), 1u);
		c.BeginStream(3); c.End(true, false); CHECK_EQ(log.miss, 2);
	}
	// regs: equal, different, dirty soundness (coarse)
	{
		Log log; Comparator c(Rep, &log); c.BeginStream(1);
		RegsDigest a{123, 400}, b{124, 400};
		CHECK(c.Regs(1, a, a, ~0ull)); CHECK(c.Regs(2, a, a, 0)); // unchanged, dirty 0: sound
		CHECK(!c.Regs(3, b, b, 0)); CHECK_EQ(c.Totals().dirty_unsound, 1u); // changed with dirty 0: unsound
		CHECK(c.Regs(4, b, b, 0)); // unchanged again
		CHECK(!c.Regs(5, a, b, ~0ull)); CHECK_EQ(c.Totals().regs_mismatches, 1u);
		CHECK(DirtyCoarseSound(0, a, a) && !DirtyCoarseSound(0, a, b) && DirtyCoarseSound(1, a, b));
	}
	{ const uint64_t p[4] = {1, 2, 3, 4}, q[4] = {1, 9, 3, 7};
		CHECK_EQ(UnsoundGroups(0b0010, p, q, 4), 0b1000ull); CHECK_EQ(UnsoundGroups(0b1010, p, q, 4), 0ull); CHECK_EQ(UnsoundGroups(0, p, p, 4), 0ull); }
	// mix is order sensitive and value sensitive
	CHECK(Mix(Mix(0, 1), 2) != Mix(Mix(0, 2), 1)); CHECK(Mix(0, 1) != Mix(0, 2));
	// text format round trip + stream compare
	{
		std::vector<Item> s1, s2;
		const uint32_t w[3] = {7, 8, 9}; WriteDataOp wd{}; wd.dst = 0x5000; wd.dw_num = 3;
		Item a; a.op = MakeTuple(OpKind::WriteData, 2, &wd, sizeof wd, w, 12); a.packet = 2; s1.push_back(a);
		Item r; r.is_regs = true; r.packet = 3; r.regs = {0xabcdef, 77}; s1.push_back(r);
		Item b; b.op = base; b.packet = 12; s1.push_back(b);
		for (const Item& it : s1) { Item back; const std::string line = it.is_regs ? FormatRegs(it.packet, it.regs) : FormatOp(it.op); CHECK(ParseLine(line, &back));
			CHECK(back.is_regs == it.is_regs); if (it.is_regs) CHECK(back.regs == it.regs && back.packet == it.packet); else CHECK(Compare(back.op, it.op).Equal()); s2.push_back(back); }
		CHECK(CompareStreams(s1, s2).equal);
		s2[2].op.payload[8] ^= 1; // index_count
		const FirstDiff fd = CompareStreams(s1, s2); CHECK(!fd.equal && fd.index == 2 && fd.text.find("index_count") != std::string::npos);
		s2[2] = s1[2]; s2.pop_back(); CHECK(!CompareStreams(s1, s2).equal);
		Item junk; CHECK(!ParseLine("op Nope pkt=1 psize=0 payload=- dsize=0 dhash=0", &junk)); CHECK(!ParseLine("garbage", &junk));
	}
	// shadow off = zero cost: a null Report is legal and nothing allocates for equal ops (counters only)
	{ Comparator c(nullptr, nullptr); c.BeginStream(1); CHECK(c.Op(base, base)); CHECK_EQ(c.Totals().ops, 1u); }
	// watcher rules (shadow_watch.h): a live game's count never stands still, so the tally must go out on a timer
	{
		Watch w(WatchRule{10, 0, 50000});
		CHECK(!w.Tick(0).line); CHECK(!w.Tick(0).line);              // nothing compared yet: no line
		Watch::Act a = w.Tick(5); CHECK(a.line && !a.stop);           // the first compared items: a line at once
		int lines = 0; uint64_t n = 5;
		for (int s = 0; s < 60; s++) { n += 100; a = w.Tick(n); CHECK(!a.stop); lines += a.line ? 1 : 0; } // a rendering game, 60 s
		CHECK_EQ(lines, 6);                                           // one line per 10 s
		lines = 0; for (int s = 0; s < 60; s++) lines += w.Tick(n).line ? 1 : 0;
		CHECK(lines <= 1);                                            // idle: at most the line that reports the last count
		lines = 0; for (int s = 0; s < 30; s++) lines += w.Tick(n).line ? 1 : 0;
		CHECK_EQ(lines, 0);                                           // ... and then silence
		a = w.Tick(n + 1); CHECK(a.line);                             // it moves again after a long pause: a line
	}
	{ // the last count always reaches a line: stop feeding right after a line, the remainder is printed one period later
		Watch w(WatchRule{10, 0, 50000}); CHECK(w.Tick(1).line); CHECK(!w.Tick(7).line);
		int lines = 0, at = -1; for (int s = 0; s < 12; s++) if (w.Tick(7).line) { lines++; at = s; }
		CHECK_EQ(lines, 1); CHECK(at <= 9);
	}
	{ // smoke stop as before: min items reached and the count still for the idle time; never while it moves
		Watch w(WatchRule{10, 3, 100}); uint64_t n = 0; bool stopped = false;
		for (int s = 0; s < 50; s++) { n += 10; stopped = stopped || w.Tick(n).stop; }
		CHECK(!stopped); CHECK(n >= 100);                             // moving count: no stop (the live-game case)
		CHECK(!w.Tick(n).stop); CHECK(!w.Tick(n).stop); CHECK(w.Tick(n).stop); // still for 3 s
		Watch few(WatchRule{10, 3, 100}); (void)few.Tick(50); bool s2 = false; for (int s = 0; s < 20; s++) s2 = s2 || few.Tick(50).stop;
		CHECK(!s2);                                                   // below the minimum: no stop
		Watch off(WatchRule{0, 0, 0}); bool any = false; for (uint64_t i = 1; i < 40; i++) { const auto x = off.Tick(i * 3); any = any || x.line || x.stop; }
		CHECK(!any);                                                  // both rules off: nothing
		Watch only(WatchRule{0, 2, 1}); (void)only.Tick(9); CHECK(!only.Tick(9).line); CHECK(only.Tick(9).stop); // smoke without lines
	}
	return Finish("cp_shadow_test");
}
