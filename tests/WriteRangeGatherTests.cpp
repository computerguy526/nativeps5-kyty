// KYTY_WRITE_RANGE_GATHER: the per-invocation evaluation of gather descriptions
// (renderer/pipeline/writeRangeGather.h) on hand-built tapes, synthetic data only, no GPU.
//
// The model kernel is a sparse-update scatter: invocation `lane` = workgroup.x * 64 + local.x
// stores, when lane < count (a flattened SRT dword), the 32-byte payload of source record `lane`
// (stride 48) at destination record src[lane].index (dword +32), as two 16-byte stores. The whole
// destination binding is writable; only the indexed records are written.
#include "graphics/host_gpu/renderer/pipeline/writeRangeGather.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace Libs::Graphics::WriteRangeGather;
using Libs::Graphics::ShaderRecompiler::IR::BufferWriteRange;
using Libs::Graphics::ShaderRecompiler::IR::WriteRangeAccess;
using Libs::Graphics::ShaderRecompiler::IR::WriteRangeProgram;
using SpanList = std::vector<std::pair<uint64_t, uint64_t>>;

int g_checks   = 0;
int g_failures = 0;

void Check(bool condition, const std::string& what) {
	g_checks++;
	if (!condition) {
		g_failures++;
		std::printf("FAIL: %s\n", what.c_str());
	}
}

constexpr uint32_t kSrcStride  = 48;
constexpr uint32_t kDstStride  = 32;
constexpr uint64_t kDstSize    = 0x20000; // 4096 records
constexpr uint64_t kSrcRecords = 512;

struct Tape {
	WriteRangeProgram program;
	uint32_t          Add(Node node) {
		program.nodes.push_back(node);
		return static_cast<uint32_t>(program.nodes.size() - 1u);
	}
	uint32_t Const(uint32_t v) { return Add({.op = Op::Range, .lo = v, .hi = v}); }
	uint32_t Full() { return Add({.op = Op::Range, .lo = 0, .hi = UINT32_MAX}); }
	uint32_t Bin(Op op, uint32_t a, uint32_t b) { return Add({.op = op, .a = a, .b = b}); }
};

struct ScatterOptions {
	bool     predicate      = true;  // the store has the lane < count EXEC predicate
	bool     store_always   = false; // ...but the store's own predicate is 1 (only the load's)
	bool     load_select    = true;  // the index load is predicated (Select(pred, load, 0))
	bool     local_index    = false; // the lane uses LocalIndex instead of LocalId.x
	bool     duplicate_lane = false; // a second LocalId(0) node in the payload path
	uint32_t store_offset   = 0;     // extra immediate of both stores
	uint32_t extent         = 16;
};

// The scatter tape: buffer 0 (source) loaded, buffer 1 (destination) written.
WriteRangeProgram Scatter(const ScatterOptions& o = {}) {
	Tape t;
	const auto full  = t.Full();
	const auto zero  = t.Const(0);
	const auto one   = t.Const(1);
	const auto wg    = t.Add({.op = Op::WorkgroupId, .a = 0, .hi = 64});
	const auto shift = t.Const(6);
	const auto base  = t.Bin(Op::Shl, wg, shift);
	const auto lid   = o.local_index ? t.Add({.op = Op::LocalIndex, .hi = 64})
	                                 : t.Add({.op = Op::LocalId, .a = 0, .hi = 64});
	auto       lane  = t.Bin(Op::Add, base, lid);
	if (o.duplicate_lane) {
		const auto lid2 = t.Add({.op = Op::LocalId, .a = 0, .hi = 64});
		lane            = t.Bin(Op::UMax, lane, t.Bin(Op::Add, base, lid2)); // == lane
	}
	const auto count = t.Add({.op = Op::FlatSrt, .a = 12});
	const auto le    = t.Bin(Op::ULe, count, lane);
	const auto pred  = o.predicate ? t.Bin(Op::Xor, le, one) : one;
	auto       index = t.Add({.op = Op::Load, .a = 0u, .b = lane, .c = zero, .lo = 32, .hi = zero});
	if (o.load_select) {
		index = t.Add({.op = Op::Select, .a = pred, .b = index, .c = zero});
	}
	const auto gather = t.Add({.op = Op::Gather, .a = o.store_always ? one : pred, .b = full, .c = index});
	const auto twin   = t.Add({.op = Op::Twin, .a = zero, .b = zero, .c = zero});
	BufferWriteRange entry;
	entry.buffer        = 1;
	entry.packed_stride = kDstStride;
	entry.bounded       = true;
	entry.accesses.push_back({gather, twin, twin, o.store_offset, o.extent});
	entry.accesses.push_back({gather, twin, twin, o.store_offset + 16u, o.extent});
	t.program.buffers.push_back(entry);
	return std::move(t.program);
}

// Source records: index dword at +32 of each 48-byte record.
struct Source {
	std::vector<uint8_t> bytes;
	std::set<uint64_t>   unreadable_pages;
	uint32_t             reads = 0;
	explicit Source(uint64_t records = kSrcRecords): bytes(records * kSrcStride, 0) {}
	void SetIndex(uint32_t record, uint32_t index) {
		std::memcpy(bytes.data() + record * kSrcStride + 32u, &index, 4);
	}
	bool Read(uint32_t binding, uint64_t offset, void* data, uint64_t size) {
		reads++;
		if (binding != 0 || offset + size > bytes.size() ||
		    unreadable_pages.contains(offset / Evaluator::PageBytes)) {
			return false;
		}
		std::memcpy(data, bytes.data() + offset, size);
		return true;
	}
};

struct Run {
	std::vector<uint32_t>    flat = std::vector<uint32_t>(16, 0);
	std::vector<LoadBinding> bindings;
	Inputs                   inputs;
	Run(Source& source, uint32_t count, uint32_t groups) {
		flat[12] = count;
		bindings = {{source.bytes.size(), kSrcStride, true}, {kDstSize, kDstStride, false}};
		inputs.flattened_srt = flat;
		inputs.groups        = {groups, 1, 1};
		inputs.has_groups    = true;
		inputs.bindings      = bindings;
		inputs.read = [&source](uint32_t b, uint64_t o, void* d, uint64_t s) { return source.Read(b, o, d, s); };
	}
};

// The reference: the bytes the kernel really writes.
std::set<uint64_t> Reference(const Source& source, uint32_t count, uint32_t groups, uint32_t store_offset = 0,
                             uint32_t extent = 16) {
	std::set<uint64_t> written;
	for (uint32_t lane = 0; lane < groups * 64u; lane++) {
		if (lane >= count) continue;
		uint32_t index = 0;
		std::memcpy(&index, source.bytes.data() + uint64_t {lane} * kSrcStride + 32u, 4);
		for (uint32_t part = 0; part < 2; part++) {
			const uint64_t start = uint64_t {index} * kDstStride + store_offset + part * 16u;
			for (uint64_t b = start; b < start + extent && b < kDstSize; b++) written.insert(b);
		}
	}
	return written;
}

bool Covers(const SpanList& spans, uint64_t byte) {
	return std::ranges::any_of(spans, [&](const auto& s) { return s.first <= byte && byte < s.second; });
}
uint64_t Bytes(const SpanList& spans) {
	uint64_t total = 0;
	for (const auto& [b, e]: spans) total += e - b;
	return total;
}

void TestExactSet() {
	const auto program = Scatter();
	Source     source;
	source.SetIndex(0, 5);
	source.SetIndex(1, 9);
	source.SetIndex(2, 200);
	for (uint32_t r = 3; r < 64; r++) source.SetIndex(r, 1000 + r); // stale ring entries
	Run       run(source, 3, 1);
	Evaluator evaluator;
	SpanList  spans;
	Failure   why = Failure::None;
	const bool ok = evaluator.Spans(program, 1, kDstSize, kDstStride, run.inputs, spans, why);
	Check(ok, "scatter evaluates");
	const SpanList expected = {{5 * 32, 6 * 32}, {9 * 32, 10 * 32}, {200 * 32, 201 * 32}};
	Check(spans == expected, "exactly the three indexed records");
	Check(!Covers(spans, (1000 + 5) * 32), "stale entries past the count are not written");
	Check(Evaluator::HasGather(program, 1) && !Evaluator::HasGather(program, 0), "HasGather per buffer");
	Check(evaluator.GetStats().combos == 64, "one combination per invocation (identities deduped)");
	// Inactive invocations never read their source (the Select picks the 0 side): one page read.
	Check(evaluator.GetStats().pages_read == 1, "only the pages of active invocations are read");
	// A store every invocation makes, with the index load predicated: inactive invocations store at
	// index 0 (the Select's 0) and never read their source record.
	{
		ScatterOptions lazy;
		lazy.store_always = true;
		Source many;
		for (uint32_t r = 0; r < 128; r++) many.SetIndex(r, 100 + r);
		Run       run2(many, 3, 2);
		Evaluator select;
		Check(select.Spans(Scatter(lazy), 1, kDstSize, kDstStride, run2.inputs, spans, why) &&
		          spans == SpanList({{0, 32}, {100 * 32, 103 * 32}}),
		      "inactive invocations store the Select's 0");
		Check(select.GetStats().pages_read == 1, "the Select does not read the inactive side");
	}
	// The same builtin twice is one identity: still 64 combinations, same records.
	ScatterOptions dup;
	dup.duplicate_lane = true;
	Evaluator twice;
	Check(twice.Spans(Scatter(dup), 1, kDstSize, kDstStride, run.inputs, spans, why) && spans == expected &&
	          twice.GetStats().combos == 64,
	      "a repeated identity is one dimension");
}

void TestRealWritesAlwaysTracked() {
	std::mt19937 rng(1234);
	for (int round = 0; round < 300; round++) {
		ScatterOptions o;
		o.local_index    = (round % 3) == 1;
		o.duplicate_lane = (round % 5) == 2;
		o.store_offset   = (round % 4) == 3 ? 4u : 0u;
		o.extent         = (round % 7) == 6 ? 8u : 16u;
		const auto program = Scatter(o);
		Source     source;
		const uint32_t groups = 1 + rng() % 4;
		const uint32_t count  = rng() % (groups * 64 + 20);
		for (uint32_t r = 0; r < kSrcRecords; r++) {
			// Mostly in range, some past the destination (clipped by the emitter's bound check).
			source.SetIndex(r, rng() % 10 == 0 ? 4096 + rng() % 64 : rng() % 4096);
		}
		Run run(source, count, groups);
		// Uncapped here (the cap's merging only adds bytes: TestNormalize); capped below.
		run.inputs.max_spans = size_t {1} << 20u;
		Evaluator evaluator;
		SpanList  spans;
		Failure   why = Failure::None;
		const bool ok = evaluator.Spans(program, 1, kDstSize, kDstStride, run.inputs, spans, why);
		Check(ok, "random scatter evaluates (round " + std::to_string(round) + ")");
		run.inputs.max_spans = 128;
		SpanList capped;
		Check(evaluator.Spans(program, 1, kDstSize, kDstStride, run.inputs, capped, why) &&
		          capped.size() <= 128u,
		      "capped evaluation (round " + std::to_string(round) + ")");
		bool capped_covers = true;
		for (const auto& [b, e]: spans) capped_covers = capped_covers && Covers(capped, b) && Covers(capped, e - 1u);
		const auto written = Reference(source, count, groups, o.store_offset, o.extent);
		bool       covered = true;
		for (const auto byte: written) covered = covered && Covers(spans, byte);
		Check(covered, "every written byte is marked (round " + std::to_string(round) + ")");
		// Tight: at most the 8-byte widening of each record, and the record count's worth.
		Check(Bytes(spans) <= written.size() + 16u * std::min<uint64_t>(count, groups * 64u) * 2u,
		      "no bytes beyond the widening (round " + std::to_string(round) + ")");
		Check(capped_covers, "the capped spans cover the exact ones (round " + std::to_string(round) + ")");
		for (const auto& [b, e]: spans) Check(e <= kDstSize && b < e, "spans inside the binding");
		Check(std::is_sorted(spans.begin(), spans.end()), "spans sorted");
	}
}

void TestUnreadableSource() {
	const auto program = Scatter();
	// 100 active invocations: records 0..99 span pages 0 and 1 (48 * 100 bytes); page 1 refused.
	Source source;
	for (uint32_t r = 0; r < kSrcRecords; r++) source.SetIndex(r, r);
	source.unreadable_pages.insert(1);
	{
		Run       run(source, 100, 2);
		Evaluator evaluator;
		SpanList  spans;
		Failure   why = Failure::None;
		Check(!evaluator.Spans(program, 1, kDstSize, kDstStride, run.inputs, spans, why) &&
		          why == Failure::Address,
		      "an active invocation's unreadable index fails the whole evaluation");
		// nps5 ryhitch2: the failure is counted as a refused page read, not a closed binding.
		Check(evaluator.GetStats().load_refused >= 1 && evaluator.GetStats().load_closed == 0,
		      "diag: unreadable index counted as refused");
	}
	{
		// Only invocations 0..80 active (records up to 80 * 48 + 36 < 4096): the refused page holds
		// records of inactive invocations only.
		Run       run(source, 80, 2);
		Evaluator evaluator;
		SpanList  spans;
		Failure   why = Failure::None;
		Check(evaluator.Spans(program, 1, kDstSize, kDstStride, run.inputs, spans, why),
		      "an unreadable page of inactive invocations does not matter");
		Check(Bytes(spans) == 80u * 32u, "80 records");
		Check(evaluator.GetStats().pages_read == 1 && evaluator.GetStats().unreadable == 0,
		      "inactive invocations' pages are not even read");
	}
	{
		// A binding the dispatch writes (overlap): not readable.
		Run run(source, 3, 1);
		run.bindings[0].readable = false;
		Evaluator evaluator;
		SpanList  spans;
		Failure   why = Failure::None;
		Check(!evaluator.Spans(program, 1, kDstSize, kDstStride, run.inputs, spans, why) &&
		          why == Failure::Address,
		      "a source the dispatch may write is never read");
		Check(evaluator.GetStats().load_closed >= 1 && evaluator.GetStats().load_refused == 0 &&
		          evaluator.GetStats().pages_read == 0,
		      "diag: a closed binding is counted as closed, nothing read");
	}
	{
		// Every read succeeds: no load failure counted.
		Source source2;
		for (uint32_t r = 0; r < kSrcRecords; r++) source2.SetIndex(r, r);
		Run       run(source2, 5, 1);
		Evaluator evaluator;
		SpanList  spans;
		Failure   why = Failure::None;
		Check(evaluator.Spans(program, 1, kDstSize, kDstStride, run.inputs, spans, why) &&
		          evaluator.GetStats().load_closed == 0 && evaluator.GetStats().load_refused == 0 &&
		          evaluator.GetStats().load_other == 0,
		      "diag: no load failures on a clean source");
	}
}

// nps5 ryhitch2 KYTY_WRITE_RANGE_GATHER_EXACT_TAIL: a known visible size admits the last whole dword.
void TestExactTail() {
	const auto program = Scatter();
	Source source(10);
	for (uint32_t r = 0; r < 10; r++) source.SetIndex(r, r);
	{
		Run run(source, 10, 1);
		run.bindings[0].size = 9 * kSrcStride + 36; // record 9's index ends at the size
		Evaluator evaluator;
		SpanList  spans;
		Failure   why = Failure::None;
		Check(!evaluator.Spans(program, 1, kDstSize, kDstStride, run.inputs, spans, why) && why == Failure::Address &&
		          evaluator.GetStats().load_other >= 1,
		      "exact tail off: the dword at the binding end is unknown (counted as other)");
		run.bindings[0].visible = run.bindings[0].size; // a multiple of 4 seen whole
		Evaluator e2;
		SpanList  s2;
		Check(e2.Spans(program, 1, kDstSize, kDstStride, run.inputs, s2, why) && Bytes(s2) == 10u * 32u,
		      "exact tail: the last record's index is known, all 10 records");
		run.bindings[0].visible = run.bindings[0].size - 4; // a visible size one dword short
		Evaluator e3;
		SpanList  s3;
		Check(!e3.Spans(program, 1, kDstSize, kDstStride, run.inputs, s3, why),
		      "exact tail: a dword past the visible size stays unknown");
		run.bindings[0].visible = run.bindings[0].size + 64; // larger than the binding: clamped to the size
		Evaluator e4;
		SpanList  s4;
		Check(e4.Spans(program, 1, kDstSize, kDstStride, run.inputs, s4, why) && Bytes(s4) == 10u * 32u,
		      "exact tail: visible is clamped to the binding size");
	}
	{
		// 3 records but the binding ends 2 bytes into record 2's index dword: unknown with any visible size <= size.
		Source src3(3);
		for (uint32_t r = 0; r < 3; r++) src3.SetIndex(r, r);
		Run run(src3, 3, 1);
		run.bindings[0].size    = 2 * kSrcStride + 34;
		run.bindings[0].visible = (run.bindings[0].size / 4) * 4; // AlignDown(size, 4) = 2*48+32: the dword is outside
		Evaluator evaluator;
		SpanList  spans;
		Failure   why = Failure::None;
		Check(!evaluator.Spans(program, 1, kDstSize, kDstStride, run.inputs, spans, why),
		      "exact tail: a partly bound dword is unknown");
	}
}

void TestShaderList() {
	Check(ParseShaderList(nullptr).empty() && ParseShaderList("").empty() && ParseShaderList("zz").empty(),
	      "shader list: unset / empty / malformed = every program");
	const auto one = ParseShaderList("767501249fd1c77a");
	Check(one.size() == 1 && one[0] == 0x767501249fd1c77aull, "shader list: one hash");
	const auto two = ParseShaderList("0x1a,ff");
	Check(two.size() == 2 && two[0] == 0x1a && two[1] == 0xff, "shader list: two hashes, 0x prefix");
	const auto bad = ParseShaderList("12,3g,45");
	Check(bad.size() == 1 && bad[0] == 0x12, "shader list: stops at a malformed item");
	Check(ShaderAllowed({}, 7) && ShaderAllowed(two, 0xff) && !ShaderAllowed(two, 0x1b),
	      "shader list: empty allows all, else membership");
}

void TestLoadBounds() {
	const auto program = Scatter();
	// The last record's index dword ends exactly at the binding end: only inside by every rounding
	// when 3 more bytes fit.
	{
		Source source(10);
		for (uint32_t r = 0; r < 10; r++) source.SetIndex(r, r);
		Run run(source, 10, 1);
		run.bindings[0].size = 9 * kSrcStride + 36; // record 9's index ends at the size
		Evaluator evaluator;
		SpanList  spans;
		Failure   why = Failure::None;
		Check(!evaluator.Spans(program, 1, kDstSize, kDstStride, run.inputs, spans, why),
		      "a dword at the binding end is unknown (the bound range may end 3 bytes short)");
		run.bindings[0].size = 9 * kSrcStride + 39;
		Check(evaluator.Spans(program, 1, kDstSize, kDstStride, run.inputs, spans, why),
		      "3 bytes of slack: known");
	}
	{
		// KYTY_BUFFER_OOB_MODES: an offset past the stride reads 0 on the GPU: unknown here.
		Source source;
		for (uint32_t r = 0; r < 4; r++) source.SetIndex(r, r + 1);
		Run run(source, 4, 1);
		run.bindings[0].packed_stride = 32u | (1u << 23u); // stride 32: the +32 dword is past it
		Evaluator evaluator;
		SpanList  spans;
		Failure   why = Failure::None;
		Check(!evaluator.Spans(program, 1, kDstSize, kDstStride, run.inputs, spans, why),
		      "an offset past the stride with the OOB offset check is unknown");
		run.bindings[0].packed_stride = 48u | (1u << 23u);
		Check(evaluator.Spans(program, 1, kDstSize, kDstStride, run.inputs, spans, why),
		      "inside the stride with the check: known");
	}
	{
		// An unaligned dword load (immediate 30): unknown.
		auto program2 = Scatter();
		for (auto& node: program2.nodes) {
			if (node.op == Op::Load) node.lo = 30;
		}
		Source source;
		Run    run(source, 2, 1);
		Evaluator evaluator;
		SpanList  spans;
		Failure   why = Failure::None;
		Check(!evaluator.Spans(program2, 1, kDstSize, kDstStride, run.inputs, spans, why),
		      "an unaligned load is unknown");
	}
	{
		// Swizzled or ADD_TID source: unknown.
		Source source;
		Run    run(source, 2, 1);
		run.bindings[0].packed_stride = kSrcStride | (1u << 14u);
		Evaluator evaluator;
		SpanList  spans;
		Failure   why = Failure::None;
		Check(!evaluator.Spans(program, 1, kDstSize, kDstStride, run.inputs, spans, why),
		      "a swizzled source is not read");
		run.bindings[0].packed_stride = kSrcStride | (1u << 20u);
		Check(!evaluator.Spans(program, 1, kDstSize, kDstStride, run.inputs, spans, why),
		      "an ADD_TID source is not read");
	}
}

void TestFailures() {
	const auto program = Scatter();
	Source     source;
	for (uint32_t r = 0; r < kSrcRecords; r++) source.SetIndex(r, r);
	Evaluator evaluator;
	SpanList  spans;
	Failure   why = Failure::None;
	{
		Run run(source, 3, 1);
		run.inputs.has_groups = false;
		Check(!evaluator.Spans(program, 1, kDstSize, kDstStride, run.inputs, spans, why) &&
		          why == Failure::Groups,
		      "unknown dispatch size: groups");
	}
	{
		Run run(source, 3, 5000); // 320000 invocations > 65536
		Check(!evaluator.Spans(program, 1, kDstSize, kDstStride, run.inputs, spans, why) &&
		          why == Failure::Combos,
		      "too many invocations: combos");
	}
	{
		Run run(source, 3, 1);
		Check(!evaluator.Spans(program, 1, kDstSize, kDstStride | (1u << 14u) | (1u << 16u),
		                       run.inputs, spans, why) &&
		          why == Failure::Stride,
		      "swizzled destination: stride");
		Check(!evaluator.Spans(program, 1, kDstSize, kDstStride | (1u << 20u), run.inputs, spans, why) &&
		          why == Failure::Stride,
		      "ADD_TID destination: stride");
	}
	{
		Run run(source, 3, 1);
		Check(!evaluator.Spans(program, 0, kDstSize, kDstStride, run.inputs, spans, why) &&
		          why == Failure::NotGather,
		      "a buffer without a description");
		auto plain = program;
		plain.buffers[0].accesses[1].index = 0; // one access without a Gather node
		Check(!evaluator.Spans(plain, 1, kDstSize, kDstStride, run.inputs, spans, why) &&
		          why == Failure::NotGather,
		      "every access needs its description");
	}
	{
		// A destination index near 2^32 / 32: the 32-bit address would wrap.
		Source big;
		big.SetIndex(0, 0x07ffffffu);
		Run run(big, 1, 1);
		Check(!evaluator.Spans(program, 1, kDstSize, kDstStride, run.inputs, spans, why) &&
		          why == Failure::Address,
		      "an address past 32 bits is unknown");
	}
	{
		// count 0 and a dispatch of 0 groups: nothing written.
		Run run(source, 0, 1);
		Check(evaluator.Spans(program, 1, kDstSize, kDstStride, run.inputs, spans, why) && spans.empty(),
		      "count 0: no bytes");
		Run none(source, 3, 0);
		Check(evaluator.Spans(program, 1, kDstSize, kDstStride, none.inputs, spans, why) && spans.empty(),
		      "no workgroups: no bytes");
	}
	{
		// Without a predicate every invocation stores: garbage entries are marked (sound, wider).
		ScatterOptions o;
		o.predicate   = false;
		o.load_select = false;
		const auto wide = Scatter(o);
		Source     stale;
		for (uint32_t r = 0; r < kSrcRecords; r++) stale.SetIndex(r, 100 + r);
		Run run(stale, 2, 1);
		Check(evaluator.Spans(wide, 1, kDstSize, kDstStride, run.inputs, spans, why) &&
		          Bytes(spans) == 64u * 32u,
		      "no predicate: all 64 invocations' records");
	}
}

void TestPredicateLogic() {
	// pred = And(unknown, ULt(lane, count)): a known 0 decides it.
	Tape       t;
	const auto full  = t.Full();
	const auto zero  = t.Const(0);
	const auto lane  = t.Add({.op = Op::LocalId, .a = 0, .hi = 64});
	const auto count = t.Add({.op = Op::FlatSrt, .a = 12});
	const auto lt    = t.Bin(Op::ULt, lane, count);
	const auto pred  = t.Bin(Op::And, full, lt); // full: an unknown EXEC input
	const auto load  = t.Add({.op = Op::Load, .a = 0u, .b = lane, .c = zero, .lo = 32, .hi = zero});
	const auto g     = t.Add({.op = Op::Gather, .a = pred, .b = full, .c = load});
	const auto twin  = t.Add({.op = Op::Twin, .a = zero, .b = zero, .c = zero});
	BufferWriteRange entry;
	entry.buffer        = 1;
	entry.packed_stride = kDstStride;
	entry.bounded       = true;
	entry.accesses.push_back({g, twin, twin, 0, 16});
	t.program.buffers.push_back(entry);
	Source source;
	for (uint32_t r = 0; r < kSrcRecords; r++) source.SetIndex(r, 7 * r);
	Run       run(source, 4, 1);
	Evaluator evaluator;
	SpanList  spans;
	Failure   why = Failure::None;
	Check(evaluator.Spans(t.program, 1, kDstSize, kDstStride, run.inputs, spans, why),
	      "unknown AND known-0 predicate evaluates");
	// Invocations 0..3 may store (predicate unknown: stored); 4..63 known 0.
	Check(Bytes(spans) == 4u * 16u, "only invocations with a predicate not known 0");
	// Signed and equality comparisons, Select with an unknown condition and equal sides.
	Tape u;
	const auto u_zero = u.Const(0);
	const auto a      = u.Const(0xfffffff0u); // -16
	const auto b      = u.Const(5);
	const auto slt    = u.Bin(Op::SLt, a, b);   // 1
	const auto ult    = u.Bin(Op::ULt, a, b);   // 0
	const auto eq     = u.Bin(Op::Eq, slt, ult); // 0
	const auto sel    = u.Add({.op = Op::Select, .a = u.Full(), .b = b, .c = b}); // 5
	const auto idx    = u.Bin(Op::Add, u.Bin(Op::Add, sel, slt), eq); // 6
	const auto ug     = u.Add({.op = Op::Gather, .a = slt, .b = u_zero, .c = idx});
	const auto ut     = u.Add({.op = Op::Twin, .a = u_zero, .b = u_zero, .c = u_zero});
	entry.accesses = {{ug, ut, ut, 0, 4}};
	u.program.buffers.push_back(entry);
	Check(evaluator.Spans(u.program, 1, kDstSize, kDstStride, run.inputs, spans, why) &&
	          spans == SpanList {{6 * 32, 6 * 32 + 8}},
	      "signed/unsigned compare, equality, select of equal sides");
	// Twin: the per-invocation value is node c, not the interval twin b.
	Tape v;
	const auto v_zero = v.Const(0);
	const auto v_b    = v.Const(64);
	const auto v_c    = v.Const(128);
	const auto vg     = v.Add({.op = Op::Gather, .a = v.Const(1), .b = v_zero, .c = v.Const(2)});
	const auto vt     = v.Add({.op = Op::Twin, .a = v_b, .b = v_b, .c = v_c});
	entry.accesses    = {{vg, vt, v_zero, 0, 4}};
	v.program.buffers.push_back(entry);
	Check(evaluator.Spans(v.program, 1, kDstSize, kDstStride, run.inputs, spans, why) &&
	          spans == SpanList {{2 * 32 + 128, 2 * 32 + 136}},
	      "a Twin offset is its gather node");
	// Arithmetic: shifts past 31 and a division by zero are unknown.
	Tape w;
	const auto w_zero = w.Const(0);
	const auto w_sh   = w.Bin(Op::Shl, w.Const(1), w.Const(32));
	const auto wg     = w.Add({.op = Op::Gather, .a = w.Const(1), .b = w_zero, .c = w_sh});
	const auto wt     = w.Add({.op = Op::Twin, .a = w_zero, .b = w_zero, .c = w_zero});
	entry.accesses    = {{wg, wt, wt, 0, 4}};
	w.program.buffers.push_back(entry);
	Check(!evaluator.Spans(w.program, 1, kDstSize, kDstStride, run.inputs, spans, why),
	      "a shift by 32 is unknown");
	w.program.nodes[w_sh].op = Op::UDiv;
	w.program.nodes[w_sh].b  = w_zero;
	Check(!evaluator.Spans(w.program, 1, kDstSize, kDstStride, run.inputs, spans, why),
	      "a division by zero is unknown");
	w.program.nodes[w_sh].op = Op::BitExtract; // (1 >> 0) & ((1 << 32)...) count 0 -> 0
	w.program.nodes[w_sh].b  = w_zero;
	w.program.nodes[w_sh].c  = w_zero;
	Check(evaluator.Spans(w.program, 1, kDstSize, kDstStride, run.inputs, spans, why) &&
	          spans == SpanList {{0, 8}},
	      "a zero-width bit field is 0");
}

void TestWidening() {
	// A 4-byte store at +4 of a record: the 8-byte unit [0, 8) of it.
	ScatterOptions o;
	o.store_offset = 4;
	o.extent       = 4;
	const auto program = Scatter(o);
	Source     source;
	source.SetIndex(0, 3);
	Run       run(source, 1, 1);
	Evaluator evaluator;
	SpanList  spans;
	Failure   why = Failure::None;
	Check(evaluator.Spans(program, 1, kDstSize, kDstStride, run.inputs, spans, why),
	      "misaligned store evaluates");
	Check(spans == SpanList({{3 * 32, 3 * 32 + 8}, {3 * 32 + 16, 3 * 32 + 24}}),
	      "dword stores widened to whole 8-byte units");
	// Clipped to the binding.
	source.SetIndex(0, 4095);
	Check(evaluator.Spans(program, 1, kDstSize - 20, kDstStride, run.inputs, spans, why) &&
	          !spans.empty() && spans.back().second <= kDstSize - 20,
	      "spans clipped to the binding size");
}

void TestNormalize() {
	SpanList spans = {{100, 108}, {0, 8}, {8, 16}, {50, 60}, {58, 70}, {1000, 1008}, {2000, 2004}};
	Evaluator::Normalize(spans, 128);
	Check(spans == SpanList({{0, 16}, {50, 70}, {100, 108}, {1000, 1008}, {2000, 2004}}),
	      "touching and overlapping spans merged, sorted");
	auto capped = spans;
	Evaluator::Normalize(capped, 3);
	// Gaps: 34, 30, 892, 992 -> close the two smallest.
	Check(capped == SpanList({{0, 108}, {1000, 1008}, {2000, 2004}}), "the smallest gaps are closed first");
	auto one = spans;
	Evaluator::Normalize(one, 1);
	Check(one == SpanList({{0, 2004}}), "a cap of 1 is the hull");
	// Property: capping only adds bytes.
	std::mt19937 rng(7);
	for (int round = 0; round < 200; round++) {
		SpanList raw;
		for (int k = 0; k < 300; k++) {
			const uint64_t b = rng() % 100000;
			raw.emplace_back(b, b + 1 + rng() % 40);
		}
		auto merged = raw;
		Evaluator::Normalize(merged, 100000);
		auto small = raw;
		Evaluator::Normalize(small, 1 + rng() % 50);
		bool ok = small.size() <= 50;
		for (const auto& [b, e]: raw) {
			for (uint64_t x = b; x < e; x += 7) ok = ok && Covers(small, x);
		}
		Check(ok, "capped spans cover the raw spans (round " + std::to_string(round) + ")");
	}
}

void TestSwitch() {
	Check(ParseEnabled("1"), "1 enables");
	Check(!ParseEnabled(nullptr) && !ParseEnabled("") && !ParseEnabled("0") && !ParseEnabled("2") &&
	          !ParseEnabled("10"),
	      "everything else is off");
	Check(std::string(FailureName(Failure::Groups)) == "groups" &&
	          std::string(FailureName(Failure::Address)) == "address",
	      "failure names");
}

// The per-draw constant buffer model: the kernel rebinds the whole buffer every frame and updates a
// few records; draws read records through CPU-side certificates. A read is refused when its record
// holds GPU-dirty bytes (marked at the binding; a settle publishes a record 2 frames after its last
// mark). Whole-binding marks refuse every read for the whole run; gather marks only the records the
// kernel updated, and every read of an updated record before its publication is refused (no stale
// read).
void TestRebindModel() {
	const auto   program = Scatter();
	std::mt19937 rng(99);
	constexpr uint32_t kRecords = kDstSize / kDstStride;
	for (int mode = 0; mode < 2; mode++) {
		const bool             gather = mode == 1;
		std::vector<int>       dirty_until(kRecords, -1); // frame until which the record is dirty
		std::vector<int>       truly_written(kRecords, -1);
		uint64_t               refused = 0, stale = 0, reads = 0, worst_frame = 0;
		for (int frame = 0; frame < 120; frame++) {
			Source source;
			const uint32_t count = 1 + rng() % 6;
			for (uint32_t r = 0; r < 64; r++) source.SetIndex(r, rng() % kRecords);
			Run       run(source, count, 1);
			Evaluator evaluator;
			SpanList  spans;
			Failure   why = Failure::None;
			if (gather && evaluator.Spans(program, 1, kDstSize, kDstStride, run.inputs, spans, why)) {
				for (const auto& [b, e]: spans) {
					for (uint64_t rec = b / kDstStride; rec * kDstStride < e; rec++) dirty_until[rec] = frame + 2;
				}
			} else {
				std::fill(dirty_until.begin(), dirty_until.end(), frame + 2);
			}
			for (uint32_t lane = 0; lane < count; lane++) {
				uint32_t index = 0;
				std::memcpy(&index, source.bytes.data() + uint64_t {lane} * kSrcStride + 32u, 4);
				truly_written[index] = frame + 2;
			}
			uint64_t frame_refused = 0;
			for (int draw = 0; draw < 600; draw++) {
				const uint32_t rec = rng() % kRecords;
				reads++;
				if (dirty_until[rec] >= frame) {
					frame_refused++;
				} else if (truly_written[rec] >= frame) {
					stale++; // a record the GPU wrote, read before its publication
				}
			}
			refused += frame_refused;
			worst_frame = std::max(worst_frame, frame_refused);
		}
		if (gather) {
			Check(stale == 0, "gather: no read of a really written record before it is published");
			Check(worst_frame < 60, "gather: no refusal burst (< 10 % of a frame's reads)");
			Check(refused * 100 < reads, "gather: refusals under 1 % of reads");
		} else {
			Check(refused == reads, "whole binding rebound every frame: every read refused");
		}
	}
}

} // namespace

int main() {
	TestExactSet();
	TestRealWritesAlwaysTracked();
	TestUnreadableSource();
	TestLoadBounds();
	TestFailures();
	TestPredicateLogic();
	TestWidening();
	TestNormalize();
	TestSwitch();
	TestShaderList();
	TestExactTail();
	TestRebindModel();
	std::printf("write_range_gather_tests: %d checks, %d failures\n", g_checks, g_failures);
	return g_failures == 0 ? 0 : 1;
}
