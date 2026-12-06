// nps5 rylight: unit tests of KYTY_CS_PREFILL (renderer/metaReadState.h) on synthetic data, no
// GPU. CMake target: cs_prefill_tests.
//
//  1. The list parser: items, duplicates, bad hex, empty = off; the range a listed binding fills.
//  4. The dispatch-order model: a writer dispatch opens a KYTY_DISPATCH_OVERLAP chain, the
//     prefill of the next (reading) dispatch is recorded in between. The model follows the
//     renderer's rules (render.h / context.cpp: the barrier batch, Sink() ending the chain,
//     TakeDispatchOverlap; streamBuffer.cpp Buffer::Fill's batched path) and runs the renderer's
//     own ordering step (MetaReadState::OrderReaderAfterPrefill) and chain tracker
//     (IndirectGpuArgs::OverlapChain). The prefill must end the chain and leave a transfer ->
//     shader read barrier between the fill and the reader; mutants (fill after the dispatch, no
//     barrier) must be caught.
#include "graphics/host_gpu/renderer/indirectGpuArgs.h"
#include "graphics/host_gpu/renderer/metaReadState.h"

#include <cstdint>
#include <cstdio>
#include <vector>

using namespace Libs::Graphics;
using MetaReadState::PrefillList;
using MetaReadState::PrefillSkip;
using MetaReadState::PrefillTarget;

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                          \
	do {                                                                  \
		g_checks++;                                                       \
		if (!(c)) {                                                       \
			g_failed++;                                                   \
			std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c);     \
		}                                                                 \
	} while (0)

namespace {

// Synthetic shader hashes and words (no title's).
constexpr uint64_t kHashA = 0x1234abcd5678ef01ull;
constexpr uint64_t kHashB = 0x00000000000000b2ull;

void ParseChecks() {
	// Off.
	CHECK(!PrefillList::Parse(nullptr).Active());
	CHECK(!PrefillList::Parse("").Active());
	CHECK(!PrefillList::Parse("0").Active());
	CHECK(!PrefillList::Parse("  ").Active());
	CHECK(PrefillList::Parse("0").rejected == 0);

	// One item.
	{
		const auto list = PrefillList::Parse("1234abcd5678ef01:0:fffc000f");
		CHECK(list.Active() && list.entries.size() == 1 && list.rejected == 0);
		CHECK(list.entries[0].hash == kHashA && list.entries[0].buffer == 0 &&
		      list.entries[0].word == 0xfffc000fu);
		CHECK(list.Lists(kHashA) && !list.Lists(kHashB));
		CHECK(list.Find(kHashA, 0) != nullptr && list.Find(kHashA, 1) == nullptr);
	}
	// Two items, 0x prefixes, upper case, spaces, a short hash, an empty item and a trailing comma.
	{
		const auto list = PrefillList::Parse(" 0x1234ABCD5678EF01 : 3 : 0xFFFFFFFF ,, b2:12:0 ,");
		CHECK(list.entries.size() == 2 && list.rejected == 0);
		CHECK(list.entries[0].hash == kHashA && list.entries[0].buffer == 3 &&
		      list.entries[0].word == 0xffffffffu);
		CHECK(list.entries[1].hash == kHashB && list.entries[1].buffer == 12 &&
		      list.entries[1].word == 0u);
		CHECK(list.Find(kHashB, 12)->word == 0u);
	}
	// Duplicates: the same (hash, index) twice keeps the first; another index of the same
	// program is a second entry.
	{
		const auto list = PrefillList::Parse("b2:0:11111111,b2:0:22222222,b2:1:33333333");
		CHECK(list.entries.size() == 2 && list.rejected == 1);
		CHECK(list.Find(kHashB, 0)->word == 0x11111111u);
		CHECK(list.Find(kHashB, 1)->word == 0x33333333u);
	}
	// Bad items are rejected one by one; the good ones stay.
	const char* bad[] = {
	    "12g4:0:1",              // bad hex in the hash
	    "b2:0:fffffffff",        // word of 9 digits
	    "b2:0:fffz",             // bad hex in the word
	    "11112222333344445:0:1", // hash of 17 digits
	    "0:0:1",                 // hash 0
	    "b2::1",                 // empty index
	    ":0:1",                  // empty hash
	    "b2:0:",                 // empty word
	    "b2:0",                  // two fields
	    "b2:0:1:2",              // four fields
	    "b2:1024:1",             // index too large
	    "b2:x:1",                // index not decimal
	    "b2:-1:1",               // negative index
	    "0x:0:1",                // prefix only
	};
	for (const char* item: bad) {
		const auto list = PrefillList::Parse(item);
		CHECK(!list.Active() && list.rejected == 1);
	}
	{
		const auto list = PrefillList::Parse("12g4:0:1,b2:2:ffff0000,b2:0:fffffffff");
		CHECK(list.entries.size() == 1 && list.rejected == 2);
		CHECK(list.Find(kHashB, 2) != nullptr && list.Find(kHashB, 2)->word == 0xffff0000u);
	}
	// The largest values.
	{
		const auto list = PrefillList::Parse("ffffffffffffffff:1023:ffffffff");
		CHECK(list.entries.size() == 1 && list.entries[0].hash == UINT64_MAX &&
		      list.entries[0].buffer == 1023 && list.entries[0].word == UINT32_MAX);
	}
}

void TargetChecks() {
	constexpr uint64_t base = 0x4012340000ull;
	// A read-only binding: the mapped size, rounded down to whole dwords.
	{
		const auto t = PrefillTarget(true, false, base, 0x12003, 0);
		CHECK(t.skip == PrefillSkip::None && t.base == base && t.size == 0x12000);
	}
	// A registered HTILE bounds the fill (an unbounded V# over it).
	{
		const auto t = PrefillTarget(true, false, base, uint64_t {256} << 20u, 0x20000);
		CHECK(t.skip == PrefillSkip::None && t.size == 0x20000);
		const auto u = PrefillTarget(true, false, base, 0x8000, 0x20000); // the V# is smaller
		CHECK(u.skip == PrefillSkip::None && u.size == 0x8000);
	}
	// The program writes or uses atomics on it: its own data, never filled.
	CHECK(PrefillTarget(true, true, base, 0x1000, 0).skip == PrefillSkip::Written);
	CHECK(PrefillTarget(false, true, base, 0x1000, 0).skip == PrefillSkip::Written);
	CHECK(PrefillTarget(false, false, base, 0x1000, 0).skip == PrefillSkip::NotRead);
	CHECK(PrefillTarget(true, false, 0, 0x1000, 0).skip == PrefillSkip::Unbound);
	CHECK(PrefillTarget(true, false, base, 0, 0).skip == PrefillSkip::Unbound);
	CHECK(PrefillTarget(true, false, base, 3, 0).skip == PrefillSkip::Unbound);
	CHECK(PrefillTarget(true, false, base + 2, 0x1000, 0).skip == PrefillSkip::Unaligned);
	// No metadata surface is that large: an unbounded V# outside a registered HTILE is refused.
	CHECK(PrefillTarget(true, false, base, MetaReadState::MaxPrefillBytes, 0).skip ==
	      PrefillSkip::None);
	CHECK(PrefillTarget(true, false, base, MetaReadState::MaxPrefillBytes + 4, 0).skip ==
	      PrefillSkip::TooLarge);
	CHECK(PrefillTarget(true, false, base, uint64_t {UINT32_MAX}, 0).skip ==
	      PrefillSkip::TooLarge);
	for (auto skip: {PrefillSkip::None, PrefillSkip::Written, PrefillSkip::NotRead,
	                 PrefillSkip::Unbound, PrefillSkip::Unaligned, PrefillSkip::TooLarge}) {
		CHECK(MetaReadState::SkipName(skip)[0] != '?');
	}
}

// ---- 4. The dispatch-order model ----

enum OriginBits : uint32_t {
	ShaderAccess      = 1u << 0u, // after a dispatch: compute shader accesses -> everything later
	ShaderWriteHazard = 1u << 1u, // before a dispatch with storage writes: everything -> it
	Upload            = 1u << 2u, // copy / fill barriers (Buffer::Fill's batched path)
};

struct Event {
	enum class Kind { Barrier, Fill, Dispatch } kind;
	int  id = 0;
	// A barrier whose first scope holds transfer writes and whose second scope holds compute
	// shader reads (ShaderAccess: compute -> all does not).
	bool orders_transfer_before_shader = false;
};

// The renderer's command buffer, as far as this ordering goes (render.h / context.cpp).
class CommandModel {
public:
	std::vector<Event> timeline;
	mutable bool       overlap_open = false;
	bool               fill_post_barrier = true; // mutant switch: Fill without its post barrier

	// CommandBuffer::RequestMemoryBarrier.
	void RequestMemoryBarrier(uint32_t origin, bool transfer_before_shader) const {
		m_has_memory = true;
		m_origins |= origin;
		m_orders |= transfer_before_shader;
	}
	// CommandBuffer::RequestBufferBarrier.
	void RequestBufferBarrier(bool transfer_before_shader) const {
		m_buffers++;
		m_origins |= Upload;
		m_orders |= transfer_before_shader;
	}
	void BreakDispatchOverlap() const noexcept { overlap_open = false; }
	// CommandBuffer::Sink: the pending batch first, then a foreign command (ends the chain).
	void Sink() {
		FlushBarriers();
		overlap_open = false;
	}
	// Buffer::Fill, batched: before barrier (all -> transfer), the fill through HelperSink(), the
	// post barrier (transfer -> all commands).
	void Fill(int id) {
		RequestBufferBarrier(false);
		Sink();
		timeline.push_back({Event::Kind::Fill, id, false});
		if (fill_post_barrier) {
			RequestBufferBarrier(true);
		}
	}
	// CommandBuffer::TakeDispatchOverlap (no uploads queued, no emulated LDS).
	bool TakeDispatchOverlap() {
		const bool open = overlap_open;
		overlap_open    = false;
		if (!open || !m_has_memory || m_buffers != 0 || m_origins != ShaderAccess) {
			return false;
		}
		Clear(); // the dropped ShaderAccess request (the next one covers it)
		return true;
	}
	[[nodiscard]] bool PendingOrdersTransferBeforeShader() const { return m_orders; }
	// A direct dispatch as renderCompute.cpp records it: the overlap decision, its own hazard
	// request unless it joined the chain, the dispatch (the pending batch recorded first), then
	// its ShaderAccess request and NoteGuestDispatch.
	bool Dispatch(int id, bool storage_writes) {
		const bool overlap = TakeDispatchOverlap();
		if (!overlap && storage_writes) {
			RequestMemoryBarrier(ShaderWriteHazard, true); // everything earlier -> the dispatch
		}
		FlushBarriers();
		timeline.push_back({Event::Kind::Dispatch, id, false});
		overlap_open = false;
		RequestMemoryBarrier(ShaderAccess, false);
		overlap_open = m_has_memory && m_buffers == 0 && m_origins == ShaderAccess;
		return overlap;
	}

private:
	void FlushBarriers() {
		if (m_has_memory || m_buffers != 0) {
			timeline.push_back({Event::Kind::Barrier, 0, m_orders});
		}
		Clear();
	}
	void Clear() const {
		m_has_memory = false;
		m_buffers    = 0;
		m_origins    = 0;
		m_orders     = false;
	}
	mutable bool     m_has_memory = false;
	mutable uint32_t m_buffers    = 0;
	mutable uint32_t m_origins    = 0;
	mutable bool     m_orders     = false;
};

// The reader sees the fill: a fill precedes it, and a barrier that orders transfer writes before
// compute shader reads lies between the last such fill and the reader.
bool ReaderAfterFill(const std::vector<Event>& timeline, int fill_id, int reader_id) {
	size_t reader = timeline.size();
	for (size_t i = 0; i < timeline.size(); i++) {
		if (timeline[i].kind == Event::Kind::Dispatch && timeline[i].id == reader_id) {
			reader = i;
			break;
		}
	}
	if (reader == timeline.size()) {
		return false;
	}
	size_t fill = timeline.size();
	for (size_t i = 0; i < reader; i++) {
		if (timeline[i].kind == Event::Kind::Fill && timeline[i].id == fill_id) {
			fill = i;
		}
	}
	if (fill == timeline.size()) {
		return false;
	}
	for (size_t i = fill + 1; i < reader; i++) {
		if (timeline[i].kind == Event::Kind::Barrier && timeline[i].orders_transfer_before_shader) {
			return true;
		}
	}
	return false;
}

// The renderer's prefill step on the model: the fill, then OrderReaderAfterPrefill.
void Prefill(CommandModel& command, int fill_id) {
	command.Fill(fill_id);
	MetaReadState::OrderReaderAfterPrefill(command, [&command] {
		command.RequestMemoryBarrier(Upload, true); // transfer writes -> compute shader reads
	});
}

void OverlapModelChecks() {
	using Hazard::Range;
	// The writer chain: a dispatch writing a mask image; the reader reads metadata bytes (no
	// overlap with the writer's ranges, so nothing but the prefill keeps them apart).
	const std::vector<Range> writer {{0, 0x5000000000ull, 0x5000010000ull, true}};
	const std::vector<Range> reader {{0, 0x5100000000ull, 0x5100020000ull, false},
	                                 {0, 0x5200000000ull, 0x5200004800ull, true}};
	constexpr int W = 1, R = 2, F = 10;

	// Without a prefill the reader joins the writer's chain (the two overlap on the GPU).
	{
		CommandModel                  command;
		IndirectGpuArgs::OverlapChain chain;
		const void*                   cb = &command;
		CHECK(!command.Dispatch(W, true));
		chain.Note(cb, false, writer, true);
		CHECK(command.overlap_open);
		CHECK(!chain.MustBreak(cb, reader, true)); // disjoint: the gate would let it join
		CHECK(command.Dispatch(R, true));          // overlapped: no barrier between W and R
		chain.Note(cb, true, reader, true);
		CHECK(chain.Size() == 3);
		// Barrier (before W), W, R: nothing recorded between the two dispatches.
		CHECK(command.timeline.size() == 3);
		CHECK(command.timeline[1].kind == Event::Kind::Dispatch && command.timeline[1].id == W);
		CHECK(command.timeline[2].kind == Event::Kind::Dispatch && command.timeline[2].id == R);
	}
	// With the prefill: the chain ends, the barrier stays pending and precedes the reader.
	for (const bool storage_writes: {true, false}) {
		CommandModel                  command;
		IndirectGpuArgs::OverlapChain chain;
		const void*                   cb = &command;
		CHECK(!command.Dispatch(W, true));
		chain.Note(cb, false, writer, true);
		CHECK(command.overlap_open);
		Prefill(command, F);
		CHECK(!command.overlap_open);                    // the chain ended
		CHECK(command.PendingOrdersTransferBeforeShader()); // the barrier is pending
		CHECK(!chain.MustBreak(cb, reader, true)); // the gate alone would not have broken it
		const bool overlap = command.Dispatch(R, storage_writes);
		CHECK(!overlap); // TakeDispatchOverlap kept the pending barrier
		chain.Note(cb, overlap, reader, true);
		CHECK(chain.Size() == reader.size()); // a new chain starts at the reader
		CHECK(ReaderAfterFill(command.timeline, F, R));
	}
	// Two prefills of one dispatch (an HTILE and a CMASK binding): both before the reader.
	{
		CommandModel command;
		CHECK(!command.Dispatch(W, true));
		command.Fill(F);
		command.Fill(F + 1);
		MetaReadState::OrderReaderAfterPrefill(
		    command, [&command] { command.RequestMemoryBarrier(Upload, true); });
		CHECK(!command.Dispatch(R, false));
		CHECK(ReaderAfterFill(command.timeline, F, R));
		CHECK(ReaderAfterFill(command.timeline, F + 1, R));
	}

	// Mutant: the fill recorded after the reader's dispatch.
	{
		CommandModel command;
		CHECK(!command.Dispatch(W, true));
		CHECK(command.Dispatch(R, true));
		Prefill(command, F);
		CHECK(!ReaderAfterFill(command.timeline, F, R));
	}
	// Mutant: a fill without its post barrier and without the reader barrier, read by a dispatch
	// without storage writes (no hazard barrier of its own): nothing orders the fill before it.
	{
		CommandModel command;
		command.fill_post_barrier = false;
		CHECK(!command.Dispatch(W, true));
		command.Fill(F);
		command.BreakDispatchOverlap();
		CHECK(!command.Dispatch(R, false));
		CHECK(!ReaderAfterFill(command.timeline, F, R));
	}
	// The explicit reader barrier alone (fill without its post barrier) is enough.
	{
		CommandModel command;
		command.fill_post_barrier = false;
		CHECK(!command.Dispatch(W, true));
		Prefill(command, F);
		CHECK(!command.Dispatch(R, false));
		CHECK(ReaderAfterFill(command.timeline, F, R));
	}
}

} // namespace

int main() {
	ParseChecks();
	TargetChecks();
	OverlapModelChecks();
	std::printf("cs_prefill_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
