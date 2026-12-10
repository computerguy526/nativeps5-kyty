// CPU reads of memory that the GPU may store into through guest pointers (psm_pointer_reads.h), CPU only.

#include "graphics/psm/psm_pointer_reads.h"
#include "psm_test.h"

#include <map>

using Libs::Graphics::Psm::PointerReads;

namespace {
constexpr uint64_t Record = 0x500001000;

// A read of `address` in `frame`: waits as told; the GPU changes the bytes from `before` to `after`.
bool ReadOnce(PointerReads& reads, uint64_t address, uint64_t frame, uint64_t before, uint64_t after) {
	const bool wait = reads.Ask(address, 20, before, /*tick*/ frame, frame);
	if (wait) {
		reads.Waited(address, before, after);
	}
	return wait;
}
} // namespace

// Nothing writes the record: the first reads wait, then none does.
PSM_TEST(pointer_reads_probation_ends) {
	PointerReads reads;
	PSM_CHECK(reads.WouldWait(Record));
	uint32_t waits = 0;
	for (uint64_t frame = 1; frame <= 100; frame++) {
		waits += ReadOnce(reads, Record, frame, 7, 7) ? 1 : 0;
		reads.Check(frame, [](uint64_t, uint64_t) { return uint64_t {7}; });
	}
	PSM_EQ(waits, PointerReads::Probation);
	PSM_CHECK(!reads.WouldWait(Record));
	PSM_EQ(reads.GetStats().missed, 0u);
}

// The GPU writes it every frame: every read waits.
PSM_TEST(pointer_reads_written_waits) {
	PointerReads reads;
	for (uint64_t frame = 1; frame <= 200; frame++) {
		PSM_CHECK(ReadOnce(reads, Record, frame, frame, frame + 1));
	}
	PSM_CHECK(reads.WouldWait(Record + 64)); // the page
}

// A page that only later becomes one the GPU writes: one stale read, then they wait.
PSM_TEST(pointer_reads_stale_read_is_found) {
	PointerReads reads;
	uint64_t     frame = 1;
	for (; frame <= 10; frame++) {
		(void)ReadOnce(reads, Record, frame, 7, 7);
		reads.Check(frame, [](uint64_t, uint64_t) { return uint64_t {7}; });
	}
	PSM_CHECK(!ReadOnce(reads, Record, frame, 7, 8)); // early
	reads.Check(frame - 1, [](uint64_t, uint64_t) { return uint64_t {8}; }); // not done yet
	PSM_CHECK(reads.HasEarly());
	PSM_EQ(reads.GetStats().missed, 0u);
	reads.Check(frame, [](uint64_t address, uint64_t size) { return address == Record && size == 20 ? uint64_t {8} : uint64_t {7}; });
	PSM_CHECK(!reads.HasEarly());
	PSM_EQ(reads.GetStats().missed, 1u);
	PSM_CHECK(ReadOnce(reads, Record, frame + 1, 8, 9));
}

// A page marked wrongly is let go after enough waits that changed nothing.
PSM_TEST(pointer_reads_forgets) {
	PointerReads reads;
	(void)ReadOnce(reads, Record, 1, 1, 2);
	uint64_t waits = 0;
	for (uint64_t frame = 2; frame <= 300; frame++) {
		waits += ReadOnce(reads, Record, frame, 2, 2) ? 1 : 0;
		reads.Check(frame, [](uint64_t, uint64_t) { return uint64_t {2}; });
	}
	PSM_EQ(waits, PointerReads::Forget);
	PSM_EQ(reads.GetStats().forgotten, 1u);
}

// Many new pages in one frame: few of them wait.
PSM_TEST(pointer_reads_frame_budget) {
	PointerReads reads;
	uint32_t     waits = 0;
	for (uint64_t i = 0; i < 100; i++) {
		waits += ReadOnce(reads, Record + i * 4096, 5, 3, 3) ? 1 : 0;
	}
	PSM_EQ(waits, PointerReads::FrameWaits);
	// Bounded: neither list grows without end.
	for (uint64_t i = 0; i < 3 * PointerReads::MaxPages; i++) {
		(void)ReadOnce(reads, Record + i * 4096, 6 + i, 3, 3);
	}
	PSM_CHECK(reads.GetStats().early > 0);
}

PSM_TEST_MAIN()
