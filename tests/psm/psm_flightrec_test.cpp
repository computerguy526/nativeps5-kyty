// psm_flightrec.h: the psm events' words and how they reach the flight recorder's rings (light: counted only for the
// per-draw kinds; verbose: recorded). Synthetic values only.
// psm-src: src/common/flightRec.cpp
#include "psm_test.h"

#include "graphics/psm/psm_flightrec.h"

#include <atomic>
#include <cstdlib>
#include <thread>

using namespace Libs::Graphics::Psm;

namespace {

uint64_t Head() {
	return FlightRec::Detail::t_ring != nullptr ? FlightRec::Detail::t_ring->head.load() : 0;
}
const FlightRec::Record& Last() {
	auto* r = FlightRec::Detail::t_ring;
	return r->rec[(r->head.load() - 1) & r->mask];
}
uint32_t Count(FlightRec::Ev e) {
	return FlightRec::Detail::g_count[e].load();
}

} // namespace

PSM_TEST(pack_words) {
	PSM_CHECK(Fr::PackEncoder(Fr::KindRender, 7) == (1u | (7u << 8)));
	const uint64_t size = Fr::PackSize(115, 1440, 810);
	PSM_CHECK((size >> 32) == 115 && ((size >> 16) & 0xffff) == 1440 && (size & 0xffff) == 810);
	PSM_CHECK(Fr::PackSize(1, 70000, 5) >> 16 == ((1ull << 16) | 0xffffu)); // width saturates, format intact
	uint8_t codes[10] = {2, 1, 0, 0, 0, 0, 0, 0, 1, 2};
	const uint64_t loads = Fr::PackLoads(codes, 4);
	PSM_CHECK(Fr::LoadOf(loads, 0) == 2 && Fr::LoadOf(loads, 1) == 1 && Fr::LoadOf(loads, 2) == 0);
	PSM_CHECK(Fr::LoadOf(loads, 8) == 1 && Fr::LoadOf(loads, 9) == 2 && (loads >> 24) == 4);
	PSM_CHECK(Fr::LoadCode(0) == 0 && Fr::LoadCode(1) == 1 && Fr::LoadCode(2) == 2 && Fr::LoadCode(7) == 0);
	const uint64_t e = Fr::PackEncoders(3, 70000, 2, 9);
	PSM_CHECK((e & 0xffff) == 3 && ((e >> 16) & 0xffff) == 0xffff && ((e >> 32) & 0xffff) == 2 && (e >> 48) == 9);
	PSM_CHECK(Fr::PackStatus(5, -1, true) == (5u | (1ull << 31)));
	PSM_CHECK(((Fr::PackStatus(5, 2, true) >> 8) & 0x7fffff) == 3); // code + 1 (0: no error object)
	const uint64_t g = Fr::PackGroups(1, 2, 3);
	PSM_CHECK((g & 0x1fffff) == 1 && ((g >> 21) & 0x1fffff) == 2 && (g >> 42) == 3);
	PSM_CHECK(Fr::PackWaits(2, 1500) == (2u | (1500ull << 16)));
}

PSM_TEST(off_records_nothing) {
	// The recorder off (the public default): every hook is a no-op. (g_on 0 = Init ran and said off.)
	FlightRec::Detail::g_on.store(0);
	const uint32_t before = Count(FlightRec::EvPsmCommit);
	Fr::Commit(1, 1, Fr::CauseFrame);
	Fr::Draw(1, 2, 3, 4);
	PSM_CHECK(Count(FlightRec::EvPsmCommit) == before);
	PSM_CHECK(!FlightRec::On());
}

PSM_TEST(verbose_and_light) {
	setenv("KYTY_FLIGHTREC", "2", 1);
	setenv("KYTY_FLIGHTREC_EXIT", "0", 1);
	setenv("KYTY_FLIGHTREC_DIR", "/tmp", 1);
	FlightRec::Detail::g_on.store(-1);
	if (!FlightRec::On()) {
		std::printf("recorder init refused (once-per-process init already ran): skipped\n");
		return;
	}
	// Verbose: an encoder and a draw are records.
	Fr::Encoder(Fr::KindRender, 1, Fr::PackSize(80, 64, 32), 0, 10);
	PSM_CHECK(Last().ev == FlightRec::EvPsmEncoder && (Last().a[1] & 0xffff) == 32 && Last().a[3] == 10);
	Fr::Draw(0xaaaa, 0xbbbb, 6, 1);
	PSM_CHECK(Last().ev == FlightRec::EvDraw && Last().a[0] == 0xaaaa && Last().a[1] == 0xbbbb);
	PSM_CHECK(((Last().a[2] >> 8) & 0x7fffff) == 6 && (Last().a[2] & 0xff) == 2);
	Fr::Commit(5, 9, Fr::CausePresent);
	PSM_CHECK(Last().ev == FlightRec::EvPsmCommit && Last().a[0] == 5 && (Last().a[2] & 0xffff) == 1 && Last().a[3] == 2);
	PSM_CHECK(Fr::OpenCb().render == 0); // reset for the next command buffer
	// Light: the per-encoder/per-draw kinds are only counted, the frame line and long waits are records.
	FlightRec::Detail::g_level.store(1);
	const uint64_t head = Head();
	const uint32_t draws = Count(FlightRec::EvDraw);
	Fr::Encoder(Fr::KindCompute, 2);
	Fr::Draw(1, 2, 3, 4);
	Fr::Fill(0x1000, 64, 0, Fr::FillEncoded);
	PSM_CHECK(Head() == head);
	PSM_CHECK(Count(FlightRec::EvDraw) == draws + 1);
	Fr::Wait(0, 10, 1, 0); // short: counted in the tally only
	PSM_CHECK(Head() == head);
	Fr::Wait(2, 2500, 7, 6); // long: a record
	PSM_CHECK(Head() == head + 1 && Last().ev == FlightRec::EvPsmWait && Last().a[0] == 3 && Last().a[1] == 2500);
	Fr::Present(42);
	// EvPsmFrame, then the recorder's own EvPresent (NotePresent)
	auto*                    r     = FlightRec::Detail::t_ring;
	const FlightRec::Record& frame = r->rec[(r->head.load() - 2) & r->mask];
	PSM_CHECK(frame.ev == FlightRec::EvPsmFrame && frame.a[0] == 42);
	PSM_CHECK(((frame.a[1] >> 16) & 0xffff) == 1);        // one compute encoder in the frame (light counted it)
	PSM_CHECK((frame.a[2] & 0xffffffff) == 2);            // two draws in the frame (one verbose, one light)
	PSM_CHECK((frame.a[3] & 0xffff) == 2 && (frame.a[3] >> 16) == 2510); // two waits, 2510 us
	PSM_CHECK(Last().ev == FlightRec::EvPresent);
	PSM_CHECK(Fr::FrameTally().draws == 0 && Fr::FrameTally().waits.load() == 0);
	// The completion thread's event goes to the shared ring (no ring of its own).
	const uint32_t done = Count(FlightRec::EvPsmComplete);
	Fr::Complete(5, 1200, 4, -1, false, 3000);
	PSM_CHECK(Count(FlightRec::EvPsmComplete) == done + 1);
	FlightRec::Detail::g_level.store(2);
}

// rcreview 12-15: the draw stage counts draws (NPS5_PSM_THREADS) while the recording thread presents (takes and resets the tally):
// no count is lost or torn. Old plain integers lost increments here (and TSan named the race).
PSM_TEST(tally_counts_survive_a_concurrent_present) {
	FlightRec::Detail::g_on.store(-1);
	if (!FlightRec::On()) {
		return;
	}
	FlightRec::Detail::g_level.store(1); // light: counted, no record per draw
	auto& f = Fr::FrameTally();
	(void)Fr::TakeCount(f.draws);
	constexpr uint64_t N = 400000;
	std::atomic<bool>  done {false};
	std::thread        stage([&] {
		for (uint64_t i = 0; i < N; i++) {
			Fr::Draw(1, 2, 3, 4);
		}
		done.store(true);
	});
	uint64_t seen = 0;
	while (!done.load()) {
		seen += Fr::TakeCount(f.draws); // what Present does
	}
	stage.join();
	seen += Fr::TakeCount(f.draws);
	PSM_EQ(seen, N);
	FlightRec::Detail::g_level.store(2);
}

PSM_TEST_MAIN()
