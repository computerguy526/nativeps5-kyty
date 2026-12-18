// psm_deadrt: the proof that a render-target store is dead (DeadByNext) and the census of where stores go
// (Ledger), on synthetic pass sequences. No GPU, no game data.
#include "graphics/psm/psm_deadrt.h"
#include "psm_test.h"

#include <vector>

using namespace Libs::Graphics::Psm::DeadRt;

namespace {

int g_tex[8]; // stand-ins for textures: only their addresses matter
const void* T(int i) { return &g_tex[i]; }

Sub S(int tex, uint32_t w = 256, uint32_t h = 256, uint32_t level = 0, uint32_t layer = 0, uint32_t layers = 1) {
	return {T(tex), level, layer, layers, w, h};
}

bool Dead(const Sub& stored, std::vector<Next> next, std::vector<const void*> sampled = {}, bool complete = true) {
	return DeadByNext(stored, next, sampled, complete);
}

constexpr int Targets = 0, Clear = 1, Compute = 3, Blit = 4, Resolve = 8;

} // namespace

// --- the proof ---------------------------------------------------------------------------------------

PSM_TEST(proof_next_pass_clears_or_does_not_load) {
	PSM_CHECK(Dead(S(0), {{S(0), Load::Clear}}));
	PSM_CHECK(Dead(S(0), {{S(0), Load::DontCare}}));
	PSM_CHECK(!Dead(S(0), {{S(0), Load::Load}}));         // loaded: the store is read
	PSM_CHECK(!Dead(S(0), {{S(1), Load::Clear}}));        // another texture
	PSM_CHECK(!Dead(S(0), {}));                           // nothing of it in the next pass
	PSM_CHECK(Dead(S(0), {{S(1), Load::Load}, {S(0), Load::Clear}}));
}

PSM_TEST(proof_partial_regions_keep_the_store) {
	PSM_CHECK(!Dead(S(0, 256, 256), {{S(0, 128, 256), Load::Clear}})); // narrower render area
	PSM_CHECK(!Dead(S(0, 256, 256), {{S(0, 256, 255), Load::Clear}}));
	PSM_CHECK(Dead(S(0, 128, 128), {{S(0, 256, 256), Load::Clear}}));  // a larger area covers it
	PSM_CHECK(!Dead(S(0, 256, 256, 1), {{S(0, 256, 256, 0), Load::Clear}})); // another level
	PSM_CHECK(!Dead(S(0, 256, 256, 0, 2), {{S(0, 256, 256, 0, 1), Load::Clear}})); // another slice
	PSM_CHECK(Dead(S(0, 256, 256, 0, 2), {{S(0, 256, 256, 0, 0, 4), Load::Clear}})); // layered over it
	PSM_CHECK(!Dead(S(0, 256, 256, 0, 0, 4), {{S(0, 256, 256, 0, 0, 2), Load::Clear}})); // half the slices
	PSM_CHECK(!Dead(S(0, 256, 256, 0, 2, 4), {{S(0, 256, 256, 0, 3, 4), Load::Clear}}));
}

PSM_TEST(proof_any_overlapping_load_keeps_it) {
	// (Metal takes a texture once; the proof does not count on it.)
	PSM_CHECK(!Dead(S(0), {{S(0), Load::Clear}, {S(0), Load::Load}}));
	PSM_CHECK(!Dead(S(0, 256, 256, 0, 0, 2), {{S(0, 256, 256, 0, 0, 2), Load::Clear}, {S(0, 256, 256, 0, 1, 1), Load::Load}}));
	// A load of another level of the same texture does not read this piece.
	PSM_CHECK(Dead(S(0), {{S(0), Load::Clear}, {S(0, 128, 128, 1), Load::Load}}));
}

PSM_TEST(proof_sampling_by_the_next_draw_keeps_it) {
	PSM_CHECK(!Dead(S(0), {{S(0), Load::Clear}}, {T(0)}));
	PSM_CHECK(Dead(S(0), {{S(0), Load::Clear}}, {T(1), T(2)}));
	PSM_CHECK(!Dead(S(0), {{S(0), Load::Clear}}, {}, false)); // the list overflowed: not known
	PSM_CHECK(!Dead({}, {{{}, Load::Clear}}));                // no texture
}

PSM_TEST(proof_depth_and_stencil_are_separate_planes) {
	// Depth cleared, stencil loaded (DB_RENDER_CONTROL clears only depth): the stencil store stays.
	const Sub depth = S(2), stencil = S(3);
	const std::vector<Next> next {{depth, Load::Clear}, {stencil, Load::Load}};
	PSM_CHECK(Dead(depth, next));
	PSM_CHECK(!Dead(stencil, next));
}

PSM_TEST(proof_msaa_texture_is_its_own_piece) {
	// A multisample target and its resolve destination are two textures; a clear of the destination says
	// nothing of the multisample one, whose store the resolve reads.
	PSM_CHECK(!Dead(S(4), {{S(5), Load::Clear}}));
	PSM_CHECK(Dead(S(4), {{S(4), Load::Clear}}));
}

// --- the census --------------------------------------------------------------------------------------

PSM_TEST(census_store_overwritten_by_the_next_pass) {
	Ledger l;
	l.Stored(S(0), 1000, Targets, true, false);
	l.Attached(S(0), Load::Clear);
	const auto& c = l.Get();
	PSM_EQ(c.stores, 1u);
	PSM_EQ(c.dead_next_bytes, 1000u);
	PSM_EQ(c.next_by_reason[Targets], 1000u);
	PSM_EQ(c.dead_later, 0u);
	PSM_EQ(c.broken, 0u);
	PSM_EQ(l.Waiting(), 0u);
}

PSM_TEST(census_store_overwritten_later) {
	Ledger l;
	l.Stored(S(0), 1000, Compute, false, false);
	l.Attached(S(1), Load::Load); // another texture in between
	l.Read(T(2));
	l.Attached(S(0), Load::DontCare);
	PSM_EQ(l.Get().dead_later_bytes, 1000u);
	PSM_EQ(l.Get().later_by_reason[Compute], 1000u);
	PSM_EQ(l.Get().live, 0u);
}

PSM_TEST(census_sampling_in_a_later_pass_is_a_read) {
	Ledger l;
	l.Stored(S(0), 1000, Targets, false, false);
	l.Read(T(0)); // a later draw or dispatch samples it
	l.Attached(S(0), Load::Clear);
	PSM_EQ(l.Get().live_bytes, 1000u);
	PSM_EQ(l.Get().dead_later, 0u);
}

PSM_TEST(census_readback_copy_and_resolve_are_reads) {
	Ledger l;
	l.Stored(S(0), 100, Blit, false, false);
	l.Read(T(0)); // published to guest memory for the CPU / a buffer read
	l.Stored(S(1), 200, Resolve, false, false);
	l.Read(T(1)); // a resolve or copy takes it
	l.Stored(S(2), 300, Targets, false, false);
	l.Attached(S(2), Load::Load); // the next pass loads it
	PSM_EQ(l.Get().live_bytes, 600u);
	PSM_EQ(l.Get().live, 3u);
}

PSM_TEST(census_partial_overwrite_waits_for_the_rest) {
	Ledger l;
	l.Stored(S(0, 256, 256), 1000, Targets, false, false);
	l.Attached(S(0, 128, 128), Load::Clear); // a part: the rest may still be read
	PSM_EQ(l.Waiting(), 1u);
	l.Attached(S(0, 256, 256), Load::Clear);
	PSM_EQ(l.Get().dead_later_bytes, 1000u);
	// A smaller store of an overlapping piece, after a partial clear: the older one counts as read.
	l.Stored(S(1, 256, 256), 10, Targets, false, false);
	l.Attached(S(1, 128, 128), Load::Clear);
	l.Stored(S(1, 128, 128), 5, Targets, false, false);
	PSM_EQ(l.Get().live_bytes, 10u);
}

PSM_TEST(census_levels_and_slices_are_apart) {
	Ledger l;
	l.Stored(S(0, 256, 256, 0), 100, Targets, false, false);
	l.Stored(S(0, 128, 128, 1), 25, Targets, false, false);
	l.Attached(S(0, 128, 128, 1), Load::Load); // level 1 read
	l.Attached(S(0, 256, 256, 0), Load::Clear); // level 0 overwritten
	PSM_EQ(l.Get().live_bytes, 25u);
	PSM_EQ(l.Get().dead_later_bytes, 100u);
	l.Stored(S(1, 64, 64, 0, 0, 1), 1, Targets, false, false);
	l.Stored(S(1, 64, 64, 0, 1, 1), 1, Targets, false, false);
	l.Attached(S(1, 64, 64, 0, 0, 2), Load::DontCare); // both slices at once
	PSM_EQ(l.Get().dead_later, 3u);
}

PSM_TEST(census_freed_texture) {
	Ledger l;
	l.Stored(S(0), 7, Clear, false, false);
	l.Dropped(T(0));
	PSM_EQ(l.Get().dropped_bytes, 7u);
	PSM_EQ(l.Waiting(), 0u);
}

PSM_TEST(census_checks_the_proof) {
	Ledger l;
	// Proved dead and acted on, then read before anything overwrote it: the census says so.
	l.Stored(S(0), 50, Targets, true, true);
	l.Read(T(0));
	PSM_EQ(l.Get().broken, 1u);
	PSM_EQ(l.Get().acted_bytes, 50u);
	// Proved dead, then dropped or overwritten: fine.
	l.Stored(S(1), 50, Targets, true, false);
	l.Dropped(T(1));
	l.Stored(S(2), 50, Targets, true, false);
	l.Attached(S(2), Load::Clear);
	PSM_EQ(l.Get().broken, 1u);
	PSM_EQ(l.Get().dead_next_bytes, 150u);
	// Proved dead, but the next pass loaded it after all.
	l.Stored(S(3), 50, Targets, true, false);
	l.Attached(S(3), Load::Load);
	PSM_EQ(l.Get().broken, 2u);
}

PSM_TEST(census_loads) {
	Ledger l;
	l.Loaded(100, false);
	l.Loaded(40, true);
	PSM_EQ(l.Get().loads, 2u);
	PSM_EQ(l.Get().load_bytes, 140u);
	PSM_EQ(l.Get().load_unused_bytes, 40u);
}

PSM_TEST(census_gives_up_when_too_much_waits) {
	Ledger l;
	static int many[Ledger::MaxWaiting + 1];
	for (auto& t: many) {
		l.Stored({&t, 0, 0, 1, 4, 4}, 1, Targets, false, false);
	}
	PSM_EQ(l.Waiting(), 0u);
	PSM_EQ(l.Get().open, static_cast<uint64_t>(Ledger::MaxWaiting + 1));
	l.Stored(S(0), 1, Targets, false, false);
	PSM_EQ(l.Waiting(), 1u);
}

// --- the learned rule (NPS5_PSM_DEADRT_LEARN) ----------------------------------------------------------

namespace {
// One frame of a piece that a later pass overwrites (cleared) before anything reads it.
void DeadFrame(Ledger& l, int tex, bool left_out = false) {
	l.Stored(S(tex), 10, Targets, false, false, left_out);
	l.Attached(S(tex), Load::Clear);
}
} // namespace

PSM_TEST(learn_off_never_predicts) {
	Ledger l;
	for (int i = 0; i < 100; i++) {
		DeadFrame(l, 0);
	}
	PSM_CHECK(!l.PredictDead(S(0)));
	PSM_EQ(l.Get().dead_later, 100u);
}

PSM_TEST(learn_predicts_after_n_dead_in_a_row) {
	Ledger l;
	l.SetLearn(3);
	DeadFrame(l, 0);
	DeadFrame(l, 0);
	PSM_CHECK(!l.PredictDead(S(0)));
	DeadFrame(l, 0);
	PSM_CHECK(l.PredictDead(S(0)));
	PSM_CHECK(!l.PredictDead(S(1)));            // another texture
	PSM_CHECK(!l.PredictDead(S(0, 128, 256)));  // another render area of it: another piece
	PSM_CHECK(!l.PredictDead(S(0, 256, 256, 1))); // another level
}

PSM_TEST(learn_a_piece_read_once_is_never_predicted) {
	Ledger l;
	l.SetLearn(2);
	l.Stored(S(0), 10, Targets, false, false);
	l.Read(T(0)); // read first: needed
	for (int i = 0; i < 10; i++) {
		DeadFrame(l, 0);
	}
	PSM_CHECK(!l.PredictDead(S(0)));
	PSM_EQ(l.Get().banned, 1u);
	PSM_EQ(l.Get().learned_broken, 0u); // (nothing was left out)
}

PSM_TEST(learn_a_wrong_prediction_counts_and_bans) {
	Ledger l;
	l.SetLearn(2);
	DeadFrame(l, 0);
	DeadFrame(l, 0);
	PSM_CHECK(l.PredictDead(S(0)));
	// Left out on the prediction, then loaded by the next pass: one wrong read.
	l.Stored(S(0), 10, Targets, false, false, true);
	l.Attached(S(0), Load::Load);
	PSM_EQ(l.Get().learned, 1u);
	PSM_EQ(l.Get().learned_bytes, 10u);
	PSM_EQ(l.Get().learned_broken, 1u);
	PSM_EQ(l.Get().broken, 0u); // (the proof's own check is apart)
	PSM_CHECK(!l.PredictDead(S(0)));
	for (int i = 0; i < 10; i++) {
		DeadFrame(l, 0);
	}
	PSM_CHECK(!l.PredictDead(S(0))); // banned for good
}

PSM_TEST(learn_right_predictions_keep_it_on) {
	Ledger l;
	l.SetLearn(2);
	DeadFrame(l, 0);
	DeadFrame(l, 0);
	for (int i = 0; i < 5; i++) {
		PSM_CHECK(l.PredictDead(S(0)));
		DeadFrame(l, 0, true);
	}
	PSM_EQ(l.Get().learned, 5u);
	PSM_EQ(l.Get().learned_broken, 0u);
	PSM_CHECK(l.PredictDead(S(0)));
}

PSM_TEST(learn_dropped_and_open_teach_nothing) {
	Ledger l;
	l.SetLearn(1);
	l.Stored(S(0), 10, Targets, false, false);
	l.Dropped(T(0));
	PSM_CHECK(!l.PredictDead(S(0)));
	DeadFrame(l, 0);
	PSM_CHECK(l.PredictDead(S(0)));
}

PSM_TEST(learn_proved_stores_do_not_teach) {
	Ledger l;
	l.SetLearn(1);
	l.Stored(S(0), 10, Targets, true, true);
	l.Attached(S(0), Load::Clear);
	PSM_CHECK(!l.PredictDead(S(0))); // proved stores are the proof's business
}

PSM_TEST_MAIN()
