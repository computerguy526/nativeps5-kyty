// NPS5_PSM_HOLD_ACROSS decisions (src/graphics/psm/psm_hold_logic.h) on synthetic op streams: made-up addresses and
// image identities, no Metal. A dispatch is held with the ranges and images it uses; a pass begins with attachments;
// the pass may begin with the dispatches still held only when nothing it attaches is theirs.
#include "graphics/psm/psm_hold_logic.h"
#include "psm_test.h"

#include <cstdint>
#include <vector>

using namespace Libs::Graphics::Psm::HoldLogic;

namespace {

struct Range {
	uint64_t begin = 0, end = 0;
	bool     write = false;
};
struct ImageUse {
	const void* image = nullptr;
	bool        write = false;
};
struct Attach {
	const void* image;
	uint64_t    address, bytes;
};
struct Dispatch {
	std::vector<Range>    ranges;
	std::vector<ImageUse> images;
};

// What a stream of dispatches and pass begins does: the held set, how many times it was flushed at a pass begin and
// how many dispatches went into each flush (one compute encoder per flush).
struct Model {
	uint32_t              across = 0;
	std::vector<Range>    ranges;
	std::vector<ImageUse> images;
	size_t                held = 0, flushes = 0, encoders = 0, pass_flushes = 0;

	void Flush() {
		if (held != 0) {
			flushes++;
			encoders++;
		}
		held = 0;
		ranges.clear();
		images.clear();
	}
	void Dispatch(const struct Dispatch& d) {
		if (held >= Cap(across)) {
			Flush();
		}
		held++;
		ranges.insert(ranges.end(), d.ranges.begin(), d.ranges.end());
		images.insert(images.end(), d.images.begin(), d.images.end());
	}
	void Pass(std::initializer_list<Attach> attachments) {
		if (held == 0) {
			return;
		}
		bool clear = across != 0;
		for (const auto& a: attachments) {
			clear = clear && ClearOfAttachment(ranges, images, a.image, a.address, a.bytes);
		}
		if (!clear) {
			pass_flushes++;
			Flush();
		}
	}
};

const int A = 1, B = 2, C = 3; // image identities

} // namespace

PSM_TEST(cap_is_16_until_the_word_asks_for_more) {
	PSM_CHECK(Cap(0) == 16);
	PSM_CHECK(Cap(8) == 16);
	PSM_CHECK(Cap(16) == 16);
	PSM_CHECK(Cap(32) == 32);
	PSM_CHECK(Cap(64) == 64);
}

PSM_TEST(unrelated_attachment_is_clear) {
	std::vector<Range>    r = {{0x1000, 0x2000, true}, {0x8000, 0x9000, false}};
	std::vector<ImageUse> i = {{&A, true}};
	PSM_CHECK(ClearOfAttachment(r, i, &B, 0x100000, 0x4000));
	PSM_CHECK(ClearOfAttachment(r, i, &B, 0x2000, 0x6000)); // ends where the next begins: no overlap
	PSM_CHECK(ClearOfAttachment(r, i, &B, 0, 0x1000));
}

PSM_TEST(same_image_is_not_clear_read_or_write) {
	std::vector<Range>    none;
	std::vector<ImageUse> read  = {{&A, false}};
	std::vector<ImageUse> write = {{&A, true}};
	PSM_CHECK(!ClearOfAttachment(none, read, &A, 0x100000, 0x4000));
	PSM_CHECK(!ClearOfAttachment(none, write, &A, 0x100000, 0x4000));
	PSM_CHECK(ClearOfAttachment(none, write, &B, 0x100000, 0x4000));
}

PSM_TEST(overlapping_bytes_are_not_clear_even_for_other_images) {
	std::vector<Range>    r = {{0x5000, 0x6000, false}}; // a held dispatch only reads these bytes: a pass writes them
	std::vector<ImageUse> none;
	PSM_CHECK(!ClearOfAttachment(r, none, &B, 0x5800, 0x100));
	PSM_CHECK(!ClearOfAttachment(r, none, &B, 0x4000, 0x1800));
	PSM_CHECK(!ClearOfAttachment(r, none, &B, 0x5fff, 0x10));
	PSM_CHECK(ClearOfAttachment(r, none, &B, 0x6000, 0x10));
	PSM_CHECK(ClearOfAttachment(r, none, &B, 0x4000, 0x1000));
}

PSM_TEST(unknown_size_is_a_doubt) {
	std::vector<Range>    none;
	std::vector<ImageUse> noimg;
	PSM_CHECK(!ClearOfAttachment(none, noimg, &B, 0x5000, 0));
}

PSM_TEST(empty_held_set_is_clear_for_a_known_size) {
	std::vector<Range>    none;
	std::vector<ImageUse> noimg;
	PSM_CHECK(ClearOfAttachment(none, noimg, &B, 0x5000, 1));
}

// The shape of the frame that this is for: a dispatch, a pass on the same targets, again and again.
PSM_TEST(alternating_dispatch_and_pass_makes_one_encoder_when_independent) {
	Model m {.across = 32};
	for (uint64_t k = 0; k < 120; k++) {
		const uint64_t buffer = 0x10000 + k * 0x100;
		m.Dispatch({{{buffer, buffer + 0x40, true}}, {}});
		m.Pass({{&A, 0x800000, 0x400000}});
	}
	m.Flush();
	PSM_CHECK(m.pass_flushes == 0);
	PSM_CHECK(m.encoders == 120 / 32 + 1); // 32 per encoder, the last holds 24
}

PSM_TEST(word_off_flushes_at_every_pass_begin_as_before) {
	Model m {.across = 0};
	for (uint64_t k = 0; k < 20; k++) {
		m.Dispatch({{{0x10000 + k * 0x100, 0x10040 + k * 0x100, true}}, {}});
		m.Pass({{&A, 0x800000, 0x400000}});
	}
	PSM_CHECK(m.pass_flushes == 20);
	PSM_CHECK(m.encoders == 20);
}

PSM_TEST(a_dispatch_that_writes_the_next_target_is_encoded_before_that_pass) {
	Model m {.across = 32};
	m.Dispatch({{}, {{&C, true}}}); // writes image C
	m.Pass({{&A, 0x800000, 0x400000}});
	PSM_CHECK(m.pass_flushes == 0 && m.held == 1);
	m.Pass({{&C, 0x900000, 0x400000}}); // draws into C: the dispatch goes first
	PSM_CHECK(m.pass_flushes == 1 && m.held == 0);
}

PSM_TEST(a_dispatch_that_reads_the_next_target_is_encoded_before_that_pass) {
	Model m {.across = 32};
	m.Dispatch({{}, {{&C, false}}}); // samples C as it is now: a pass must not change it first
	m.Pass({{&A, 0x800000, 0x400000}});
	PSM_CHECK(m.pass_flushes == 0);
	m.Pass({{&C, 0x900000, 0x400000}});
	PSM_CHECK(m.pass_flushes == 1);
}

PSM_TEST(a_buffer_that_lies_in_the_next_target_memory_is_a_hazard) {
	Model m {.across = 32};
	m.Dispatch({{{0x900000, 0x900100, true}}, {}}); // a buffer view of what a pass then renders into
	m.Pass({{&A, 0x200000, 0x100000}});
	PSM_CHECK(m.pass_flushes == 0);
	m.Pass({{&B, 0x400000, 0x200000}, {&C, 0x8f0000, 0x20000}});
	PSM_CHECK(m.pass_flushes == 1);
}

PSM_TEST(any_attachment_of_the_pass_counts) {
	Model m {.across = 32};
	m.Dispatch({{}, {{&C, true}}});
	m.Pass({{&A, 0x800000, 0x400000}, {&B, 0xa00000, 0x400000}, {&C, 0xc00000, 0x400000}}); // the third one
	PSM_CHECK(m.pass_flushes == 1);
}

// Held ones are encoded in the order they were recorded: a flush takes them all, never a part.
PSM_TEST(flush_takes_every_held_dispatch) {
	Model m {.across = 32};
	for (int k = 0; k < 5; k++) {
		m.Dispatch({{{0x10000u + 0x100u * k, 0x10040u + 0x100u * k, true}}, {}});
	}
	m.Dispatch({{}, {{&C, true}}});
	PSM_CHECK(m.held == 6);
	m.Pass({{&C, 0x900000, 0x400000}});
	PSM_CHECK(m.held == 0 && m.encoders == 1 && m.pass_flushes == 1);
}

// Brute force: the decision agrees with a plain overlap test on random sets.
PSM_TEST(agrees_with_brute_force_on_random_sets) {
	uint64_t state = 0x9e3779b97f4a7c15ull;
	const auto next = [&]() { state ^= state << 13; state ^= state >> 7; state ^= state << 17; return state; };
	static const int ids[8] = {};
	for (int round = 0; round < 2000; round++) {
		std::vector<Range>    r;
		std::vector<ImageUse> im;
		for (uint64_t n = next() % 5; n != 0; n--) {
			const uint64_t b = (next() % 64) * 0x1000;
			r.push_back({b, b + (1 + next() % 4) * 0x1000, next() % 2 == 0});
		}
		for (uint64_t n = next() % 3; n != 0; n--) {
			im.push_back({&ids[next() % 8], next() % 2 == 0});
		}
		const void*    image   = &ids[next() % 8];
		const uint64_t address = (next() % 64) * 0x1000, bytes = (next() % 5) * 0x1000;
		bool expect = bytes != 0;
		for (const auto& i: im) expect = expect && i.image != image;
		for (const auto& x: r) expect = expect && !(address < x.end && x.begin < address + bytes);
		PSM_CHECK(ClearOfAttachment(r, im, image, address, bytes) == expect);
	}
}

PSM_TEST(write_queues_only_with_the_word_a_pass_and_label_size) {
	PSM_CHECK(MayQueueWrite(true, true, 4, 0));
	PSM_CHECK(MayQueueWrite(true, true, 8, 0));
	PSM_CHECK(!MayQueueWrite(false, true, 4, 0)); // word off: as before
	PSM_CHECK(!MayQueueWrite(true, false, 4, 0)); // no pass open: the compute encoder is the one that is open or wanted anyway
	PSM_CHECK(MayQueueWrite(true, true, 16, 0));  // a query's counter pair
	PSM_CHECK(!MayQueueWrite(true, true, 20, 0)); // data, not a label
	PSM_CHECK(!MayQueueWrite(true, true, 12 + 6, 0));
	PSM_CHECK(!MayQueueWrite(true, true, 0, 0));
	PSM_CHECK(!MayQueueWrite(true, true, 6, 0));
	PSM_CHECK(MayQueueWrite(true, true, 8, Queued - 2));
	PSM_CHECK(!MayQueueWrite(true, true, 8, Queued - 1));
	PSM_CHECK(MayQueueWrite(true, true, 16, Queued - 4));
	PSM_CHECK(!MayQueueWrite(true, true, 16, Queued - 3));
	PSM_CHECK(!MayQueueWrite(true, true, 4, Queued));
}

PSM_TEST(split_write_keeps_each_dword) {
	const uint32_t data[4] = {0xdeadbeef, 0x01020304, 7, 8};
	uint32_t       out[4]  = {};
	PSM_CHECK(SplitWrite(data, 4, out) == 1 && out[0] == 0xdeadbeef);
	PSM_CHECK(SplitWrite(data, 8, out) == 2 && out[0] == 0xdeadbeef && out[1] == 0x01020304);
	PSM_CHECK(SplitWrite(data, 16, out) == 4 && out[2] == 7 && out[3] == 8);
}

// The frame this is for: a one-draw pass, a label write, again and again on one target. Each write that cuts the pass
// costs a compute encoder and a pass; queued, the pass goes on and the writes come in one encoder at the commit.
PSM_TEST(a_stream_of_draws_and_writes_makes_one_pass_when_the_writes_queue) {
	for (const bool word: {false, true}) {
		size_t passes = 1, encoders = 0, queued = 0;
		bool   pass_open = true;
		for (int k = 0; k < 120; k++) {
			if (MayQueueWrite(word, pass_open, 4, queued)) {
				queued++;
			} else {
				pass_open = false; // the write is an encoder of its own and ends the pass
				encoders++;
			}
			if (!pass_open) { // the next draw begins a pass again
				pass_open = true;
				passes++;
			}
		}
		if (queued != 0) {
			encoders++; // the commit writes them
		}
		if (word) {
			PSM_CHECK(passes == 1 && encoders == 1 && queued == 120);
		} else {
			PSM_CHECK(passes == 121 && encoders == 120 && queued == 0);
		}
	}
}

PSM_TEST_MAIN()
