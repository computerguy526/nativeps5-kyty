// KYTY_DISPATCH_MERGE (src/graphics/psm/psm_merge.h) on synthetic data: the hash list, the run ranges (a dispatch joins
// only when nothing it writes meets the run and nothing it reads was written by the run), the run decisions, the table
// layout, and the MSL rewrite of a made-up kernel in SPIRV-Cross's form. No Metal, no game data.
#include "graphics/psm/psm_merge.h"
#include "psm_test.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace Libs::Graphics::Psm::Merge;

PSM_TEST(hash_list_parses_sorts_and_skips_bad_items) {
	const auto h = ParseHashes("bad108e74fb72e9f,0x00000000000000ab; zz12 ,1234567890abcdef1,ea9c786442013593 bad108e74fb72e9f");
	PSM_CHECK(h.size() == 3);
	PSM_CHECK(h[0] == 0xab);
	PSM_CHECK(h[1] == 0xbad108e74fb72e9full);
	PSM_CHECK(h[2] == 0xea9c786442013593ull);
	PSM_CHECK(Listed(h, 0xbad108e74fb72e9full));
	PSM_CHECK(!Listed(h, 0x1234));
	PSM_CHECK(ParseHashes(nullptr).empty());
	PSM_CHECK(ParseHashes("").empty());
	PSM_CHECK(ParseHashes("0").empty()); // 0 is no hash
}

PSM_TEST(range_union_merges_and_answers_overlaps) {
	RangeUnion u;
	PSM_CHECK(!u.Overlaps(0, 100));
	u.Add(100, 200);
	u.Add(300, 400);
	PSM_CHECK(u.Pieces() == 2);
	PSM_CHECK(!u.Overlaps(0, 100));  // touching is no overlap
	PSM_CHECK(!u.Overlaps(200, 300));
	PSM_CHECK(u.Overlaps(199, 201));
	PSM_CHECK(u.Overlaps(250, 301));
	PSM_CHECK(u.Overlaps(0, 1000));
	PSM_CHECK(!u.Overlaps(150, 150)); // empty
	u.Add(200, 300); // bridges both
	PSM_CHECK(u.Pieces() == 1);
	PSM_CHECK(u.Overlaps(399, 400));
	PSM_CHECK(!u.Overlaps(400, 500));
	u.Add(50, 60);
	u.Add(55, 120);
	PSM_CHECK(u.Pieces() == 1);
	PSM_CHECK(u.Overlaps(50, 51));
}

// The frame shape of the capture: one record block per dispatch at stride 0x1800, the written 16 bytes at +0x120,
// bindings inside the block overlapping each other; a second array at stride 0x300.
std::vector<Range> Record(uint64_t k) {
	const uint64_t b = 0x12100000000ull + k * 0x1800, a = 0x12200000000ull + k * 0x300;
	return {{b, b + 4712, false}, {b + 0x100, b + 0x400, false}, {b + 0x120, b + 0x130, true}, {a, a + 0x300, false}};
}

PSM_TEST(independent_records_join_a_run) {
	RunRanges run;
	for (uint64_t k = 0; k < 442; k++) {
		const auto r = Record(k);
		PSM_CHECK(run.Fits(r)); // (a dispatch's own bindings overlap each other: only the run's ranges count)
		run.Add(r);
	}
}

PSM_TEST(a_chain_through_a_buffer_cuts_the_run) {
	RunRanges run;
	run.Add(Record(0));
	// reads what dispatch 0 wrote
	PSM_CHECK(!run.Fits({{0x12100000000ull + 0x120, 0x12100000000ull + 0x124, false}}));
	// writes what dispatch 0 reads
	PSM_CHECK(!run.Fits({{0x12100000000ull + 0x200, 0x12100000000ull + 0x210, true}}));
	// writes what dispatch 0 wrote
	PSM_CHECK(!run.Fits({{0x12100000000ull + 0x120, 0x12100000000ull + 0x130, true}}));
	// reads what dispatch 0 only read
	PSM_CHECK(run.Fits({{0x12100000000ull, 0x12100000000ull + 0x100, false}}));
	run.Clear();
	PSM_CHECK(run.Fits({{0x12100000000ull + 0x120, 0x12100000000ull + 0x124, true}}));
}

PSM_TEST(cp_accesses_meet_the_run_only_on_its_ranges) {
	RunRanges run;
	for (uint64_t k = 0; k < 40; k++) run.Add(Record(k));
	const uint64_t b = 0x12100000000ull;
	// a read of what the run wrote, a write of what it read or wrote: encode first
	PSM_CHECK(run.Meets(b + 0x120, b + 0x124, false));
	PSM_CHECK(run.Meets(b + 0x200, b + 0x204, true));
	PSM_CHECK(run.Meets(b + 0x120, b + 0x130, true));
	PSM_CHECK(run.Meets(b + 0x11f, b + 0x121, false)); // straddles the start of a written range
	// a read of what the run only read; reads/writes elsewhere (indirect args, labels, user data): the run stays open
	PSM_CHECK(!run.Meets(b, b + 0x100, false));
	PSM_CHECK(!run.Meets(b + 0x130, b + 0x134, false)); // touches the end of a written range only
	PSM_CHECK(!run.Meets(0x13000000000ull, 0x13000000000ull + 12, false));
	PSM_CHECK(!run.Meets(0x13000000000ull, 0x13000000000ull + 12, true));
	PSM_CHECK(!run.Meets(b + 0x120, b + 0x120, true)); // empty access
	run.Clear();
	PSM_CHECK(!run.Meets(b + 0x120, b + 0x124, true));
}

PSM_TEST(decisions_follow_the_shape) {
	int        p = 0, q = 0;
	Shape      s;
	s.hash         = 0xbad108e74fb72e9full;
	s.pipeline     = &p;
	s.groups[0] = s.groups[1] = s.groups[2] = 1;
	s.direct       = true;
	s.plain        = true;
	s.merged_ready = true;
	Cut why        = Cut::Count;
	PSM_CHECK(Decide(s, true, 0, 0, nullptr, true, &why) == Step::Start);
	PSM_CHECK(Decide(s, true, 5, 5, &p, true, &why) == Step::Join);
	PSM_CHECK(Decide(s, false, 5, 5, &p, true, &why) == Step::Serial && why == Cut::Other); // not listed
	PSM_CHECK(Decide(s, true, 5, 5, &q, true, &why) == Step::CutStart && why == Cut::Shape); // another pipeline
	PSM_CHECK(Decide(s, true, 5, 5, &p, false, &why) == Step::CutStart && why == Cut::Ranges);
	PSM_CHECK(Decide(s, true, MostDispatches, MostDispatches, &p, true, &why) == Step::CutStart && why == Cut::Full);
	auto t = s;
	t.groups[0] = 3; // wolvk5: several groups join (bad108's g3 run)
	PSM_CHECK(Decide(t, true, 0, 0, nullptr, true, &why) == Step::Start);
	PSM_CHECK(Decide(t, true, 5, 12, &p, true, &why) == Step::Join);
	PSM_CHECK(Decide(t, true, 5, MostGroups - 3, &p, true, &why) == Step::Join);          // exactly fills the table
	PSM_CHECK(Decide(t, true, 5, MostGroups - 2, &p, true, &why) == Step::CutStart && why == Cut::Full); // would not fit
	t.groups[1] = 2;
	t.groups[2] = 2;
	PSM_CHECK(Decide(t, true, 5, 12, &p, true, &why) == Step::Join); // 3x2x2
	t = s;
	t.groups[0] = MostGroups + 1;
	PSM_CHECK(Decide(t, true, 0, 0, nullptr, true, &why) == Step::Serial); // more groups than a table holds
	t = s;
	t.groups[0] = 0;
	PSM_CHECK(Decide(t, true, 0, 0, nullptr, true, &why) == Step::Serial); // no groups
	t = s;
	t.direct = false;
	PSM_CHECK(Decide(t, true, 5, 5, &p, true, &why) == Step::Serial); // indirect
	t = s;
	t.plain = false;
	PSM_CHECK(Decide(t, true, 0, 0, nullptr, true, &why) == Step::Serial); // images, capture, timing...
	t = s;
	t.merged_ready = false;
	PSM_CHECK(Decide(t, true, 0, 0, nullptr, true, &why) == Step::Serial); // merged kernel not built yet
}

PSM_TEST(table_entries_point_at_their_blocks) {
	constexpr uint32_t cap = 8;
	PSM_CHECK(TableBytes(cap) == cap * 32 + cap * 128);
	PSM_CHECK(TableBytes(TableCapacity) % 16 == 0);
	std::vector<uint8_t> table(TableBytes(cap), 0xee);
	const uint64_t       gpu = 0x7000000000ull;
	uint32_t             push[32];
	for (uint32_t i = 0; i < 32; i++) push[i] = 0x100 + i;
	PackEntry(table.data(), gpu, cap, 0, 0x5000, push, 32);
	PackEntry(table.data(), gpu, cap, 3, 0x6000, push, 4);
	PackEntry(table.data(), gpu, cap, 7, 0, nullptr, 0);
	uint64_t e[2];
	uint32_t id[4];
	std::memcpy(e, table.data() + 0 * 32, 16);
	PSM_CHECK(e[0] == 0x5000 && e[1] == gpu + PushBase(cap));
	std::memcpy(id, table.data() + 0 * 32 + 16, 16);
	PSM_CHECK(id[0] == 0 && id[1] == 0 && id[2] == 0 && id[3] == 0);
	std::memcpy(e, table.data() + 3 * 32, 16);
	PSM_CHECK(e[0] == 0x6000 && e[1] == gpu + PushBase(cap) + 3 * 128);
	std::memcpy(e, table.data() + 7 * 32, 16);
	PSM_CHECK(e[0] == 0 && e[1] == gpu + PushBase(cap) + 7 * 128);
	uint32_t got[32];
	std::memcpy(got, table.data() + PushBase(cap), 128);
	PSM_CHECK(got[0] == 0x100 && got[31] == 0x11f);
	std::memcpy(got, table.data() + PushBase(cap) + 3 * 128, 128);
	PSM_CHECK(got[3] == 0x103 && got[4] == 0 && got[31] == 0); // the rest of a short push block is zero
	std::memcpy(got, table.data() + PushBase(cap) + 7 * 128, 128);
	PSM_CHECK(got[0] == 0 && got[31] == 0);
}

PSM_TEST(multi_group_dispatches_get_one_entry_per_group) {
	constexpr uint32_t cap = 16;
	std::vector<uint8_t> table(TableBytes(cap), 0xee);
	const uint64_t       gpu = 0x7000000000ull;
	uint32_t             push[4] = {7, 8, 9, 10};
	const uint32_t       a[3] = {3, 1, 1}, b[3] = {2, 2, 2}, big[3] = {6, 1, 1};
	PSM_CHECK(GroupCount(a) == 3 && GroupCount(b) == 8);
	uint32_t entry = 0;
	entry += PackDispatch(table.data(), gpu, cap, 0, entry, 0x5000, push, 4, a);
	PSM_CHECK(entry == 3);
	entry += PackDispatch(table.data(), gpu, cap, 1, entry, 0x6000, nullptr, 0, b);
	PSM_CHECK(entry == 11);
	PSM_CHECK(PackDispatch(table.data(), gpu, cap, 2, entry, 0x7000, nullptr, 0, big) == 0); // 11 + 6 > 16: nothing written
	uint64_t e[2];
	uint32_t id[4];
	for (uint32_t g = 0; g < 3; g++) {
		std::memcpy(e, table.data() + g * 32, 16);
		std::memcpy(id, table.data() + g * 32 + 16, 16);
		PSM_CHECK(e[0] == 0x5000 && e[1] == gpu + PushBase(cap)); // all three share dispatch 0's push block
		PSM_CHECK(id[0] == g && id[1] == 0 && id[2] == 0 && id[3] == 0);
	}
	for (uint32_t g = 0; g < 8; g++) {
		std::memcpy(e, table.data() + (3 + g) * 32, 16);
		std::memcpy(id, table.data() + (3 + g) * 32 + 16, 16);
		PSM_CHECK(e[0] == 0x6000 && e[1] == gpu + PushBase(cap) + 128);
		PSM_CHECK(id[0] == (g & 1) && id[1] == ((g >> 1) & 1) && id[2] == (g >> 2)); // x fastest, then y, then z
	}
	uint8_t untouched[32];
	std::memset(untouched, 0xee, 32);
	PSM_CHECK(std::memcmp(table.data() + 11 * 32, untouched, 32) == 0);
	uint32_t got[4];
	std::memcpy(got, table.data() + PushBase(cap), 16);
	PSM_CHECK(got[0] == 7 && got[3] == 10);
}

const char* Kernel = R"(#include <metal_stdlib>
using namespace metal;

struct BufferResource
{
    uint _m0[32];
};

struct spvDescriptorSetBuffer0
{
    device uint* buffers [[id(0)]][2];
    constant uint* spvBufferSizeConstants [[id(2)]];
};

kernel void main0(constant spvDescriptorSetBuffer0& spvDescriptorSet0 [[buffer(0)]], constant uint* spvBufferSizeConstants [[buffer(3)]], constant BufferResource& vsharp [[buffer(1)]], uint3 gl_WorkGroupID [[threadgroup_position_in_grid]], uint gl_LocalInvocationIndex [[thread_index_in_threadgroup]])
{
    threadgroup uint lds_dwords[128];
    uint i = gl_WorkGroupID.x * 64u + gl_LocalInvocationIndex;
    spvDescriptorSet0.buffers[0][i] = vsharp._m0[0] + spvDescriptorSet0.buffers[1][0];
}
)";

PSM_TEST(msl_rewrite_takes_state_from_the_table) {
	std::string msl = Kernel, why;
	PSM_CHECK(MslMergeGroups(msl, &why));
	PSM_CHECK(why.empty());
	PSM_CHECK(msl.find("struct PsmMergeEntry\n{\n    constant spvDescriptorSetBuffer0* args;\n    constant BufferResource* push;\n    uint4 group;\n};") !=
	          std::string::npos);
	PSM_CHECK(msl.find("kernel void main0(constant PsmMergeEntry* psm_merge [[buffer(0)]], constant uint* spvBufferSizeConstants [[buffer(3)]], uint "
	                   "gl_LocalInvocationIndex [[thread_index_in_threadgroup]], uint3 psm_merge_group [[threadgroup_position_in_grid]])") != std::string::npos);
	PSM_CHECK(msl.find("constant spvDescriptorSetBuffer0& spvDescriptorSet0 = *psm_merge[psm_merge_group.x].args;") != std::string::npos);
	PSM_CHECK(msl.find("constant BufferResource& vsharp = *psm_merge[psm_merge_group.x].push;") != std::string::npos);
	PSM_CHECK(msl.find("const uint3 gl_WorkGroupID = psm_merge[psm_merge_group.x].group.xyz;") != std::string::npos);
	// the struct comes before the kernel, the prologue before its first statement
	PSM_CHECK(msl.find("struct PsmMergeEntry") < msl.find("kernel void"));
	PSM_CHECK(msl.find("group.xyz;") < msl.find("threadgroup uint lds_dwords"));
	PSM_CHECK(msl.find("[[buffer(1)]]") == std::string::npos);
	// a second rewrite is refused
	PSM_CHECK(!MslMergeGroups(msl, &why));
}

PSM_TEST(msl_rewrite_without_group_id_or_push) {
	std::string msl = "struct spvDescriptorSetBuffer0 { device uint* b [[id(0)]]; };\n"
	                  "kernel void main0(constant spvDescriptorSetBuffer0& spvDescriptorSet0 [[buffer(0)]], uint l [[thread_index_in_threadgroup]])\n{\n"
	                  "    spvDescriptorSet0.b[l] = 1u;\n}\n";
	std::string why;
	PSM_CHECK(MslMergeGroups(msl, &why));
	PSM_CHECK(msl.find("uint3 psm_merge_group [[threadgroup_position_in_grid]]") != std::string::npos);
	PSM_CHECK(msl.find("gl_WorkGroupID") == std::string::npos);
	PSM_CHECK(msl.find("constant uchar* push;") != std::string::npos); // no push constants: an unused pointer
}

PSM_TEST(msl_rewrite_refuses_what_it_cannot_take) {
	const auto refused = [](const std::string& param) {
		std::string msl = "kernel void main0(constant spvDescriptorSetBuffer0& spvDescriptorSet0 [[buffer(0)]], " + param + ")\n{\n}\n";
		std::string why;
		return !MslMergeGroups(msl, &why) && !why.empty();
	};
	PSM_CHECK(refused("uint3 gl_NumWorkGroups [[threadgroups_per_grid]]"));
	PSM_CHECK(refused("uint3 gl_GlobalInvocationID [[thread_position_in_grid]]"));
	PSM_CHECK(refused("constant uint4& psm_dispatch_record [[buffer(5)]]"));
	PSM_CHECK(refused("device uint4& psm_loops [[buffer(2)]]"));
	PSM_CHECK(refused("constant spvDescriptorSetBuffer1& spvDescriptorSet1 [[buffer(6)]]"));
	PSM_CHECK(!refused("uint l [[thread_index_in_threadgroup]]"));
	std::string none = "fragment float4 main0() { return 0; }", why;
	PSM_CHECK(!MslMergeGroups(none, &why));
}

PSM_TEST_MAIN()
