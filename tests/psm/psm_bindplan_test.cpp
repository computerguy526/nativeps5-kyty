// psm_bindplan: the bind plan's table and its validity rule (NPS5_PSM_BIND_PLAN) on a fake texture
// registry. No GPU, no game data. Each rule has a negative control: the same case under the rule it
// replaces (BIND_MEMO's global stamp, hash-only keys, no re-check after a touch) gives another answer.
#include "graphics/psm/psm_bindplan.h"
#include "psm_test.h"

#include <map>
#include <vector>

using namespace Libs::Graphics::Psm::BindPlan;

namespace {

// A fake registry: surfaces are ints, their generations / serials / plannable flags are set by the test.
struct FakeSurface {
	uint64_t gen = 1, serial = 1;
	bool     plannable = true;
	uint64_t rename_on_touch = 0; // touch replaces the texture: new serial and generation
	int      touches = 0;
};

struct World {
	uint64_t                     global = 1;
	std::map<uint64_t, uint64_t> addresses;
	int                          gen_reads = 0;
	uint64_t Global() { return global; }
	uint64_t SurfaceGen(const void* s) {
		gen_reads++;
		return static_cast<const FakeSurface*>(s)->gen;
	}
	uint64_t AddressGen(uint64_t a) {
		const auto it = addresses.find(a);
		return it != addresses.end() ? it->second : 0;
	}
	uint64_t Touch(void* p) {
		auto& s = *static_cast<FakeSurface*>(p);
		s.touches++;
		if (s.rename_on_touch != 0) {
			s.serial = s.rename_on_touch;
			s.gen++;
			s.rename_on_touch = 0;
		}
		return s.plannable ? s.serial : 0;
	}
};

int g_module_a, g_module_b; // stand-ins for shader modules

Entry& Record(Table& t, World& w, uint64_t hash, const void* module, std::vector<uint32_t> key,
              std::vector<FakeSurface*> surfaces, std::vector<uint64_t> null_addresses = {}) {
	auto& e  = t.Insert(hash, module, key);
	e.global = w.Global();
	for (auto* s: surfaces) {
		e.surfaces.push_back({s, 0, s->gen, s->serial});
	}
	for (auto a: null_addresses) {
		e.surfaces.push_back({nullptr, a, w.AddressGen(a), 0});
	}
	e.slots.push_back({3, 0x1234});
	e.fields.push_back({7, 0x55});
	return e;
}

// BIND_MEMO's rule: one stamp that any texture change anywhere moves.
struct GlobalStamp {
	uint64_t value = 1;
};

} // namespace

PSM_TEST(find_needs_the_whole_key) {
	Table t(8);
	World w;
	FakeSurface s;
	Record(t, w, 42, &g_module_a, {1, 2, 3}, {&s});
	PSM_CHECK(t.Find(42, &g_module_a, std::vector<uint32_t> {1, 2, 3}) != nullptr);
	// Same hash (a forced collision), other key words: no answer.
	PSM_CHECK(t.Find(42, &g_module_a, std::vector<uint32_t> {1, 2, 4}) == nullptr);
	PSM_CHECK(t.Find(42, &g_module_a, std::vector<uint32_t> {1, 2}) == nullptr);
	// Other module, same words.
	PSM_CHECK(t.Find(42, &g_module_b, std::vector<uint32_t> {1, 2, 3}) == nullptr);
	// The colliding key gets its own plan next to the first; each key finds its own.
	FakeSurface s2;
	auto& other = Record(t, w, 42, &g_module_a, {1, 2, 4}, {&s2});
	other.slots[0].second = 0x9999;
	auto* first  = t.Find(42, &g_module_a, std::vector<uint32_t> {1, 2, 3});
	auto* second = t.Find(42, &g_module_a, std::vector<uint32_t> {1, 2, 4});
	PSM_CHECK(first != nullptr && second != nullptr && first != second);
	PSM_CHECK(first->slots[0].second == 0x1234 && second->slots[0].second == 0x9999);
}

PSM_TEST(insert_same_key_reuses_the_entry_and_a_new_uid) {
	Table t(1);
	World w;
	FakeSurface s;
	auto&      a   = Record(t, w, 5, &g_module_a, {9}, {&s});
	const auto uid = a.uid;
	auto&      b   = Record(t, w, 5, &g_module_a, {9}, {&s});
	PSM_CHECK(&a == &b);
	PSM_CHECK(b.uid != uid);
	PSM_EQ(b.surfaces.size(), size_t {1});
}

PSM_TEST(four_ways_least_recently_used_out) {
	Table t(1); // one bucket, 4 ways
	World w;
	FakeSurface s;
	for (uint32_t k = 0; k < 4; k++) {
		Record(t, w, k, &g_module_a, {k}, {&s});
	}
	PSM_CHECK(t.Find(0, &g_module_a, std::vector<uint32_t> {0}) != nullptr); // 0 used again: 1 is the oldest
	Record(t, w, 4, &g_module_a, {4}, {&s});
	PSM_CHECK(t.Find(1, &g_module_a, std::vector<uint32_t> {1}) == nullptr);
	PSM_CHECK(t.Find(0, &g_module_a, std::vector<uint32_t> {0}) != nullptr);
	PSM_CHECK(t.Find(4, &g_module_a, std::vector<uint32_t> {4}) != nullptr);
	auto* e = t.Find(4, &g_module_a, std::vector<uint32_t> {4});
	Table::Drop(*e);
	PSM_CHECK(t.Find(4, &g_module_a, std::vector<uint32_t> {4}) == nullptr);
}

PSM_TEST(holds_after_an_upload_of_a_bound_surface) {
	Table t;
	World w;
	FakeSurface s1, s2;
	auto& e = Record(t, w, 1, &g_module_a, {1}, {&s1, &s2});
	// An upload brings contents up to date: the texture object stays (serial, generation unchanged).
	PSM_CHECK(Holds(e, w));
	PSM_EQ(s1.touches, 1);
	PSM_EQ(s2.touches, 1);
}

PSM_TEST(misses_when_its_surface_gets_another_texture) {
	Table t;
	World w;
	FakeSurface s1, s2;
	auto& e = Record(t, w, 1, &g_module_a, {1}, {&s1, &s2});
	s2.serial = 9; // recreated / renamed
	PSM_CHECK(!Holds(e, w));
}

PSM_TEST(misses_when_its_address_moves) {
	Table t;
	World w;
	FakeSurface s1;
	auto& e = Record(t, w, 1, &g_module_a, {1}, {&s1});
	s1.gen = 7; // a surface made at its address, or it became a target
	PSM_CHECK(!Holds(e, w));
	PSM_EQ(s1.touches, 0); // nothing touched once a generation failed
}

PSM_TEST(other_surfaces_do_not_void_it) {
	Table t;
	World w;
	GlobalStamp stamp;
	FakeSurface mine, other;
	auto&      e        = Record(t, w, 1, &g_module_a, {1}, {&mine});
	const auto recorded = stamp.value;
	// Another surface gets a new texture object and another address gets a new surface.
	other.serial = 5;
	other.gen    = 5;
	w.addresses[0x9000] = 3;
	stamp.value++; // what BIND_MEMO's stamp does for both
	PSM_CHECK(Holds(e, w));
	// Control: under the global stamp the same plan would have been voided.
	PSM_CHECK(stamp.value != recorded);
}

PSM_TEST(null_texture_follows_its_address) {
	Table t;
	World w;
	auto& e = Record(t, w, 1, &g_module_a, {1}, {}, {0x5000});
	PSM_CHECK(Holds(e, w));
	w.addresses[0x6000] = 4; // elsewhere
	PSM_CHECK(Holds(e, w));
	w.addresses[0x5000] = 5; // a surface made where the null T# points
	PSM_CHECK(!Holds(e, w));
}

PSM_TEST(global_zero_or_moved_never_answers) {
	Table t;
	World w;
	FakeSurface s;
	auto& e = Record(t, w, 1, &g_module_a, {1}, {&s});
	w.global = 0; // strict / unmaps pending / failed uploads
	PSM_CHECK(!Holds(e, w));
	w.global = 2; // a surface was dropped or the guest map changed
	PSM_CHECK(!Holds(e, w));
	PSM_EQ(w.gen_reads, 0); // pointers of a moved global are never read
	w.global = 1;
	PSM_CHECK(Holds(e, w));
	auto& z  = Record(t, w, 2, &g_module_a, {2}, {&s});
	z.global = 0; // recorded while none could be kept
	PSM_CHECK(!Holds(z, w));
}

PSM_TEST(touch_that_renames_is_caught_by_the_recheck) {
	Table t;
	World w;
	FakeSurface s;
	auto& e = Record(t, w, 1, &g_module_a, {1}, {&s});
	s.rename_on_touch = 1; // same serial number comes back, but the generation moves (Rename of a spare)
	PSM_CHECK(!Holds(e, w));
	// Control: without the check after the touches the plan would have answered.
	FakeSurface s2;
	auto& e2           = Record(t, w, 2, &g_module_a, {2}, {&s2});
	s2.rename_on_touch = 1;
	const bool first   = GensHold(e2, w);
	(void)w.Touch(&s2);
	PSM_CHECK(first && s2.serial == e2.surfaces[0].serial);
	PSM_CHECK(!GensHold(e2, w));
}

PSM_TEST(touch_says_not_plannable) {
	Table t;
	World w;
	FakeSurface s;
	auto& e     = Record(t, w, 1, &g_module_a, {1}, {&s});
	s.plannable = false; // became a target / a mirror copy / has compression data now
	PSM_CHECK(!Holds(e, w));
}

PSM_TEST_MAIN()
