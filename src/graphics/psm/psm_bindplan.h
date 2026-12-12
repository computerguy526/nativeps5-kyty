// psm: bind plan (NPS5_PSM_BIND_PLAN), the stage thread's kept image + sampler bindings.
//
// A draw stage's image and sampler argument slots (and, for a stage that counts what it samples, its
// mip-count fields) are a function of (shader module, image + sampler descriptor words) and of the
// texture registry. A plan keeps them per key; it is good while
//  - the registry-wide value (TexturePlanGlobal: guest map, dropped surfaces, strict / unmap / failed)
//    is as it was,
//  - every bound surface's generation (moves whenever what a T# of its address resolves to may) is as
//    it was, and an image without a surface (a null texture) has its address's generation as it was,
//  - every bound surface, touched (contents brought up to date as GetTexture does), still has the
//    serial (Metal texture object) it had, and may still be bound from a plan.
// Unlike BIND_MEMO there is no global stamp that a new texture object anywhere voids, counting stages
// are kept too, and a key is compared in full in a 4-way bucket (no direct-mapped overwrite).
// Pure logic: the registry is a template parameter (psm_bind.mm: the real one; tests: a fake).

#ifndef KYTY_GRAPHICS_PSM_BINDPLAN_H_
#define KYTY_GRAPHICS_PSM_BINDPLAN_H_

#include <cstdint>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

namespace Libs::Graphics::Psm::BindPlan {

struct SurfaceUse {
	void*    surface = nullptr; // null: a null texture, `address` is the T#'s
	uint64_t address = 0;
	uint64_t gen     = 0; // surface or address generation when recorded
	uint64_t serial  = 0; // surface serial when recorded (0: no surface)
};

struct Field {
	uint32_t dword = 0; // into the stage's shader data
	uint32_t value = 0;
};

struct Entry {
	const void*                                module = nullptr; // null: empty
	uint64_t                                   hash = 0, global = 0, used = 0;
	uint64_t                                   uid    = 0; // never reused (shadow logs)
	uint64_t                                   aux    = 0; // the caller's (psm_bind: BIND_MEMO's stamp, for the census)
	std::vector<uint32_t>                      key;
	std::vector<std::pair<uint32_t, uint64_t>> slots;
	std::vector<Field>                         fields;
	std::vector<SurfaceUse>                    surfaces;
};

// World: uint64_t Global(); uint64_t SurfaceGen(const void*); uint64_t AddressGen(uint64_t);
// uint64_t Touch(void*) (0: may not be bound from a plan).
template <typename World>
[[nodiscard]] bool GensHold(const Entry& e, World& world) {
	if (e.global == 0 || world.Global() != e.global) {
		return false;
	}
	for (const auto& s: e.surfaces) {
		const auto gen = s.surface != nullptr ? world.SurfaceGen(s.surface) : world.AddressGen(s.address);
		if (gen != s.gen) {
			return false;
		}
	}
	return true;
}

// Whether the plan answers now. Touches the surfaces (as the ordinary resolve would) only once the
// generations hold (the pointers are then alive), and checks the generations again after: a touch
// may move them (a rename, a re-upload into a new texture).
template <typename World>
[[nodiscard]] bool Holds(const Entry& e, World& world) {
	if (!GensHold(e, world)) {
		return false;
	}
	for (const auto& s: e.surfaces) {
		if (s.surface != nullptr && world.Touch(s.surface) != s.serial) {
			return false;
		}
	}
	return GensHold(e, world);
}

// A key-compared table of plans: `buckets` x 4 ways, least recently used out.
class Table {
public:
	static constexpr size_t Ways = 4;

	explicit Table(size_t buckets = 1024): m_buckets(buckets == 0 ? 1 : buckets), m_entries(m_buckets * Ways) {}

	[[nodiscard]] Entry* Find(uint64_t hash, const void* module, std::span<const uint32_t> key) {
		auto* bucket = &m_entries[(hash % m_buckets) * Ways];
		for (size_t i = 0; i < Ways; i++) {
			auto& e = bucket[i];
			if (e.module == module && e.hash == hash && e.key.size() == key.size() &&
			    (key.empty() || std::memcmp(e.key.data(), key.data(), key.size_bytes()) == 0)) {
				e.used = ++m_clock;
				return &e;
			}
		}
		return nullptr;
	}

	// The entry to fill for the key: its own if there is one, else the bucket's least recently used.
	Entry& Insert(uint64_t hash, const void* module, std::span<const uint32_t> key) {
		auto*  bucket = &m_entries[(hash % m_buckets) * Ways];
		Entry* victim = &bucket[0];
		for (size_t i = 0; i < Ways; i++) {
			auto& e = bucket[i];
			if (e.module == module && e.hash == hash && e.key.size() == key.size() &&
			    (key.empty() || std::memcmp(e.key.data(), key.data(), key.size_bytes()) == 0)) {
				victim = &e;
				break;
			}
			if (e.module == nullptr || e.used < victim->used) {
				victim = &e;
			}
		}
		victim->module = module;
		victim->hash   = hash;
		victim->used   = ++m_clock;
		victim->uid    = ++m_uids;
		victim->global = 0;
		victim->aux    = 0;
		victim->key.assign(key.begin(), key.end());
		victim->slots.clear();
		victim->fields.clear();
		victim->surfaces.clear();
		return *victim;
	}

	// The entry stops answering (shadow: it was wrong).
	static void Drop(Entry& e) { e.module = nullptr; }

private:
	size_t             m_buckets;
	std::vector<Entry> m_entries;
	uint64_t           m_clock = 0, m_uids = 0;
};

} // namespace Libs::Graphics::Psm::BindPlan

#endif // KYTY_GRAPHICS_PSM_BINDPLAN_H_
