// psm: the bindless image table (psm_bindless.h).

#include "graphics/psm/psm_bindless.h"
#include "graphics/psm/psm_bindless_publish.h"
#include "graphics/psm/psm_bindless_keep.h"
#include "graphics/psm/psm_dump.h"

#include "graphics/psm/psm.h"
#include "graphics/shader/shaderBindings.h"

#include <algorithm>
#include <bit>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>

namespace Libs::Graphics::Psm {

namespace IR = ShaderRecompiler::IR;

namespace {

// Slots 0..2 of every image array: null textures (a key out of range, or pending).
constexpr uint32_t FirstSlot = IR::BindlessPendingSlot + 1u;
constexpr uint32_t NoKeys    = UINT32_MAX;
// A feedback word the host wrote: a shader that samples the key stores 0 or 1 over it.
constexpr uint32_t IdleMark  = 2;

uint32_t BindingFor(const IR::ImageResource& resource) {
	using Dim = ShaderRecompiler::Decoder::ImageDimension;
	if (resource.cube) {
		return IR::BindlessImagesCube;
	}
	if (resource.dimension == Dim::Dim3D) {
		return IR::BindlessImages3D;
	}
	if (resource.dimension == Dim::Dim2DArray || resource.dimension == Dim::Dim2DMsaaArray) {
		return IR::BindlessImages2DArray;
	}
	return IR::BindlessImages2D;
}

// The keys the heap's descriptor covers.
uint32_t EntriesOf(const IR::BindlessHeapUse& use) {
	const bool pointers = use.record_pointer != UINT32_MAX;
	if (pointers) {
		const uint64_t inner = use.nested_vsharp != UINT32_MAX && use.nested_keys != 0 ? use.nested_keys : 1u;
		return static_cast<uint32_t>(
		    std::min<uint64_t>(use.size / std::max(use.stride, 1u) * inner, uint64_t {1} << 19u));
	}
	const uint64_t span = use.size > use.table_offset ? use.size - use.table_offset : 0;
	return span < 32u ? 0u
	                  : static_cast<uint32_t>(std::min<uint64_t>(
	                        (span - 32u) / std::max(use.stride, 1u) + 1u, uint64_t {1} << 18u));
}

bool SameTable(const IR::BindlessHeapUse& a, const IR::BindlessHeapUse& b) {
	return a.base == b.base && a.table_offset == b.table_offset && a.stride == b.stride &&
	       a.record_pointer == b.record_pointer && a.nested_vsharp == b.nested_vsharp &&
	       a.nested_heap == b.nested_heap && a.nested_keys == b.nested_keys && a.runtime == b.runtime;
}

} // namespace

BindlessTable::BindlessTable(id<MTLDevice> device, const Host& host, const Options& options)
    : m_device(device), m_host(host), m_options(options) {
	m_options.entries = std::clamp(m_options.entries, IR::BindlessFeedbackFirstRegion * 2u,
	                               IR::BindlessFeedbackMaxEntries);
	m_options.slots   = std::clamp(m_options.slots, 16u, IR::BindlessSlotArrayFlag);
	for (uint32_t array = 0; array < Arrays; array++) {
		m_images[array] = Buffer(uint64_t {m_options.slots} * 8u, @"psm bindless images");
		// Every slot names a null texture from the start.
		ViewUse use;
		use.dim = array == IR::BindlessImages3D   ? ViewUse::Dim::D3
		          : array == IR::BindlessImages2D ? ViewUse::Dim::D2
		                                          : ViewUse::Dim::D2Array;
		const uint32_t none[8] = {};
		const auto     null    = m_host.texture(none, use);
		std::fill_n(static_cast<uint64_t*>(m_images[array].contents), m_options.slots, null.resource_id);
		m_next_slot[array] = FirstSlot;
		m_slot_keys[array].assign(m_options.slots, 0u);
	}
	m_translation = Buffer(uint64_t {m_options.entries} * 4u, @"psm bindless translation");
	m_feedback    = Buffer(uint64_t {m_options.entries} * 4u, @"psm bindless feedback");
	m_runtime     = Buffer(uint64_t {IR::RuntimeImageEntries} * IR::RuntimeImageEntryWords * 4u,
	                       @"psm bindless runtime table");
	for (auto& requests: m_requests) {
		requests.buffer = Buffer(uint64_t {IR::RuntimeImageRequestBufferWords} * 4u, @"psm bindless requests");
	}
	m_next_region = IR::BindlessFeedbackFirstRegion;
	static_cast<uint32_t*>(m_translation.contents)[0] = 0; // keys out of range: slot 0
}

id<MTLBuffer> BindlessTable::Buffer(uint64_t bytes, NSString* label) {
	// New shared buffers hold zeros.
	id<MTLBuffer> buffer = [m_device newBufferWithLength:bytes
	                                             options:MTLResourceStorageModeShared |
	                                                     MTLResourceHazardTrackingModeUntracked];
	buffer.label = label;
	m_host.resident(buffer);
	return buffer;
}

bool BindlessTable::ReadKey(const Heap& heap, uint32_t index, uint32_t* words) const {
	const auto& use = heap.use;
	if (use.record_pointer == UINT32_MAX) {
		return m_host.read(use.base + use.table_offset + uint64_t {index} * use.stride, words, 32);
	}
	const auto pointer = [](const uint32_t* dwords) {
		return uint64_t {dwords[0]} | (uint64_t {dwords[1] & 0xffffu} << 32u);
	};
	const bool nested    = use.nested_vsharp != UINT32_MAX && use.nested_keys != 0;
	const auto record    = nested ? index / use.nested_keys : index;
	uint32_t   dwords[4] = {};
	if (!m_host.read(use.base + uint64_t {record} * use.stride + use.record_pointer, dwords, 8)) {
		return false;
	}
	const auto address = pointer(dwords);
	if (address == 0) {
		return false;
	}
	if (!nested) {
		return m_host.read(address + use.table_offset, words, 32);
	}
	// The V# at nested_vsharp past the pointer; the heap's V# at nested_heap of its buffer (or that
	// V# itself); the inner key's T# in that heap.
	if (!m_host.read(address + use.nested_vsharp, dwords, 16)) {
		return false;
	}
	if (use.nested_heap != UINT32_MAX) {
		const auto buffer = pointer(dwords);
		if (buffer == 0 || uint64_t {use.nested_heap} + 16u > dwords[2] ||
		    !m_host.read(buffer + use.nested_heap, dwords, 16)) {
			return false;
		}
	}
	const auto heap_base = pointer(dwords);
	const auto offset    = use.table_offset + uint64_t {index % use.nested_keys} * 32u;
	return heap_base != 0 && offset + 32u <= dwords[2] && m_host.read(heap_base + offset, words, 32);
}

uint32_t BindlessTable::SlotOf(uint32_t array, uint64_t resource_id) {
	if (const auto it = m_slots[array].find(resource_id); it != m_slots[array].end()) {
		return it->second;
	}
	auto*    ids  = static_cast<uint64_t*>(m_images[array].contents);
	uint32_t slot = 0;
	if (m_next_slot[array] < m_options.slots) {
		slot = m_next_slot[array]++;
	} else {
		auto& free = m_free_slots[array];
		while (!free.empty() && slot == 0) {
			const auto released = free.front();
			if (m_slot_keys[array][released.first] == 0) {
				if (released.tick > m_host.completed()) {
					break;
				}
				slot = released.first;
				m_slots[array].erase(ids[slot]);
			}
			free.pop_front(); // (named again since, or taken)
		}
		if (slot == 0) {
			m_stats.full++;
			Unsupported("bindless image array full");
			return 0;
		}
	}
	ids[slot] = resource_id;
	m_slots[array].emplace(resource_id, slot);
	return slot;
}

void BindlessTable::Reference(const Heap& heap, uint32_t entry, bool add) {
	if (entry == IR::BindlessPending) {
		return;
	}
	const bool as_array = (entry & IR::BindlessSlotFlagMask) == IR::BindlessSlotArrayFlag;
	const auto array    = as_array ? IR::BindlessImages2DArray : heap.binding;
	const auto slot     = entry & ~IR::BindlessSlotFlagMask;
	if (slot < FirstSlot) {
		return;
	}
	auto& keys = m_slot_keys[array][slot];
	keys += add ? 1u : ~0u;
	if (keys == 0) {
		m_free_slots[array].push_back({slot, 1, m_host.tick()});
	}
}

// The translation word of the key's T#: the rules of the shipped table (descriptors.cpp
// ResolveBindlessKey, BindlessCompatible). 0: a null texture.
namespace {
void NoteNull(BindlessNullReason why, uint32_t binding, const uint32_t* words) {
	static const bool on = BindlessNullLogOn(std::getenv("NPS5_PSM_BINDLESS_NULL_LOG"));
	if (!on) {
		return;
	}
	static std::mutex                                 mutex;
	static std::set<std::array<uint32_t, 8>>          seen;
	std::array<uint32_t, 8>                           w {};
	std::memcpy(w.data(), words, sizeof(w));
	std::lock_guard lock(mutex);
	if (seen.size() >= 128 || !seen.insert(w).second) {
		return;
	}
	std::fprintf(stderr, "[psm] bindless null: %s binding %u T# %08x %08x %08x %08x %08x %08x %08x %08x\n", BindlessNullReasonName(why),
	             binding, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
}
void NoteResolved(const IR::BindlessHeapUse& use, uint32_t binding, uint32_t key, uint32_t slot, const uint32_t* words, id<MTLTexture> tex) {
	static const bool on = BindlessLogOn(std::getenv("NPS5_PSM_BINDLESS_LOG"));
	if (!on || tex == nil) {
		return;
	}
	static std::mutex                        mutex;
	static std::set<std::array<uint32_t, 9>> seen;
	std::array<uint32_t, 9>                  w {};
	std::memcpy(w.data(), words, 32);
	w[8] = binding;
	std::lock_guard lock(mutex);
	if (seen.size() >= 256 || !seen.insert(w).second) {
		return;
	}
	const MTLTextureSwizzleChannels z = tex.swizzle;
	std::fprintf(stderr,
	             "[psm] bindless: binding %u base 0x%llx off %u stride %u rt %d key %u slot %u mtl %lu swz %c%c%c%c %lux%lu T# %08x %08x %08x %08x %08x %08x %08x %08x\n",
	             binding, static_cast<unsigned long long>(use.base), use.table_offset, use.stride, use.runtime ? 1 : 0, key, slot,
	             static_cast<unsigned long>(tex.pixelFormat), SwizzleLetter(z.red), SwizzleLetter(z.green), SwizzleLetter(z.blue),
	             SwizzleLetter(z.alpha), static_cast<unsigned long>(tex.width), static_cast<unsigned long>(tex.height), w[0], w[1], w[2], w[3],
	             w[4], w[5], w[6], w[7]);
}
} // namespace

uint32_t BindlessTable::Resolve(const Heap& heap, Key& key) {
	// NPS5_PSM_BINDLESS_SAME_TICK: the heap's targets list is rebuilt when a key's target changed.
	struct TargetWatch {
		const Heap&                        heap;
		Key&                               key;
		__unsafe_unretained id<MTLTexture> before;
		~TargetWatch() {
			if (key.target != before) {
				heap.target_epoch++;
			}
		}
	} watch {heap, key, key.target};
	key.target = nil;
	ShaderTextureResource t;
	std::memcpy(t.fields, key.words.data(), sizeof(t.fields));
	if (heap.one_d || t.IsNull()) {
		NoteNull(heap.one_d ? BindlessNullReason::OneD : BindlessNullReason::NullDescriptor, heap.binding, key.words.data());
		return 0;
	}
	using Class        = Prospero::TextureNumericClass;
	const auto numeric = m_host.numeric(t.Format());
	const bool integer = numeric == Class::Uint || numeric == Class::Sint;
	if (numeric != Class::Float && !(integer && heap.use.runtime && m_options.runtime_int)) {
		NoteNull(BindlessNullReason::Numeric, heap.binding, key.words.data());
		return 0;
	}
	bool as_array = false;
	switch (t.Type()) {
		case Prospero::ImageType::kColor2D:
		case Prospero::ImageType::kColor2DArray:
			as_array = heap.binding == IR::BindlessImages3D;
			if (heap.binding == IR::BindlessImagesCube || (as_array && !m_options.volumes_as_arrays)) {
				{ NoteNull(BindlessNullReason::Type, heap.binding, key.words.data()); return 0; }
			}
			break;
		case Prospero::ImageType::kCube:
			if (heap.binding != IR::BindlessImagesCube && heap.binding != IR::BindlessImages2DArray) {
				{ NoteNull(BindlessNullReason::Type, heap.binding, key.words.data()); return 0; }
			}
			break;
		case Prospero::ImageType::kColor3D:
			if (heap.binding != IR::BindlessImages3D) {
				{ NoteNull(BindlessNullReason::Type, heap.binding, key.words.data()); return 0; }
			}
			break;
		default: { NoteNull(BindlessNullReason::Type, heap.binding, key.words.data()); return 0; }
	}
	auto view = as_array ? heap.array_view : heap.view;
	if (integer) {
		view.numeric       = numeric;
		view.depth_compare = false;
	}
	m_stats.lookups++;
	key.global     = 0;
	const auto ref = m_host.texture(key.words.data(), view);
	if (m_options.keep != 0 && m_host.plan_global != nullptr && ref.plannable && !ref.target && !ref.null &&
	    ref.surface != nullptr) {
		// (as a bind plan records it: the generations after the lookup, the serial it gave)
		key.surface = ref.surface;
		key.global  = m_host.plan_global();
		key.gen     = m_host.surface_gen(ref.surface);
		key.serial  = ref.version;
	}
	if (ref.null) {
		NoteNull(BindlessNullReason::NoTexture, heap.binding, key.words.data());
		return 0;
	}
	if (ref.target) {
		key.target = ref.base;
	}
	const auto slot = SlotOf(as_array ? IR::BindlessImages2DArray : heap.binding, ref.resource_id);
	NoteResolved(heap.use, heap.binding, key.index, slot, key.words.data(), ref.texture);
	// With NPS5_PSM_DUMP_TEXTURES=<n> in a dumped frame: a picture of the resolved texture too (bl_<binding>_<key>_...).
	if (static const bool log = BindlessLogOn(std::getenv("NPS5_PSM_BINDLESS_LOG")); log && ref.texture != nil && DumpBusy() &&
	    ref.texture.width >= 32) {
		char name[96];
		std::snprintf(name, sizeof(name), "bl_b%u_k%u_t%08x_%lux%lu_pf%lu", heap.binding, key.index, key.words[0],
		              static_cast<unsigned long>(ref.texture.width), static_cast<unsigned long>(ref.texture.height),
		              static_cast<unsigned long>(ref.texture.pixelFormat));
		QueueTextureDump(ref.texture, name);
	}
	return slot != 0 && as_array ? slot | IR::BindlessSlotArrayFlag : slot;
}

bool BindlessTable::AllocateRegion(Heap& heap, uint32_t capacity) {
	capacity        = std::bit_ceil(std::max(capacity, 64u));
	const auto done = m_host.completed();
	uint32_t   first = 0;
	for (auto it = m_retired.begin(); it != m_retired.end(); ++it) {
		if (it->size == capacity && it->tick <= done) {
			first = it->first;
			m_retired.erase(it);
			break;
		}
	}
	if (first == 0) {
		if (capacity > m_options.entries - m_next_region) {
			m_stats.full++;
			Unsupported("bindless translation table full");
			return false;
		}
		first = m_next_region;
		m_next_region += capacity;
	}
	auto* words = static_cast<uint32_t*>(m_translation.contents);
	auto* flags = static_cast<uint32_t*>(m_feedback.contents);
	const auto kept = heap.region != 0 ? std::min(heap.capacity, capacity) : 0u;
	if (kept != 0) {
		std::memcpy(words + first, words + heap.region, size_t {kept} * 4u);
	}
	std::fill(words + first + kept, words + first + capacity, IR::BindlessPending);
	std::fill_n(flags + first, capacity, 0u);
	if (heap.region != 0) {
		m_retired.push_back({heap.region, heap.capacity, heap.used});
		m_stats.versions++;
	}
	heap.region      = first;
	heap.capacity    = capacity;
	heap.used        = 0;
	heap.used_before = 0;
	return true;
}

void BindlessTable::AddKey(Heap& heap, uint32_t index) {
	if (index >= heap.capacity || (heap.use.runtime && index >= heap.runtime_words.size())) {
		return;
	}
	if (heap.at.try_emplace(index, static_cast<uint32_t>(heap.keys.size())).second) {
		heap.keys.push_back({.index = index});
		heap.bulk_dirty = true;
		heap.key_epoch++;
		if (heap.use.runtime) {
			heap.keys.back().words = heap.runtime_words[index];
		}
	}
}

BindlessTable::Heap* BindlessTable::FindHeap(const IR::BindlessHeapUse& use,
                                             const IR::ImageResource& resource, uint32_t entries) {
	const auto binding = BindingFor(resource);
	const auto view    = m_host.view(resource);
	Heap*      heap    = use.runtime ? m_runtime_heaps[binding] : nullptr;
	if (!use.runtime) {
		for (auto& h: m_heaps) {
			if (h.binding == binding && SameTable(h.use, use) && h.view == view) {
				heap = &h;
				break;
			}
		}
	}
	if (heap == nullptr) {
		heap          = &m_heaps.emplace_back();
		heap->use     = use;
		heap->binding = binding;
		heap->view    = view;
		heap->array_view     = view;
		heap->array_view.dim = ViewUse::Dim::D2Array;
		heap->one_d = resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim1D ||
		              resource.dimension == ShaderRecompiler::Decoder::ImageDimension::Dim1DArray;
		if (use.runtime) {
			m_runtime_heaps[binding] = heap;
		}
	}
	if (entries > heap->capacity && !AllocateRegion(*heap, entries) && heap->region == 0) {
		return nullptr;
	}
	return heap;
}

void BindlessTable::SetEntry(Heap& heap, Key& key, uint32_t entry, bool needed_commit) {
	if (entry == key.entry) {
		return;
	}
	if (key.entry != IR::BindlessPending) {
		m_stats.changed++;
		// Another texture than work the GPU has not finished was recorded with. (Runtime heaps: a key
		// is one T#, so this is a newer copy of the same texture; their indices are fixed.)
		if (!heap.use.runtime && heap.used > m_host.completed()) {
			(void)AllocateRegion(heap, heap.capacity); // (full: in place)
		}
	}
	if (m_host.residency_dirty != nullptr && m_host.commit_residency != nullptr) {
		// A committed tick that has not run reads this word too: the texture is resident before it is named.
		const auto mode    = m_options.resident_first ? BindlessPublish::Mode::ResidentFirst : BindlessPublish::Mode::Count;
		const bool names   = entry != IR::BindlessPending && (entry & ~IR::BindlessSlotFlagMask) >= FirstSlot;
		const auto tick    = m_host.tick();
		const auto done    = m_host.completed();
		const auto verdict = BindlessPublish::Decide(mode, names, names && m_host.residency_dirty(), tick, done);
		// NPS5_PSM_BINDLESS_RESIDENT_FIRST=3: a running tick that reads this region keeps its old word (the commit
		// below does not reach it); the copy is the region of this tick and the next.
		const bool needed = names && (needed_commit || verdict == BindlessPublish::Verdict::Commit);
		if (BindlessPublish::CopyFirst(m_options.copy_first ? BindlessPublish::Mode::CopyFirst : mode, needed, heap.use.runtime,
		                               heap.used == tick ? heap.used_before : heap.used, done) &&
		    AllocateRegion(heap, heap.capacity)) {
			m_stats.publish_copies++;
		}
		if (verdict != BindlessPublish::Verdict::Safe) {
			const bool commit = verdict == BindlessPublish::Verdict::Commit;
			if (commit) {
				m_host.commit_residency();
				m_stats.publish_commits++;
			} else {
				m_stats.publish_hazards++;
			}
			if (m_stats.publish_commits + m_stats.publish_hazards <= 64) {
				std::fprintf(stderr,
				             "[psm] bindless: key %u of heap 0x%llx (%s, region used in tick %llu) named to a texture not resident yet "
				             "with ticks in flight: recording %llu, done %llu: %s\n",
				             key.index, static_cast<unsigned long long>(heap.use.base), heap.use.runtime ? "runtime" : "plain",
				             static_cast<unsigned long long>(heap.used), static_cast<unsigned long long>(tick),
				             static_cast<unsigned long long>(done), commit ? "residency committed first" : "left (count only)");
			}
		}
	}
	Reference(heap, entry, true);
	Reference(heap, key.entry, false);
	key.entry = entry;
	static_cast<uint32_t*>(m_translation.contents)[heap.region + key.index] = entry;
}

bool BindlessTable::NeedsCommit(uint32_t entry) const {
	if (!m_options.resident_first || !m_options.publish_batch || m_host.residency_dirty == nullptr ||
	    m_host.commit_residency == nullptr) {
		return false;
	}
	const bool names = entry != IR::BindlessPending && (entry & ~IR::BindlessSlotFlagMask) >= FirstSlot;
	return BindlessPublish::Decide(BindlessPublish::Mode::ResidentFirst, names, names && m_host.residency_dirty(), m_host.tick(),
	                               m_host.completed()) == BindlessPublish::Verdict::Commit;
}

void BindlessTable::PublishDeferred() {
	if (m_deferred.empty()) {
		return;
	}
	m_host.commit_residency(); // once for every word below
	m_stats.publish_commits++;
	m_stats.publish_batched += m_deferred.size();
	if (m_stats.publish_commits + m_stats.publish_hazards <= 64) {
		const auto& first = m_deferred.front();
		std::fprintf(stderr,
		             "[psm] bindless: %zu word(s) (first: key %u of heap 0x%llx) name textures not resident yet with ticks in "
		             "flight: recording %llu, done %llu: residency committed first, once\n",
		             m_deferred.size(), first.heap->keys[first.key].index, static_cast<unsigned long long>(first.heap->use.base),
		             static_cast<unsigned long long>(m_host.tick()), static_cast<unsigned long long>(m_host.completed()));
	}
	for (const auto& d: m_deferred) {
		SetEntry(*d.heap, d.heap->keys[d.key], d.entry, true); // (the sets are clean now: no second commit)
	}
	m_deferred.clear();
}

void BindlessTable::Update(Heap& heap) {
	const auto tick     = m_host.tick();
	const bool new_tick = heap.checked != tick;
	if (m_budget_tick != tick) {
		m_budget_tick = tick;
		m_budget      = m_options.budget;
	}
	m_stats.updates++;
	// NPS5_PSM_BINDLESS_SAME_TICK: 1 the span's version (before any read: a later store gives another one); 2 the span's
	// bytes, compared with a copy taken before the last full check (exactly what the reads below would find).
	uint64_t span_version = 0;
	const int same_tick = m_options.same_tick;
	if ((same_tick == 1 && m_host.version != nullptr) || (same_tick == 2 && m_host.bytes != nullptr)) {
		bool same_bytes = false;
		if (heap.use.runtime) {
			span_version = 1; // the words are the table's own (runtime_words): only keys and ticks matter
			same_bytes   = true;
		} else if (heap.use.record_pointer == UINT32_MAX && !heap.keys.empty()) {
			if (heap.span_epoch != heap.key_epoch) {
				const auto [low, high] = std::ranges::minmax(heap.keys, {}, &Key::index);
				heap.span_low          = low.index;
				heap.span_high         = high.index;
				heap.span_epoch        = heap.key_epoch;
			}
			const auto bytes   = BindlessSameTick::SpanBytes(heap.span_low, heap.span_high, heap.use.stride);
			const auto address = heap.use.base + heap.use.table_offset + uint64_t {heap.span_low} * heap.use.stride;
			if (bytes != 0 && heap.use.stride >= 32u && same_tick == 1) {
				span_version = m_host.version(address, bytes);
			} else if (bytes != 0 && heap.use.stride >= 32u && bytes <= BindlessSameTick::MaxCopyBytes) {
				const auto* live = static_cast<const uint8_t*>(m_host.bytes(address, bytes));
				if (live != nullptr) {
					same_bytes = heap.span_address == address && heap.span_copy.size() == bytes &&
					             std::memcmp(live, heap.span_copy.data(), bytes) == 0;
					if (!same_bytes || new_tick || heap.seen.tick != tick) { // a full check follows: its bytes, first
						heap.span_copy.assign(live, live + bytes);
						heap.span_address = address;
					}
					span_version = 1;
				}
			}
		}
		if (same_tick == 2 && !same_bytes) {
			heap.seen.version = 0; // (no skip now; the check below records the new copy's)
		}
		if (!new_tick && (same_tick == 1 || same_bytes) &&
		    BindlessSameTick::Skip(heap.seen, tick, span_version, heap.key_epoch)) {
			m_stats.same_tick_skips++;
			return; // (heap.checked == tick already)
		}
	}
	bool all_resolved = true;
	// The T#s of a plain heap in one read, when its keys lie close together.
	const uint8_t* bulk  = nullptr;
	uint32_t       first = 0;
	if (!heap.use.runtime && heap.use.record_pointer == UINT32_MAX && heap.keys.size() > 8) {
		const auto [low, high] = std::ranges::minmax(heap.keys, {}, &Key::index);
		const uint64_t bytes   = uint64_t {high.index - low.index} * heap.use.stride + 32u;
		if (bytes <= heap.keys.size() * 256u) {
			m_scratch.resize(bytes);
			first = low.index;
			if (m_host.read(heap.use.base + heap.use.table_offset + uint64_t {first} * heap.use.stride,
			                m_scratch.data(), bytes)) {
				bulk = m_scratch.data();
			}
		}
	}
	// NPS5_PSM_BINDLESS_BULK: the keys that lie apart (so not in one read above) in a few clustered reads.
	const uint8_t* clustered = nullptr;
	if (bulk == nullptr && m_options.bulk && !heap.use.runtime && heap.use.record_pointer == UINT32_MAX &&
	    heap.use.stride >= BindlessBulk::KeyBytes && heap.keys.size() > 1) {
		if (heap.bulk_dirty || heap.bulk.cluster_of.size() != heap.keys.size()) {
			std::vector<uint32_t> indices(heap.keys.size());
			for (size_t i = 0; i < indices.size(); i++) {
				indices[i] = heap.keys[i].index;
			}
			heap.bulk       = BindlessBulk::Make(indices, heap.use.stride, 1024, 256u << 10u);
			heap.bulk_dirty = false;
		}
		if (!heap.bulk.clusters.empty()) {
			m_scratch.resize(heap.bulk.total);
			m_cluster_ok.assign(heap.bulk.clusters.size(), 0);
			for (size_t c = 0; c < heap.bulk.clusters.size(); c++) {
				const auto& cl = heap.bulk.clusters[c];
				if (m_host.read(heap.use.base + heap.use.table_offset + uint64_t {cl.low_index} * heap.use.stride,
				                m_scratch.data() + cl.offset, cl.bytes)) {
					m_cluster_ok[c] = 1;
					m_stats.read_clusters++;
					m_stats.read_clustered += cl.keys;
				}
			}
			clustered = m_scratch.data();
		}
	}
	for (size_t position = 0; position < heap.keys.size(); position++) {
		auto& key = heap.keys[position];
		Words words {};
		if (heap.use.runtime) {
			words = key.words;
		} else if (bulk != nullptr) {
			std::memcpy(words.data(), bulk + uint64_t {key.index - first} * heap.use.stride, 32);
		} else if (clustered != nullptr && heap.bulk.cluster_of[position] != BindlessBulk::NoCluster &&
		           m_cluster_ok[heap.bulk.cluster_of[position]] != 0) {
			std::memcpy(words.data(), clustered + heap.bulk.offset_of[position], 32);
		} else {
			m_stats.read_keys++;
			if (!ReadKey(heap, key.index, words.data())) {
				words = {};
			}
		}
		if (key.resolved && !new_tick && words == key.words) {
			continue;
		}
		// NPS5_PSM_BINDLESS_KEEP: the same T# in a new tick, and its texture is the one it was (BIND_PLAN's rule).
		if (m_options.keep != 0 && key.resolved && words == key.words && key.global != 0 && m_host.plan_global != nullptr) {
			struct World {
				const Host& host;
				uint64_t    Global() { return host.plan_global(); }
				uint64_t    SurfaceGen(const void* surface) { return host.surface_gen(surface); }
				uint64_t    Touch(void* surface) { return host.touch(surface); }
			} world {m_host};
			const BindlessKeep::Entry entry {.surface = key.surface, .global = key.global, .gen = key.gen, .serial = key.serial};
			if (BindlessKeep::Holds(entry, world)) {
				if (m_options.keep == 1) {
					m_stats.kept++;
					continue;
				}
				// 2: looked up all the same, compared
				const auto before = key.entry;
				const auto looked = Resolve(heap, key);
				m_stats.keep_checked++;
				if (looked != before && m_stats.keep_wrong++ < 16) {
					std::fprintf(stderr, "[psm] bindless keep: WRONG: key %u of heap 0x%llx kept word %u, lookup %u\n", key.index,
					             static_cast<unsigned long long>(heap.use.base), before, looked);
				}
				SetEntry(heap, key, looked);
				continue;
			}
		}
		if (!key.resolved) {
			if (m_budget == 0) {
				all_resolved = false;
				continue; // stays pending until the next tick
			}
			m_budget--;
			key.resolved = true;
			static_cast<uint32_t*>(m_feedback.contents)[heap.region + key.index] = IdleMark;
		}
		key.words        = words;
		const auto entry = Resolve(heap, key);
		if (entry != key.entry && NeedsCommit(entry)) {
			// Written after the one residency commit of this Prepare (PublishDeferred): until then the key keeps its
			// old word (null or pending), which every tick in flight may read.
			m_deferred.push_back({.heap = &heap, .key = static_cast<size_t>(&key - heap.keys.data()), .entry = entry});
			continue;
		}
		SetEntry(heap, key, entry);
	}
	// Host::texture may have committed: the keys looked up before are then not marked used in the new
	// tick, and the caller comes back.
	heap.checked = tick;
	if (span_version != 0 && m_host.tick() == tick) {
		heap.seen = {.tick = tick, .version = span_version, .keys = heap.key_epoch, .all = all_resolved};
	} else {
		heap.seen = {};
	}
}

void BindlessTable::Request(const uint32_t* record) {
	const auto binding = record[8] - 1u;
	if (binding >= Arrays || m_runtime_heaps[binding] == nullptr) {
		return;
	}
	auto& heap = *m_runtime_heaps[binding];
	Words words;
	std::copy_n(record, 8, words.begin());
	const auto [it, inserted] =
	    m_runtime_keys.try_emplace({binding, words}, static_cast<uint32_t>(heap.runtime_words.size()));
	if (inserted) {
		if (heap.runtime_words.size() >= heap.capacity) {
			m_runtime_keys.erase(it);
			m_stats.full++;
			return;
		}
		heap.runtime_words.push_back(words);
	}
	AddKey(heap, it->second);
	// Published: the T#'s home entry or one of the next (the last of them makes room).
	auto*          table  = static_cast<uint32_t*>(m_runtime.contents);
	const uint32_t target = heap.region + it->second + 1u;
	const auto     home   = IR::RuntimeImageHash(words.data(), binding);
	uint32_t       chosen = NoKeys;
	for (uint32_t probe = 0; probe < IR::RuntimeImageProbes; probe++) {
		const auto  at = (home + probe) & (IR::RuntimeImageEntries - 1u);
		const auto* e  = table + size_t {at} * IR::RuntimeImageEntryWords;
		if (e[8] == target && e[9] == binding && std::equal(words.begin(), words.end(), e)) {
			return;
		}
		if (e[8] == 0 && chosen == NoKeys) {
			chosen = at;
		}
	}
	if (chosen == NoKeys) {
		chosen = (home + IR::RuntimeImageProbes - 1u) & (IR::RuntimeImageEntries - 1u);
		m_stats.evicted++;
	}
	auto* e = table + size_t {chosen} * IR::RuntimeImageEntryWords;
	// A shader that reads the entry meanwhile misses it.
	__atomic_store_n(&e[8], 0u, __ATOMIC_SEQ_CST);
	std::copy(words.begin(), words.end(), e);
	e[9] = binding;
	__atomic_store_n(&e[8], target, __ATOMIC_SEQ_CST);
}

void BindlessTable::ForgetIdleKeys(uint64_t tick) {
	if (m_options.age == 0 || tick < m_next_age) {
		return;
	}
	m_next_age  = tick + m_options.age;
	auto* flags = static_cast<uint32_t*>(m_feedback.contents);
	auto* words = static_cast<uint32_t*>(m_translation.contents);
	for (auto& heap: m_heaps) {
		if (heap.eager) {
			continue;
		}
		for (size_t i = 0; i < heap.keys.size();) {
			const auto& key  = heap.keys[i];
			auto&       flag = flags[heap.region + key.index];
			if (!key.resolved || __atomic_load_n(&flag, __ATOMIC_RELAXED) != IdleMark) {
				if (key.resolved) {
					__atomic_store_n(&flag, IdleMark, __ATOMIC_RELAXED);
				}
				i++;
				continue;
			}
			// Nothing sampled it since the last mark: pending again, asked for when sampled.
			m_stats.idle++;
			heap.target_epoch += key.target != nil ? 1 : 0; // (NPS5_PSM_BINDLESS_SAME_TICK's list)
			Reference(heap, key.entry, false);
			words[heap.region + key.index] = IR::BindlessPending;
			heap.at.erase(key.index);
			if (i + 1 != heap.keys.size()) {
				heap.keys[i]                = heap.keys.back();
				heap.at[heap.keys[i].index] = static_cast<uint32_t>(i);
			}
			heap.keys.pop_back();
			heap.bulk_dirty = true;
			heap.key_epoch++;
		}
	}
}

void BindlessTable::Poll() {
	const auto tick = m_host.tick();
	if (m_polled == tick) {
		return;
	}
	m_polled        = tick;
	const auto done = m_host.completed();
	// Flags: written by work that may still run. One that is missed is raised again by the next
	// dispatch that samples the key.
	auto* flags = static_cast<uint32_t*>(m_feedback.contents);
	const auto chunk_size = 1u << IR::BindlessFeedbackChunkShift;
	for (uint32_t chunk = 0; chunk * chunk_size < m_next_region; chunk++) {
		auto& summary = flags[IR::BindlessFeedbackSummary + chunk];
		if (__atomic_load_n(&summary, __ATOMIC_RELAXED) == 0) {
			continue;
		}
		__atomic_store_n(&summary, 0u, __ATOMIC_SEQ_CST);
		for (auto& heap: m_heaps) {
			const auto low  = std::max(heap.region, chunk * chunk_size);
			const auto high = std::min(heap.region + heap.capacity, (chunk + 1u) * chunk_size);
			for (uint32_t i = low; i < high; i++) {
				if (__atomic_load_n(&flags[i], __ATOMIC_RELAXED) == 1u) {
					__atomic_store_n(&flags[i], 0u, __ATOMIC_RELAXED);
					m_stats.flagged++;
					AddKey(heap, i - heap.region);
				}
			}
		}
	}
	// Requests of completed ticks; then an idle buffer becomes the active one.
	for (auto& r: m_requests) {
		if (!r.used || r.tick > done) {
			continue;
		}
		auto*      words = static_cast<uint32_t*>(r.buffer.contents);
		const auto count = std::min(words[0], IR::RuntimeImageRequests);
		for (uint32_t i = 0; i < count; i++) {
			m_stats.requests++;
			Request(words + IR::RuntimeImageRingOffset + size_t {i} * IR::RuntimeImageRequestWords);
		}
		if (count != 0) {
			std::memset(words, 0, size_t {IR::RuntimeImageRingOffset} * 4u);
		}
		r.used = false;
	}
	ForgetIdleKeys(tick);
	for (uint32_t i = 0; i < m_requests.size() && m_requests[m_request].used; i++) {
		if (!m_requests[i].used) {
			m_request = i;
		}
	}
}

void BindlessTable::Prepare(const std::vector<IR::BindlessHeapUse>& uses,
                            const std::vector<IR::ImageResource>&   images,
                            std::vector<uint32_t>& flattened_srt, std::vector<id<MTLTexture>>& targets) {
	m_stats.stages++;
	Poll();
	std::vector<std::pair<Heap*, const IR::BindlessHeapUse*>> heaps;
	for (const auto& use: uses) {
		if (use.image >= images.size()) {
			continue;
		}
		const auto entries = use.runtime ? RuntimeKeys : EntriesOf(use);
		auto*      heap    = entries != 0 ? FindHeap(use, images[use.image], entries) : nullptr;
		if (heap == nullptr) {
			continue; // region 0, count 0: every key reads the null texture
		}
		if (!use.runtime && entries <= m_options.eager) {
			if (!heap->eager && entries > 256u && m_stats.eager_big++ < 16) { // (NPS5_PSM_FEEDBACK_DROP: what a heap costs whole)
				std::fprintf(stderr, "[psm] bindless: heap 0x%llx resolved whole: %u keys\n",
				             static_cast<unsigned long long>(use.base), entries);
			}
			heap->eager = true;
			for (uint32_t key = static_cast<uint32_t>(heap->keys.size()); key < entries; key++) {
				AddKey(*heap, key);
			}
		}
		Update(*heap);
		heaps.emplace_back(heap, &use);
	}
	// The words that waited for the residency commit (a copy-on-write region of theirs is taken here, before the
	// regions are read below).
	PublishDeferred();
	// After every heap is up to date: the regions do not move any more.
	const auto tick = m_host.tick();
	for (const auto& [heap, use]: heaps) {
		if (heap->used != tick) {
			heap->used_before = heap->used;
			heap->used        = tick;
		}
		if (!use->runtime && size_t {use->mapping_offset} + 1u < flattened_srt.size()) {
			flattened_srt[use->mapping_offset]      = heap->region;
			flattened_srt[use->mapping_offset + 1u] = std::min(EntriesOf(*use), heap->capacity);
		}
		if (m_options.same_tick != 0) { // the heap's own list, rebuilt when a target changed
			if (heap->targets_epoch != heap->target_epoch) {
				heap->targets.clear();
				for (const auto& key: heap->keys) {
					if (key.target != nil && std::ranges::find(heap->targets, key.target) == heap->targets.end()) {
						heap->targets.push_back(key.target);
					}
				}
				heap->targets_epoch = heap->target_epoch;
			}
			for (__unsafe_unretained id<MTLTexture> target: heap->targets) {
				if (std::ranges::find(targets, target) == targets.end()) {
					targets.push_back(target);
				}
			}
			continue;
		}
		for (const auto& key: heap->keys) {
			if (key.target != nil && std::ranges::find(targets, key.target) == targets.end()) {
				targets.push_back(key.target);
			}
		}
	}
	m_requests[m_request].tick = tick;
	m_requests[m_request].used = true;
}

void BindlessTable::Bind(id<MTLCommandEncoder> encoder, EncoderStage stage) const {
	const std::pair<uint32_t, id<MTLBuffer>> buffers[] = {
	    {IR::BindlessImages2D, m_images[0]},
	    {IR::BindlessImages2DArray, m_images[1]},
	    {IR::BindlessImagesCube, m_images[2]},
	    {IR::BindlessImages3D, m_images[3]},
	    {IR::BindlessTranslation, m_translation},
	    {IR::BindlessFeedback, m_feedback},
	    {IR::BindlessRuntimeTable, m_runtime},
	    {IR::BindlessRuntimeRequests, m_requests[m_request].buffer},
	};
	const auto render = static_cast<id<MTLRenderCommandEncoder>>(encoder);
	for (const auto& [binding, buffer]: buffers) {
		const NSUInteger index = BindlessBufferIndex + binding;
		switch (stage) {
			case EncoderStage::Compute:
				[static_cast<id<MTLComputeCommandEncoder>>(encoder) setBuffer:buffer offset:0 atIndex:index];
				break;
			case EncoderStage::Vertex: [render setVertexBuffer:buffer offset:0 atIndex:index]; break;
			case EncoderStage::Fragment: [render setFragmentBuffer:buffer offset:0 atIndex:index]; break;
			case EncoderStage::Object: [render setObjectBuffer:buffer offset:0 atIndex:index]; break;
			case EncoderStage::Mesh: [render setMeshBuffer:buffer offset:0 atIndex:index]; break;
		}
	}
}

BindlessTable::Stats BindlessTable::GetStats() const {
	auto stats  = m_stats;
	stats.heaps = static_cast<uint32_t>(m_heaps.size());
	stats.used  = m_next_region - IR::BindlessFeedbackFirstRegion;
	for (const auto& heap: m_heaps) {
		stats.keys += static_cast<uint32_t>(heap.keys.size());
	}
	for (const auto next: m_next_slot) {
		stats.slots += next - FirstSlot;
	}
	return stats;
}

} // namespace Libs::Graphics::Psm
