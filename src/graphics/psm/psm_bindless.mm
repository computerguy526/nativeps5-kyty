// psm: the bindless image table (psm_bindless.h).

#include "graphics/psm/psm_bindless.h"

#include "graphics/psm/psm.h"
#include "graphics/shader/shaderBindings.h"

#include <algorithm>
#include <bit>
#include <cstring>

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
uint32_t BindlessTable::Resolve(const Heap& heap, Key& key) {
	key.target = nil;
	ShaderTextureResource t;
	std::memcpy(t.fields, key.words.data(), sizeof(t.fields));
	if (heap.one_d || t.IsNull()) {
		return 0;
	}
	using Class        = Prospero::TextureNumericClass;
	const auto numeric = m_host.numeric(t.Format());
	const bool integer = numeric == Class::Uint || numeric == Class::Sint;
	if (numeric != Class::Float && !(integer && heap.use.runtime && m_options.runtime_int)) {
		return 0;
	}
	bool as_array = false;
	switch (t.Type()) {
		case Prospero::ImageType::kColor2D:
		case Prospero::ImageType::kColor2DArray:
			as_array = heap.binding == IR::BindlessImages3D;
			if (heap.binding == IR::BindlessImagesCube || (as_array && !m_options.volumes_as_arrays)) {
				return 0;
			}
			break;
		case Prospero::ImageType::kCube:
			if (heap.binding != IR::BindlessImagesCube && heap.binding != IR::BindlessImages2DArray) {
				return 0;
			}
			break;
		case Prospero::ImageType::kColor3D:
			if (heap.binding != IR::BindlessImages3D) {
				return 0;
			}
			break;
		default: return 0;
	}
	auto view = as_array ? heap.array_view : heap.view;
	if (integer) {
		view.numeric       = numeric;
		view.depth_compare = false;
	}
	m_stats.lookups++;
	const auto ref = m_host.texture(key.words.data(), view);
	if (ref.null) {
		return 0;
	}
	if (ref.target) {
		key.target = ref.base;
	}
	const auto slot = SlotOf(as_array ? IR::BindlessImages2DArray : heap.binding, ref.resource_id);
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
	heap.region   = first;
	heap.capacity = capacity;
	heap.used     = 0;
	return true;
}

void BindlessTable::AddKey(Heap& heap, uint32_t index) {
	if (index >= heap.capacity || (heap.use.runtime && index >= heap.runtime_words.size())) {
		return;
	}
	if (heap.at.try_emplace(index, static_cast<uint32_t>(heap.keys.size())).second) {
		heap.keys.push_back({.index = index});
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

void BindlessTable::SetEntry(Heap& heap, Key& key, uint32_t entry) {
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
	Reference(heap, entry, true);
	Reference(heap, key.entry, false);
	key.entry = entry;
	static_cast<uint32_t*>(m_translation.contents)[heap.region + key.index] = entry;
}

void BindlessTable::Update(Heap& heap) {
	const auto tick     = m_host.tick();
	const bool new_tick = heap.checked != tick;
	if (m_budget_tick != tick) {
		m_budget_tick = tick;
		m_budget      = m_options.budget;
	}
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
	for (auto& key: heap.keys) {
		Words words {};
		if (heap.use.runtime) {
			words = key.words;
		} else if (bulk != nullptr) {
			std::memcpy(words.data(), bulk + uint64_t {key.index - first} * heap.use.stride, 32);
		} else if (!ReadKey(heap, key.index, words.data())) {
			words = {};
		}
		if (key.resolved && !new_tick && words == key.words) {
			continue;
		}
		if (!key.resolved) {
			if (m_budget == 0) {
				continue; // stays pending until the next tick
			}
			m_budget--;
			key.resolved = true;
			static_cast<uint32_t*>(m_feedback.contents)[heap.region + key.index] = IdleMark;
		}
		key.words        = words;
		const auto entry = Resolve(heap, key);
		SetEntry(heap, key, entry);
	}
	// Host::texture may have committed: the keys looked up before are then not marked used in the new
	// tick, and the caller comes back.
	heap.checked = tick;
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
			Reference(heap, key.entry, false);
			words[heap.region + key.index] = IR::BindlessPending;
			heap.at.erase(key.index);
			if (i + 1 != heap.keys.size()) {
				heap.keys[i]                = heap.keys.back();
				heap.at[heap.keys[i].index] = static_cast<uint32_t>(i);
			}
			heap.keys.pop_back();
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
			heap->eager = true;
			for (uint32_t key = static_cast<uint32_t>(heap->keys.size()); key < entries; key++) {
				AddKey(*heap, key);
			}
		}
		Update(*heap);
		heaps.emplace_back(heap, &use);
	}
	// After every heap is up to date: the regions do not move any more.
	const auto tick = m_host.tick();
	for (const auto& [heap, use]: heaps) {
		heap->used = tick;
		if (!use->runtime && size_t {use->mapping_offset} + 1u < flattened_srt.size()) {
			flattened_srt[use->mapping_offset]      = heap->region;
			flattened_srt[use->mapping_offset + 1u] = std::min(EntriesOf(*use), heap->capacity);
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
