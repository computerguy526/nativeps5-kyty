// psm: indirect draws' records, taken and bounded on the GPU (psm_records.h).

#include "graphics/psm/psm_records.h"

#include "graphics/psm/psm.h"
#include "graphics/psm/psm_compute.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_sync.h"

#import <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

namespace Libs::Graphics::Psm::Records {

namespace {

// state: [1] vertices x instances so far, in 16s. out: five dwords, vertices x instances, 1 (fitted) or 2 (not), the
// instances that it asked for. Each word of the game's is read once: the game may write them meanwhile.
NSString* const Kernel = @R"(
#include <metal_stdlib>
using namespace metal;
struct Entry { ulong address, total; uint vertices, instances, indexed, elements; };
kernel void psm_take_records(device const Entry* entries [[buffer(0)]], device uint* out [[buffer(1)]],
                             device atomic_uint* state [[buffer(2)]], constant uint& most [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
  const Entry e = entries[i];
  device const volatile uint* s = reinterpret_cast<device const volatile uint*>(e.address);
  const uint vertices = s[0], instances = s[1], first = s[2], third = s[3], fourth = e.indexed != 0u ? s[4] : 0u;
  const ulong total = ulong(vertices) * ulong(instances);
  bool fits = vertices <= e.vertices && instances <= e.instances && total <= e.total &&
              (e.indexed == 0u || ulong(first) + ulong(vertices) <= ulong(e.elements));
  if (fits && total != 0ul) {
    fits = atomic_fetch_add_explicit(state + 1, uint(total / 16ul) + 1u, memory_order_relaxed) <= most;
  }
  device uint* d = out + i * 8u;
  d[0] = vertices; d[1] = fits ? instances : 0u; d[2] = first; d[3] = third; d[4] = fourth;
  d[5] = uint(min(total, 0xfffffffful)); d[6] = fits ? 1u : 2u; d[7] = instances;
}
)";

constexpr uint32_t Slots = 8, PerSlot = 8192, Header = 256;
constexpr uint32_t MostAgain = 256; // buffers whose records are taken once more, a frame

// A record that was taken.
struct Taken {
	Entry    bounds;      // (its address: for the GPU)
	uint64_t address = 0; // in guest memory
	uint64_t key     = 0; // whose (Writers); 0: known by its address (Sites)
	bool     used    = false; // by a draw: only then is it one
};
// The records taken in one frame.
struct Slot {
	id<MTLBuffer>      buffer = nil;
	uint64_t           frame = 0, tick = 0; // frame + 1; the last tick that uses it
	bool               told = false;        // Harvest
	std::vector<Taken> taken;
};
struct State {
	std::mutex            mutex; // the sites, the writers, the buffers
	Sites                 sites;
	Writers               writers;
	Buffers               buffers;
	std::atomic<bool>     any {false}; // a draw used a record
	std::atomic<uint64_t> held {0};    // frame + 1 of the last draw whose record was not known
	// The recording thread's:
	struct Bound {
		uint64_t address = 0, size = 0;
		uint32_t binding = 0;
	};
	Slot                  slots[Slots];
	std::vector<uint64_t> written; // sites to take behind the dispatch that is being recorded
	std::vector<Bound>    bound;   // what it may write
	std::vector<uint64_t> stale;   // buffers with taken records that something has written to since
	uint64_t              again_frame = 0, again_count = 0, again = 0; // taken once more: in that frame, in all
	uint64_t              encoder = 0, frames = 0, told = 0;
	std::atomic<uint64_t> early {0}, drawn {0}, late {0}, refused {0}, over {0}, free {0};
	uint64_t              counted = 0, uncopied = 0; // frames; draws whose kernel's records were not taken
	// ... since nobody knew that there are any; since something else has written there; since it is behind those that were.
	// Or its index buffer is larger than any before.
	uint64_t              unknown = 0, rewritten = 0, behind = 0, larger = 0, said = 0;
	uint64_t              unseen = 0; // OnlyWatches(): written by the GPU in a way that nobody looked behind
};
State& S() {
	static auto* state = new State; // never destroyed: the GPU uses it
	return *state;
}

uint64_t Frame() {
	return GetCounters().presents.load(std::memory_order_relaxed);
}

using ULL = unsigned long long;

// record: the five dwords, as the game had them.
void SayOver(const Entry& bounds, uint64_t address, uint64_t key, const uint32_t record[5], const char* where) {
	auto& s = S();
	s.over.fetch_add(1, std::memory_order_relaxed);
	if (s.told++ < 24) {
		PSM_LOG("records: over its bounds (%s): 0x%llx of kernel %016llx: count %u instances %u, %u %u %u | at most %u x %u, %llu in all, %u indices",
		        where, static_cast<ULL>(address), static_cast<ULL>(key), record[0], record[1], record[2], record[3], record[4], bounds.vertices,
		        bounds.instances, static_cast<ULL>(bounds.total), bounds.elements);
	}
}

// What the GPU has made of a slot's records.
void Harvest(Slot& slot) {
	if (std::exchange(slot.told, true)) {
		return;
	}
	auto&       s     = S();
	const auto* bytes = static_cast<const uint8_t*>(slot.buffer.contents);
	std::lock_guard lock(s.mutex);
	for (size_t i = 0; i < slot.taken.size(); i++) {
		const auto& taken = slot.taken[i];
		uint32_t    record[8];
		std::memcpy(record, bytes + Header + i * RecordStride, sizeof(record));
		if (!taken.used || record[6] == 0) {
			continue; // (no draw's: it may be anything)
		}
		const bool fitted = record[6] == 1;
		if (!fitted) {
			const uint32_t words[5] {record[0], record[7], record[2], record[3], record[4]};
			SayOver(taken.bounds, taken.address, taken.key, words, "taken");
		}
		if (taken.key != 0) {
			s.writers.Result(taken.key, record[5], fitted, slot.frame - 1u);
		} else {
			s.sites.Result(taken.address, record[5], fitted, slot.frame - 1u);
		}
	}
}

// This frame's slot. Null: no memory.
Slot* Now() {
	const auto frame = Frame() + 1u;
	auto&      slot  = S().slots[frame % Slots];
	if (slot.frame == frame) {
		return &slot;
	}
	if (slot.buffer != nil && !Sync::IsFree(slot.tick)) { // the GPU is that far behind: it keeps that one
		Memory::RemoveResident(slot.buffer);
		Sync::DeferOperation([old = slot.buffer] { (void)old; });
		slot.buffer = nil;
	}
	if (slot.buffer != nil) {
		Harvest(slot);
		std::memset(slot.buffer.contents, 0, Header + slot.taken.size() * RecordStride);
	} else {
		slot.buffer = [Device() newBufferWithLength:Header + PerSlot * RecordStride
		                                    options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
		if (slot.buffer == nil) {
			slot.frame = 0;
			return nullptr;
		}
		std::memset(slot.buffer.contents, 0, slot.buffer.length);
		Memory::AddResident(slot.buffer);
	}
	slot.taken.clear();
	slot.told  = false;
	slot.frame = frame;
	slot.tick  = Sync::CurrentTick();
	return &slot;
}
// The slot that has the records taken in `frame`. Null: not any more.
Slot* Of(uint64_t frame) {
	auto& slot = S().slots[(frame + 1u) % Slots];
	return slot.frame == frame + 1u && slot.buffer != nil ? &slot : nullptr;
}

// Takes these records, one behind the other, on the compute encoder (which ends an open pass); their bounds' addresses
// are not set yet. Null: not.
Slot* Take(std::vector<Taken>& records) {
	auto&                       s        = S();
	auto*                       slot     = Now();
	id<MTLComputePipelineState> pipeline = Compute::BuiltinPipeline("psm_take_records", Kernel, @"psm_take_records");
	if (slot == nullptr || pipeline == nil || records.empty() || slot->taken.size() + records.size() > PerSlot) {
		return nullptr;
	}
	static std::vector<Entry> entries;
	entries.clear();
	// All of a buffer's lie behind one another: they are looked up as one.
	const auto& front = records.front();
	const auto  span  = records.back().address + 20u - front.address;
	const auto  all   = records.back().address >= front.address && front.key != 0 ? Memory::Resolve(front.address, span) : Memory::BufferRef {};
	if (all && all.size >= span) {
		Sync::NoteGpuRead(front.address, span);
	}
	for (auto& record: records) {
		const uint32_t bytes = record.bounds.indexed != 0 ? 20 : 16;
		if (all && all.size >= record.address - front.address + bytes && all.size >= span) {
			record.bounds.address = all.gpu_address + (record.address - front.address);
		} else {
			const auto ref = Memory::Resolve(record.address, bytes);
			if (!ref || ref.size < bytes) {
				return nullptr;
			}
			record.bounds.address = ref.gpu_address;
			Sync::NoteGpuRead(record.address, bytes);
		}
		entries.push_back(record.bounds);
	}
	id<MTLComputeCommandEncoder> encoder = ComputeEncoder();
	const auto                   upload  = Memory::Upload(entries.data(), entries.size() * sizeof(Entry), 16);
	if (encoder == nil || upload.buffer == nil) {
		return nullptr;
	}
	Sync::BeforeDispatch(encoder, true);
	[encoder setComputePipelineState:pipeline];
	[encoder setBuffer:upload.buffer offset:upload.offset atIndex:0];
	[encoder setBuffer:slot->buffer offset:Header + slot->taken.size() * RecordStride atIndex:1];
	[encoder setBuffer:slot->buffer offset:0 atIndex:2];
	[encoder setBytes:&FrameTotal length:sizeof(FrameTotal) atIndex:3];
	[encoder dispatchThreads:MTLSizeMake(entries.size(), 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<size_t>(entries.size(), 32), 1, 1)];
	slot->tick = Sync::CurrentTick();
	slot->taken.insert(slot->taken.end(), records.begin(), records.end());
	s.encoder = Sync::EncoderSerial();
	return slot;
}

// The records at these addresses (sites all of them). Null: not.
Slot* TakeSites(std::span<const uint64_t> addresses, bool used) {
	auto&                     s = S();
	static std::vector<Taken> records;
	records.clear();
	{
		std::lock_guard lock(s.mutex);
		for (const auto address: addresses) {
			const auto* site = s.sites.Find(address);
			if (site == nullptr) {
				return nullptr;
			}
			records.push_back({Sites::EntryOf(*site), address, 0, used});
		}
	}
	auto* slot = Take(records);
	if (slot != nullptr) {
		const auto      first = static_cast<uint32_t>(slot->taken.size() - records.size());
		std::lock_guard lock(s.mutex);
		for (size_t i = 0; i < addresses.size(); i++) {
			if (auto* site = s.sites.Find(addresses[i]); site != nullptr) {
				site->place = first + static_cast<uint32_t>(i);
				site->taken = slot->frame;
			}
		}
	}
	return slot;
}

// A buffer that a kernel has written: if it is one that writes records, they are taken. How many.
size_t TakeBuffer(uint64_t address, uint64_t size, uint64_t key, uint64_t kernel) {
	auto&                     s     = S();
	Buffers::Buffer           buffer {.size = size, .key = key, .frame = Frame(), .kernel = kernel};
	static std::vector<Taken> records;
	records.clear();
	{
		std::lock_guard lock(s.mutex);
		if (const auto* writer = s.writers.Find(key); writer != nullptr) {
			const auto bounds = Writers::EntryOf(*writer);
			buffer.count      = writer->Count(size);
			buffer.first      = writer->first;
			buffer.stride     = writer->stride;
			buffer.elements   = writer->indexed ? writer->elements : 0;
			for (uint32_t i = 0; i < buffer.count; i++) {
				records.push_back({bounds, address + buffer.first + uint64_t {i} * buffer.stride, key, false});
			}
		}
	}
	if (!records.empty()) {
		if (auto* slot = Take(records); slot != nullptr) {
			buffer.taken = true;
			buffer.place = static_cast<uint32_t>(slot->taken.size() - records.size());
		}
	}
	std::lock_guard lock(s.mutex);
	s.buffers.Add(address, buffer);
	return buffer.taken ? records.size() : 0;
}

// A draw uses the record at `address`, which a dispatch wrote: its kernel is known for it from now on. The place of what
// was taken, -1: none was. buffer: null, no dispatch wrote it; base: where it is. The mutex is held.
int UseBuffer(uint64_t address, bool indexed, uint32_t elements, const Buffers::Buffer*& buffer, uint64_t& base) {
	auto&                  s     = S();
	const Buffers::Buffer* found = nullptr;
	base                         = s.buffers.Find(address, indexed ? 20 : 16, found);
	buffer                       = base != 0 ? found : nullptr;
	if (base == 0) {
		return -1;
	}
	(void)s.writers.Use(found->key, static_cast<uint32_t>(address - base), indexed, elements, Frame());
	if (!found->Bounds(indexed, elements)) {
		return -1; // (as one that was not taken: with the new bound, next)
	}
	const auto index = found->Index(address - base);
	return index >= 0 ? static_cast<int>(found->place) + index : -1;
}

// The GPU writes guest memory (Sync::NoteGpuWrite: before what writes it is recorded).
void NoteWrite(uint64_t address, uint64_t size) {
	auto& s = S();
	if (size == 0 || !s.any.load(std::memory_order_relaxed)) {
		return;
	}
	std::lock_guard lock(s.mutex);
	s.buffers.Wrote(address, size, [&s](uint64_t buffer) {
		if (s.stale.size() < 256 && std::ranges::find(s.stale, buffer) == s.stale.end()) {
			s.stale.push_back(buffer);
		}
	});
	s.sites.Wrote(address, size, Frame(), [&s](uint64_t site) {
		if (s.written.size() < 256 && std::ranges::find(s.written, site) == s.written.end()) {
			s.written.push_back(site);
		}
	});
}
void NoteWritesAnywhere() {
	auto& s = S();
	if (s.any.load(std::memory_order_relaxed)) {
		std::lock_guard lock(s.mutex);
		s.sites.WroteAnywhere();
		s.buffers.WroteAnywhere();
	}
}

// What has written over taken records is recorded: they are taken once more.
void TakeAgain() {
	auto& s = S();
	if (s.stale.empty() || Sync::HoldsDispatches()) {
		return;
	}
	static std::vector<uint64_t> list;
	list.clear();
	list.swap(s.stale);
	if (const auto frame = Frame() + 1u; s.again_frame != frame) {
		s.again_frame = frame;
		s.again_count = 0;
	}
	for (const auto address: list) {
		Buffers::Buffer was;
		{
			std::lock_guard        lock(s.mutex);
			const Buffers::Buffer* buffer = nullptr;
			if (s.buffers.Find(address, 16, buffer) != address || buffer->taken || buffer->count == 0) {
				continue; // (there is another now)
			}
			was = *buffer;
		}
		if (s.again_count++ >= MostAgain) {
			return;
		}
		s.again += TakeBuffer(address, was.size, was.key, was.kernel);
	}
}

} // namespace

bool On() noexcept {
	static const bool on = EnvBool("NPS5_PSM_MESH_SAFE", false) && !OnlyWatches() &&
	                       (EnvInt("NPS5_PSM_NATIVE_MESH_INDIRECT", 0) == 3 || EnvInt("NPS5_PSM_NATIVE_MESH_INDIRECT", 0) == 4);
	return on;
}

bool OnlyWatches() noexcept {
	static const bool watches = EnvInt("NPS5_PSM_MESH_SAFE", 0) == 2;
	return watches;
}

void Init() {
	if (On() || OnlyWatches()) {
		Sync::AddMemoryHooks({NoteWrite, NoteWritesAnywhere, nullptr, TakeAgain});
		PSM_LOG("records: NPS5_PSM_MESH_SAFE, counts that the GPU reads are %s",
		        OnlyWatches() ? "watched: every draw is as without it" : "taken and bounded");
	}
}

void Prebuild() {
	Compute::ExpectBuiltin("psm_take_records");
	(void)Compute::BuiltinPipeline("psm_take_records", Kernel, @"psm_take_records");
}

// Whether a record is bounded and its kernel (or it) known. The mutex is held.
static bool IsKnown(uint64_t address, uint64_t frame, bool indexed, uint32_t elements) {
	auto&                  s      = S();
	const Buffers::Buffer* buffer = nullptr;
	if (const auto base = s.buffers.Find(address, 16, buffer); base != 0) {
		return buffer->Index(address - base) >= 0 && buffer->Bounds(indexed, elements) && s.writers.Known(buffer->key, frame);
	}
	return s.sites.Known(address, frame);
}

bool Known(uint64_t address, uint32_t count, uint64_t stride, bool indexed, uint32_t elements) {
	auto&      s     = S();
	const auto frame = Frame();
	bool       known = count != 0;
	{
		std::lock_guard lock(s.mutex);
		for (uint32_t i = 0; i < count && known; i++) {
			known = IsKnown(address + uint64_t {i} * stride, frame, indexed, elements);
		}
	}
	if (!known) {
		s.held.store(frame + 1u, std::memory_order_relaxed);
	}
	return known;
}

// A draw's record was not taken although a dispatch has written it: why. The mutex is held.
static void SayUncopied(const Buffers::Buffer& buffer, uint64_t base, uint64_t address, bool indexed, uint32_t elements) {
	auto&       s   = S();
	const char* why = "nobody knew of any";
	s.uncopied++;
	if (buffer.taken && !buffer.Bounds(indexed, elements)) {
		why = "its draw has a larger index buffer than any before";
		s.larger++;
	} else if (buffer.taken) {
		why = "it is behind those that were";
		s.behind++;
	} else if (buffer.written != 0) {
		why = "something has written there since";
		s.rewritten++;
	} else {
		s.unknown++;
	}
	if (s.said++ % 4096u < 8u && s.said < 40960u) {
		PSM_LOG("records: not taken, %s: +0x%llx of 0x%llx, %llu bytes by kernel %016llx, %u records from +%u every %u; written since 0x%llx, %llu bytes", why,
		        static_cast<ULL>(address - base), static_cast<ULL>(base), static_cast<ULL>(buffer.size), static_cast<ULL>(buffer.kernel), buffer.count,
		        buffer.first, buffer.stride, static_cast<ULL>(buffer.written_at), static_cast<ULL>(buffer.written));
	}
}

void BeginDispatch() noexcept {
	S().bound.clear();
}

void NoteBuffer(uint32_t binding, uint64_t address, uint64_t size) {
	auto& s = S();
	if (size < 16u || size > Writers::LargestBuffer || !s.any.load(std::memory_order_relaxed)) {
		return; // (`any`: nothing of the kind is drawn, or neither word is on)
	}
	for (const auto& bound: s.bound) {
		if (bound.address == address && bound.size == size) {
			return; // (the resources are bound again after a commit)
		}
	}
	s.bound.push_back({address, size, binding});
}

void AfterDispatch(uint64_t kernel) {
	auto& s = S();
	if (s.written.empty() && s.bound.empty() && s.stale.empty()) { // (so it is when neither word is on)
		return;
	}
	static std::vector<uint64_t>     list;
	static std::vector<State::Bound> bound;
	list.clear();
	list.swap(s.written);
	bound.clear();
	bound.swap(s.bound);
	if (Sync::HoldsDispatches()) {
		return; // it may be one of those that writes them, and it has not run: they are taken at the draw
	}
	const auto frame = Frame();
	for (const auto& b: bound) {
		{ // in the middle of another's records: those are taken once more
			std::lock_guard        lock(s.mutex);
			const Buffers::Buffer* buffer = nullptr;
			const auto             base   = s.buffers.Find(b.address, static_cast<uint32_t>(b.size), buffer);
			if (base != 0 && buffer->frame == frame && buffer->count != 0 && (base != b.address || buffer->size != b.size)) {
				continue;
			}
		}
		s.early += TakeBuffer(b.address, b.size, kernel ^ (uint64_t {b.binding} + 1u) * 0x9e3779b97f4a7c15ull, kernel);
	}
	if (!list.empty() && TakeSites(list, false) != nullptr) {
		s.early += list.size();
	}
	TakeAgain();
}

Place ForDraw(uint64_t address, uint32_t count, uint64_t stride, bool indexed, uint32_t elements) {
	auto&          s     = S();
	const uint32_t bytes = indexed ? 20 : 16;
	if (count == 0 || count > 64 || (count > 1 && stride < bytes)) {
		s.refused++;
		return {};
	}
	s.any.store(true, std::memory_order_relaxed);
	const auto                   frame = Frame();
	static std::vector<uint64_t> list;
	list.clear();
	// A buffer whose records were not taken behind its dispatch, as it was not known yet where they are: now.
	for (uint32_t i = 0; i < count; i++) {
		uint64_t base = 0, size = 0, key = 0, kernel = 0;
		{
			std::lock_guard        lock(s.mutex);
			const Buffers::Buffer* buffer = nullptr;
			if (UseBuffer(address + uint64_t {i} * stride, indexed, elements, buffer, base) < 0 && buffer != nullptr) {
				size   = buffer->size;
				key    = buffer->key;
				kernel = buffer->kernel;
			}
		}
		if (size != 0) {
			s.late += TakeBuffer(base, size, key, kernel);
		}
	}
	bool     taken = false;
	uint32_t place = 0;
	{
		std::lock_guard lock(s.mutex);
		for (uint32_t i = 0; i < count; i++) {
			const Buffers::Buffer* buffer = nullptr;
			uint64_t               base   = 0;
			const auto             at     = UseBuffer(address + uint64_t {i} * stride, indexed, elements, buffer, base);
			if (buffer != nullptr) {
				auto* slot = at >= 0 ? Of(buffer->frame) : nullptr;
				if (slot == nullptr || (i != 0 && (!taken || static_cast<uint32_t>(at) != place + i))) {
					s.uncopied++; // (bounded at the draw: psm_draw.mm ClampRecords)
					return {};
				}
				slot->taken[static_cast<size_t>(at)].used = true;
				if (i == 0) {
					taken = true;
					place = static_cast<uint32_t>(at);
				}
				if (i + 1u == count) {
					slot->tick = Sync::CurrentTick();
					s.drawn++;
					return {(__bridge void*)slot->buffer, Header + uint64_t {place} * RecordStride, s.encoder};
				}
				continue;
			}
			const auto* site = s.sites.Use(address + uint64_t {i} * stride, indexed, elements, frame);
			if (site == nullptr) {
				s.refused++;
				return {};
			}
			list.push_back(address + uint64_t {i} * stride);
			taken = count == 1 && site->taken == frame + 1u;
			place = site->place;
		}
		if (list.size() != count) {
			s.refused++; // (some of a dispatch's, some not)
			return {};
		}
	}
	auto* slot = taken ? Now() : nullptr;
	if (slot == nullptr || place >= slot->taken.size()) {
		slot = TakeSites(list, true);
		if (slot == nullptr) {
			s.refused++;
			return {};
		}
		place = static_cast<uint32_t>(slot->taken.size()) - count;
		s.late++;
	} else {
		slot->taken[place].used = true;
		s.drawn++;
	}
	slot->tick = Sync::CurrentTick();
	return {(__bridge void*)slot->buffer, Header + uint64_t {place} * RecordStride, s.encoder};
}

void WatchDraw(uint64_t address, uint32_t count, uint64_t stride, bool indexed, uint32_t elements) {
	auto&          s     = S();
	const uint32_t bytes = indexed ? 20 : 16;
	const auto     frame = Frame();
	(void)Known(address, count, stride, indexed, elements); // (for the line in the log)
	s.any.store(true, std::memory_order_relaxed);
	for (uint32_t i = 0; i < std::min(count, 64u); i++) {
		const auto at = address + uint64_t {i} * stride;
		Entry      bounds;
		uint64_t   key = 0;
		{
			std::lock_guard        lock(s.mutex);
			const Buffers::Buffer* buffer = nullptr;
			uint64_t               base   = 0;
			const auto             place  = UseBuffer(at, indexed, elements, buffer, base);
			if (buffer != nullptr) {
				if (auto* slot = place >= 0 ? Of(buffer->frame) : nullptr; slot != nullptr) {
					slot->taken[static_cast<size_t>(place)].used = true; // the kernel behind its dispatch tells
					s.drawn++;
					continue;
				}
				key = buffer->key;
				SayUncopied(*buffer, base, at, indexed, elements);
				if (const auto* writer = s.writers.Find(key); writer != nullptr) {
					bounds = Writers::EntryOf(*writer);
				}
			} else {
				const auto* site = s.sites.Use(at, indexed, elements, frame);
				if (site == nullptr) {
					s.refused++;
					continue;
				}
				if (site->taken == frame + 1u) {
					if (auto* slot = Of(frame); slot != nullptr && site->place < slot->taken.size()) {
						slot->taken[site->place].used = true;
						s.drawn++;
						continue;
					}
				}
				bounds = Sites::EntryOf(*site);
			}
		}
		const auto tick = Memory::GpuWriteTick(at, bytes);
		uint32_t   record[5] {};
		if ((tick != 0 && !Sync::IsFree(tick)) || !Memory::Read(at, record, bytes)) {
			s.unseen++; // (a record's first frame: whose it is was not known then)
			continue;
		}
		const bool      fits = Fits(bounds, record);
		std::lock_guard lock(s.mutex);
		s.late++;
		if (!fits) {
			SayOver(bounds, at, key, record, "at the draw");
		}
		const auto total = std::min<uint64_t>(uint64_t {record[0]} * record[1], 0xffffffffu);
		if (key != 0) {
			s.writers.Result(key, total, fits, frame);
		} else {
			s.sites.Result(at, total, fits, frame);
		}
	}
}

uint64_t CountOver() noexcept {
	return S().over;
}
uint64_t CountTaken() noexcept {
	return S().drawn;
}
uint64_t CountFree() noexcept {
	return S().free;
}

void FrameEnd() {
	if (!On() && !OnlyWatches()) {
		return;
	}
	auto&      s     = S();
	const auto frame = Frame();
	s.frames++;
	{
		std::lock_guard lock(s.mutex);
		s.buffers.Forget(frame);
		if (s.frames % 64u == 0) {
			s.sites.Forget(frame);
			s.writers.Forget(frame);
		}
	}
	if (!s.any.load(std::memory_order_relaxed)) {
		return;
	}
	for (auto& slot: s.slots) { // (the frame before this one may still draw with its own)
		if (slot.buffer != nil && !slot.told && slot.frame < frame && Sync::IsFree(slot.tick)) {
			Harvest(slot);
		}
	}
	s.counted++;
	if (const auto held = s.held.load(std::memory_order_relaxed); held == 0 || frame + 1u >= held + Remembered) {
		s.free++;
	}
	if (s.frames % 300u == 0) {
		size_t sites = 0, known = 0, writers = 0, known_writers = 0;
		{
			std::lock_guard lock(s.mutex);
			sites         = s.sites.Size();
			known         = s.sites.CountKnown(frame);
			writers       = s.writers.Size();
			known_writers = s.writers.CountKnown(frame);
		}
		PSM_LOG("records: %zu kernels write some, %zu of them known; %zu by their address, %zu known | taken behind their dispatch %llu, once more %llu, draws with one of "
		        "those %llu, taken at the draw %llu, not taken %llu (none known %llu, written since %llu, behind %llu, larger %llu), refused %llu, unseen %llu | OVER THEIR BOUNDS %llu | frames without a wait %llu of %llu%s",
		        writers, known_writers, sites, known, static_cast<ULL>(s.early), static_cast<ULL>(s.again), static_cast<ULL>(s.drawn), static_cast<ULL>(s.late),
		        static_cast<ULL>(s.uncopied), static_cast<ULL>(s.unknown), static_cast<ULL>(s.rewritten), static_cast<ULL>(s.behind), static_cast<ULL>(s.larger), static_cast<ULL>(s.refused), static_cast<ULL>(s.unseen), static_cast<ULL>(s.over), static_cast<ULL>(s.free),
		        static_cast<ULL>(s.counted), OnlyWatches() ? " (only watched)" : "");
	}
}

} // namespace Libs::Graphics::Psm::Records
