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
#include <vector>

namespace Libs::Graphics::Psm::Records {

namespace {

// state: [0] records over their bounds, [1] vertices x instances so far, in 16s. out: five dwords, vertices x instances,
// 1 (fitted) or 2 (not). Each word of the game's is read once: the game may write them meanwhile.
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
  if (!fits) atomic_fetch_add_explicit(state, 1u, memory_order_relaxed);
  device uint* d = out + i * 8u;
  d[0] = vertices; d[1] = fits ? instances : 0u; d[2] = first; d[3] = third; d[4] = fourth;
  d[5] = uint(min(total, 0xfffffffful)); d[6] = fits ? 1u : 2u; d[7] = 0u;
}
)";

constexpr uint32_t Slots = 8, PerSlot = 2000, Header = 256;

// The records taken in one frame.
struct Slot {
	id<MTLBuffer>         buffer = nil;
	uint64_t              frame = 0, tick = 0; // frame + 1; the last tick that uses it
	std::vector<uint64_t> addresses;
};
struct State {
	std::mutex            mutex; // the sites
	Sites                 sites;
	std::atomic<bool>     any {false}; // a draw used one
	// The recording thread's:
	Slot                  slots[Slots];
	std::vector<uint64_t> written; // to take behind the dispatch that is being recorded
	uint64_t              encoder = 0;
	uint64_t              early = 0, late = 0, refused = 0, over = 0, frames = 0;
	uint64_t              unseen = 0; // OnlyWatches(): written by the GPU in a way that nobody looked behind
};
State& S() {
	static auto* state = new State; // never destroyed: the GPU uses it
	return *state;
}

uint64_t Frame() {
	return GetCounters().presents.load(std::memory_order_relaxed);
}

// What the GPU has made of a slot's records.
void Harvest(const Slot& slot) {
	auto&       s     = S();
	const auto* bytes = static_cast<const uint8_t*>(slot.buffer.contents);
	s.over += *reinterpret_cast<const uint32_t*>(bytes);
	std::lock_guard lock(s.mutex);
	for (size_t i = 0; i < slot.addresses.size(); i++) {
		uint32_t record[8];
		std::memcpy(record, bytes + Header + i * RecordStride, sizeof(record));
		if (record[6] != 0) {
			s.sites.Result(slot.addresses[i], record[5], record[6] == 1, slot.frame - 1u);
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
		std::memset(slot.buffer.contents, 0, Header + slot.addresses.size() * RecordStride);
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
	slot.addresses.clear();
	slot.frame = frame;
	slot.tick  = Sync::CurrentTick();
	return &slot;
}

// Takes the records at these addresses (sites all of them), one behind the other, on the compute encoder (which ends an
// open pass). Null: not.
Slot* Take(std::span<const uint64_t> addresses) {
	auto&                       s        = S();
	auto*                       slot     = Now();
	id<MTLComputePipelineState> pipeline = Compute::BuiltinPipeline("psm_take_records", Kernel, @"psm_take_records");
	if (slot == nullptr || pipeline == nil || addresses.empty() || slot->addresses.size() + addresses.size() > PerSlot) {
		return nullptr;
	}
	static std::vector<Entry> entries;
	entries.clear();
	{
		std::lock_guard lock(s.mutex);
		for (const auto address: addresses) {
			const auto* site = s.sites.Find(address);
			if (site == nullptr) {
				return nullptr;
			}
			entries.push_back(Sites::EntryOf(*site));
		}
	}
	for (size_t i = 0; i < addresses.size(); i++) {
		const uint32_t bytes = entries[i].indexed != 0 ? 20 : 16;
		const auto     ref   = Memory::Resolve(addresses[i], bytes);
		if (!ref || ref.size < bytes) {
			return nullptr;
		}
		entries[i].address = ref.gpu_address;
		Sync::NoteGpuRead(addresses[i], bytes);
	}
	id<MTLComputeCommandEncoder> encoder = ComputeEncoder();
	const auto                   upload  = Memory::Upload(entries.data(), entries.size() * sizeof(Entry), 16);
	if (encoder == nil || upload.buffer == nil) {
		return nullptr;
	}
	const auto first = static_cast<uint32_t>(slot->addresses.size());
	Sync::BeforeDispatch(encoder, true);
	[encoder setComputePipelineState:pipeline];
	[encoder setBuffer:upload.buffer offset:upload.offset atIndex:0];
	[encoder setBuffer:slot->buffer offset:Header + uint64_t {first} * RecordStride atIndex:1];
	[encoder setBuffer:slot->buffer offset:0 atIndex:2];
	[encoder setBytes:&FrameTotal length:sizeof(FrameTotal) atIndex:3];
	[encoder dispatchThreads:MTLSizeMake(entries.size(), 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<size_t>(entries.size(), 32), 1, 1)];
	slot->tick = Sync::CurrentTick();
	s.encoder  = Sync::EncoderSerial();
	std::lock_guard lock(s.mutex);
	for (size_t i = 0; i < addresses.size(); i++) {
		slot->addresses.push_back(addresses[i]);
		if (auto* site = s.sites.Find(addresses[i]); site != nullptr) {
			site->place = first + static_cast<uint32_t>(i);
			site->taken = slot->frame;
		}
	}
	return slot;
}

// The GPU writes guest memory (Sync::NoteGpuWrite: before what writes it is recorded).
void NoteWrite(uint64_t address, uint64_t size) {
	auto& s = S();
	if (size == 0 || !s.any.load(std::memory_order_relaxed)) {
		return;
	}
	std::lock_guard lock(s.mutex);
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
	}
}

} // namespace

bool On() noexcept {
	static const bool on = EnvBool("NPS5_PSM_MESH_SAFE", false) && !OnlyWatches() && EnvInt("NPS5_PSM_NATIVE_MESH_INDIRECT", 0) == 3;
	return on;
}

bool OnlyWatches() noexcept {
	static const bool watches = EnvInt("NPS5_PSM_MESH_SAFE", 0) == 2;
	return watches;
}

void Init() {
	if (On() || OnlyWatches()) {
		Sync::AddMemoryHooks({NoteWrite, NoteWritesAnywhere, nullptr});
		PSM_LOG("records: NPS5_PSM_MESH_SAFE, counts that the GPU reads are %s",
		        OnlyWatches() ? "watched: every draw is as without it" : "taken and bounded");
	}
}

bool Known(uint64_t address, uint32_t count, uint64_t stride) {
	auto&           s     = S();
	const auto      frame = Frame();
	std::lock_guard lock(s.mutex);
	for (uint32_t i = 0; i < count; i++) {
		if (!s.sites.Known(address + uint64_t {i} * stride, frame)) {
			return false;
		}
	}
	return count != 0;
}

void AfterDispatch() {
	auto& s = S();
	if (s.written.empty()) { // (so it is when neither word is on)
		return;
	}
	static std::vector<uint64_t> list;
	list.clear();
	list.swap(s.written);
	if (Sync::HoldsDispatches()) {
		return; // it may be one of those that writes them, and it has not run: they are taken at the draw
	}
	if (Take(list) != nullptr) {
		s.early += list.size();
	}
}

Place ForDraw(uint64_t address, uint32_t count, uint64_t stride, bool indexed, uint32_t elements) {
	auto&          s     = S();
	const uint32_t bytes = indexed ? 20 : 16;
	if (count == 0 || count > 64 || (count > 1 && stride < bytes)) {
		s.refused++;
		return {};
	}
	const auto                   frame = Frame();
	static std::vector<uint64_t> list;
	list.clear();
	bool     taken = false;
	uint32_t place = 0;
	{
		std::lock_guard lock(s.mutex);
		for (uint32_t i = 0; i < count; i++) {
			const auto* site = s.sites.Use(address + uint64_t {i} * stride, indexed, elements, frame);
			if (site == nullptr) {
				s.refused++;
				return {};
			}
			list.push_back(address + uint64_t {i} * stride);
			taken = count == 1 && site->taken == frame + 1u;
			place = site->place;
		}
	}
	s.any.store(true, std::memory_order_relaxed);
	auto* slot = taken ? Now() : nullptr;
	if (slot == nullptr) {
		place = 0;
		slot  = Now();
		if (slot != nullptr) {
			place = static_cast<uint32_t>(slot->addresses.size());
			slot  = Take(list);
		}
		if (slot == nullptr) {
			s.refused++;
			return {};
		}
		s.late++;
	}
	slot->tick = Sync::CurrentTick();
	return {(__bridge void*)slot->buffer, Header + uint64_t {place} * RecordStride, s.encoder};
}

void WatchDraw(uint64_t address, uint32_t count, uint64_t stride, bool indexed, uint32_t elements) {
	auto&          s     = S();
	const uint32_t bytes = indexed ? 20 : 16;
	const auto     frame = Frame();
	for (uint32_t i = 0; i < std::min(count, 64u); i++) {
		const auto at = address + uint64_t {i} * stride;
		Entry      bounds;
		{
			std::lock_guard lock(s.mutex);
			const auto*     site = s.sites.Use(at, indexed, elements, frame);
			if (site == nullptr) {
				s.refused++;
				continue;
			}
			if (site->taken == frame + 1u) {
				continue; // the kernel behind its dispatch tells
			}
			bounds = Sites::EntryOf(*site);
		}
		s.any.store(true, std::memory_order_relaxed);
		const auto tick = Memory::GpuWriteTick(at, bytes);
		uint32_t   record[5] {};
		if ((tick != 0 && !Sync::IsFree(tick)) || !Memory::Read(at, record, bytes)) {
			s.unseen++; // (a record's first frame: whose it is was not known then)
			continue;
		}
		const bool fits = Fits(bounds, record);
		s.late++;
		s.over += fits ? 0 : 1;
		std::lock_guard lock(s.mutex);
		s.sites.Result(at, std::min<uint64_t>(uint64_t {record[0]} * record[1], 0xffffffffu), fits, frame);
	}
}

uint64_t CountOver() noexcept {
	return S().over;
}

void FrameEnd() {
	if (!On() && !OnlyWatches()) {
		return;
	}
	auto& s = S();
	if (++s.frames % 64u == 0) {
		std::lock_guard lock(s.mutex);
		s.sites.Forget(Frame());
	}
	if (s.frames % 300u == 0 && s.any.load(std::memory_order_relaxed)) {
		size_t sites = 0, known = 0;
		{
			std::lock_guard lock(s.mutex);
			sites = s.sites.Size();
			known = s.sites.CountKnown(Frame());
		}
		PSM_LOG("records: %zu, %zu of them known | taken behind their dispatch %llu, at the draw %llu, refused %llu, unseen %llu | OVER THEIR BOUNDS %llu%s",
		        sites, known, static_cast<unsigned long long>(s.early), static_cast<unsigned long long>(s.late),
		        static_cast<unsigned long long>(s.refused), static_cast<unsigned long long>(s.unseen), static_cast<unsigned long long>(s.over),
		        OnlyWatches() ? " (only watched)" : "");
	}
}

} // namespace Libs::Graphics::Psm::Records
