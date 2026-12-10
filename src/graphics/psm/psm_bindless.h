#ifndef KYTY_GRAPHICS_PSM_BINDLESS_H_
#define KYTY_GRAPHICS_PSM_BINDLESS_H_

// psm: descriptor set 1 = the recompiler's bindless images (BindlessBindings.h; what the Vulkan
// build's host_gpu/renderer/pipeline/bindlessTable.* does). NPS5_PSM_BINDLESS=1, off by default.
//
// The shader turns a key into a slot of an image array:
//   slot = translation[region + key], region and key count from two words of the flattened SRT that
//   the host patches per stage (BindlessHeapUse); key >= count reads translation[0] = slot 0, a null
//   texture; "pending" (not looked at yet) samples slot 2, also null, and raises feedback[region +
//   key] for the host. A runtime image (BindlessHeapUse::runtime) looks the 8 T# dwords it loaded
//   itself up in a hash table (runtime table: T# -> translation index) and requests a missing one.
//
// In Metal: set 1 binding b = [[buffer(BindlessBufferIndex + b)]], bound by Bind(). An image array is
// a buffer of MTLResourceIDs. Nothing the GPU may still read changes its meaning:
//   - a slot of an image array keeps its texture (one slot per texture object and array); in a full
//     array a slot no key names any more is given away, after the work that could read it;
//   - a key whose texture changes gets a new version of its heap's region (the region is per dispatch:
//     the patched word), when the old one was used by work that has not completed. Only "pending"
//     turns into a slot in place;
//   - the requests of a tick are read when that tick has completed (a ring of request buffers).
// Every texture a live key names is looked up again (Host::texture) in every tick that uses its heap,
// which keeps it alive and its contents current; its T# is read again at every use. A key no shader
// sampled for a while is forgotten (its feedback word still holds the host's mark): its T# may name
// memory that holds something else by now.
//
// Recording thread.

#include "graphics/psm/psm_bind.h"
#include "graphics/psm/psm_texture.h"
#include "graphics/shader/recompiler/ir/BindlessBindings.h"
#include "graphics/shader/recompiler/ir/ResourceSnapshot.h"

#include <array>
#include <cstdint>
#include <deque>
#include <map>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>

namespace Libs::Graphics::Psm {

class BindlessTable {
public:
	struct Host {
		uint64_t (*tick)()      = nullptr; // the tick being recorded
		uint64_t (*completed)() = nullptr; // the newest tick the GPU has completed
		// Guest bytes (false: not all mapped).
		bool (*read)(uint64_t address, void* out, uint64_t size) = nullptr;
		// GetTexture. May commit (the tick changes; the caller resolves its stage again then).
		TextureRef (*texture)(const uint32_t* words, const ViewUse& use) = nullptr;
		Prospero::TextureNumericClass (*numeric)(Prospero::BufferFormat format) = nullptr;
		ViewUse (*view)(const ShaderRecompiler::IR::ImageResource& resource) = nullptr;
		void (*resident)(id<MTLAllocation> allocation) = nullptr;
	};
	struct Options {
		uint32_t entries = 4u << 20u; // translation (and feedback) words
		uint32_t slots   = 65536;     // of each image array
		uint32_t eager   = 256; // heaps of at most this many keys are resolved whole, without feedback
		uint32_t budget  = 256; // keys resolved for the first time in one tick
		uint32_t age     = 4096; // ticks after which a key nothing sampled is forgotten (0: never)
		bool     volumes_as_arrays = false; // CodegenOptions::bindless_3d_as_array
		bool     runtime_int       = false; // CodegenOptions::runtime_int_images
	};
	struct Stats {
		uint64_t stages = 0, lookups = 0, flagged = 0, requests = 0, versions = 0, changed = 0;
		uint64_t full = 0, evicted = 0, idle = 0;
		uint32_t heaps = 0, keys = 0, slots = 0, used = 0;
	};

	BindlessTable(id<MTLDevice> device, const Host& host, const Options& options);
	BindlessTable(const BindlessTable&)            = delete;
	BindlessTable& operator=(const BindlessTable&) = delete;

	// Before a draw or dispatch: takes the flags and requests of completed work, brings every heap
	// the stage uses up to date and patches its two words of `flattened_srt`. `targets`: the
	// textures it may sample that the GPU writes (TextureRef::base; NoteSampled).
	void Prepare(const std::vector<ShaderRecompiler::IR::BindlessHeapUse>& uses,
	             const std::vector<ShaderRecompiler::IR::ImageResource>&   images,
	             std::vector<uint32_t>& flattened_srt, std::vector<id<MTLTexture>>& targets);
	// Set 1 on an encoder (in the tick of Prepare).
	void Bind(id<MTLCommandEncoder> encoder, EncoderStage stage) const;
	[[nodiscard]] Stats GetStats() const;

	static constexpr uint32_t Arrays      = 4;    // BindlessImages2D .. BindlessImages3D
	static constexpr uint32_t RuntimeKeys = 8192; // of each array's runtime heap

private:
	using Words = std::array<uint32_t, 8>;
	struct Key {
		uint32_t index    = 0;
		uint32_t entry    = ShaderRecompiler::IR::BindlessPending; // the translation word
		bool     resolved = false;
		Words    words {};
		__unsafe_unretained id<MTLTexture> target = nil;
	};
	struct Heap {
		ShaderRecompiler::IR::BindlessHeapUse use; // image, mapping_offset, size: of the first use
		uint32_t binding = 0;
		ViewUse  view, array_view;
		bool     one_d    = false;
		bool     eager    = false; // every key is resolved, none is forgotten
		uint32_t region   = 0; // in translation words (0: none)
		uint32_t capacity = 0; // keys the region holds
		uint64_t used     = 0; // last tick that used this version of the region
		uint64_t checked  = 0; // last tick every key's texture was looked up in
		std::vector<Key>                       keys; // those a shader asked for
		std::unordered_map<uint32_t, uint32_t> at;   // key index -> position in keys
		std::vector<Words>                     runtime_words; // of a runtime heap's key indices
	};
	struct Region {
		uint32_t first = 0, size = 0;
		uint64_t tick = 0;
	};
	struct Requests {
		id<MTLBuffer> buffer = nil;
		uint64_t      tick   = 0; // last tick that may write it
		bool          used   = false;
	};

	[[nodiscard]] id<MTLBuffer> Buffer(uint64_t bytes, NSString* label);
	void                        Poll(); // once per tick: feedback flags and requests
	void                        ForgetIdleKeys(uint64_t tick);
	Heap* FindHeap(const ShaderRecompiler::IR::BindlessHeapUse& use,
	               const ShaderRecompiler::IR::ImageResource& resource, uint32_t entries);
	bool     AllocateRegion(Heap& heap, uint32_t capacity); // a new version, with the old contents
	void     AddKey(Heap& heap, uint32_t index);
	void     Update(Heap& heap);
	void     SetEntry(Heap& heap, Key& key, uint32_t entry);
	bool     ReadKey(const Heap& heap, uint32_t index, uint32_t* words) const;
	uint32_t Resolve(const Heap& heap, Key& key);
	uint32_t SlotOf(uint32_t array, uint64_t resource_id);
	void     Reference(const Heap& heap, uint32_t entry, bool add); // of the slot an entry names
	void     Request(const uint32_t* record);

	id<MTLDevice> m_device;
	Host          m_host;
	Options       m_options;
	id<MTLBuffer> m_images[Arrays], m_translation, m_feedback, m_runtime;
	std::array<Requests, 4> m_requests;
	uint32_t                m_request = 0; // the active one
	uint64_t                m_polled = UINT64_MAX, m_budget_tick = UINT64_MAX;
	uint32_t                m_budget = 0;
	uint64_t                m_next_age = 0;
	std::deque<Heap>        m_heaps;
	Heap*                   m_runtime_heaps[Arrays] {};
	std::map<std::pair<uint32_t, Words>, uint32_t>  m_runtime_keys; // (array, T#) -> key
	std::unordered_map<uint64_t, uint32_t>          m_slots[Arrays]; // resource id -> slot
	uint32_t                                        m_next_slot[Arrays] {};
	std::vector<uint32_t>                           m_slot_keys[Arrays]; // keys that name each slot
	std::deque<Region>                              m_free_slots[Arrays]; // named by none since tick
	uint32_t                                        m_next_region = 0;
	std::vector<Region>                             m_retired; // reusable once their tick completed
	std::vector<uint8_t>                            m_scratch;
	Stats                                           m_stats;
};

} // namespace Libs::Graphics::Psm

#endif // __OBJC__

#endif // KYTY_GRAPHICS_PSM_BINDLESS_H_
