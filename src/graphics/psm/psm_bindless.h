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
#include "graphics/psm/psm_bindless_bulk.h"
#include "graphics/psm/psm_bindless_sametick.h"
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

// NPS5_PSM_BINDLESS_NULL_LOG=1 (diagnostic, default off): a key whose T# resolves to a null texture is logged
// once per T# (first 128): why (BindlessNullReason), its heap binding and the 8 T# dwords. Anything other than
// exactly "1" is off.
enum class BindlessNullReason : uint8_t { NullDescriptor, OneD, Numeric, Type, NoTexture };
[[nodiscard]] inline const char* BindlessNullReasonName(BindlessNullReason r) {
	switch (r) {
		case BindlessNullReason::NullDescriptor: return "null-descriptor";
		case BindlessNullReason::OneD: return "1d-heap";
		case BindlessNullReason::Numeric: return "numeric-class";
		case BindlessNullReason::Type: return "image-type";
		case BindlessNullReason::NoTexture: return "no-texture";
	}
	return "?";
}
[[nodiscard]] inline bool BindlessNullLogOn(const char* v) {
	return v != nullptr && v[0] == '1' && v[1] == '\0';
}

// NPS5_PSM_BINDLESS_LOG=1 (diagnostic, default off): every key whose T# resolves to a texture is logged once per
// binding and T# (first 256): binding, heap base/table offset/stride (runtime heap: rt 1), key, the Metal pixel
// format and swizzle of the view, its size, and the 8 T# dwords (for format/swizzle checks of sampled textures).
// With NPS5_PSM_DUMP_TEXTURES=<n>, the textures resolved in a dumped frame are pictured too (bl_<binding>_<key>_...).
// Anything other than exactly "1" is off.
[[nodiscard]] inline bool BindlessLogOn(const char* v) {
	return v != nullptr && v[0] == '1' && v[1] == '\0';
}
// A Metal swizzle channel as a letter (MTLTextureSwizzle: 0 zero, 1 one, 2 red, 3 green, 4 blue, 5 alpha).
[[nodiscard]] constexpr char SwizzleLetter(unsigned s) {
	constexpr char letters[] = {'0', '1', 'r', 'g', 'b', 'a'};
	return s < 6 ? letters[s] : '?';
}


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
		// psm_bindless_publish.h (both or neither): whether a residency set has uncommitted additions; commits them.
		bool (*residency_dirty)()  = nullptr;
		void (*commit_residency)() = nullptr;
		// NPS5_PSM_BINDLESS_KEEP (psm_bindless_keep.h; all three or none): BIND_PLAN's rule for a texture answer
		// (TexturePlanGlobal, TexturePlanSurfaceGen, TexturePlanTouch).
		uint64_t (*plan_global)()                  = nullptr;
		uint64_t (*surface_gen)(const void* surface) = nullptr;
		uint64_t (*touch)(void* surface)           = nullptr;
		// NPS5_PSM_BINDLESS_SAME_TICK (psm_bindless_sametick.h): Memory::Version of a guest range (null: never skipped).
		uint64_t (*version)(uint64_t address, uint64_t size) = nullptr;
		// NPS5_PSM_BINDLESS_SAME_TICK=2: the guest bytes of a range in place (null: not all mapped).
		const void* (*bytes)(uint64_t address, uint64_t size) = nullptr;
	};
	struct Options {
		uint32_t entries = 4u << 20u; // translation (and feedback) words
		uint32_t slots   = 65536;     // of each image array
		uint32_t eager   = 256; // heaps of at most this many keys are resolved whole, without feedback
		uint32_t budget  = 256; // keys resolved for the first time in one tick
		uint32_t age     = 4096; // ticks after which a key nothing sampled is forgotten (0: never)
		bool     volumes_as_arrays = false; // CodegenOptions::bindless_3d_as_array
		bool     runtime_int       = false; // CodegenOptions::runtime_int_images
		// NPS5_PSM_BINDLESS_RESIDENT_FIRST (psm_bindless_publish.h, default 1): a texture is resident before a word that
		// ticks in flight read names it; one residency commit per Prepare (publish_batch) or per word. 0: only counted.
		bool     resident_first    = true;
		bool     publish_batch     = true;
		// NPS5_PSM_BINDLESS_RESIDENT_FIRST=3 (psm_bindless_publish.h CopyFirst): such a word goes into a new copy of its
		// region when an older tick not known complete reads the region (a running command buffer). Off: in place.
		bool     copy_first        = false;
		// NPS5_PSM_BINDLESS_KEEP: 0 every key is looked up again in every tick that uses its heap; 1 a key with the
		// same T# keeps its word while BIND_PLAN's rule holds for its texture; 2 looked up all the same, compared.
		int      keep              = 0;
		// NPS5_PSM_BINDLESS_BULK (psm_bindless_bulk.h): the T#s of a plain heap in a few clustered reads.
		bool     bulk              = false;
		// NPS5_PSM_BINDLESS_SAME_TICK (psm_bindless_sametick.h): a heap checked again in the same tick with the same
		// span (1: page version, 2: bytes) and keys is not read again; targets kept as a list per heap. 0 off.
		int      same_tick         = 0;
	};
	struct Stats {
		uint64_t stages = 0, lookups = 0, flagged = 0, requests = 0, versions = 0, changed = 0;
		uint64_t full = 0, evicted = 0, idle = 0;
		uint64_t publish_hazards = 0, publish_commits = 0; // psm_bindless_publish.h
		uint64_t publish_batched = 0; // words written after their Prepare's one commit
		uint64_t publish_copies  = 0; // copy_first: regions copied before such a word (BindlessPublish::CopyFirst)
		uint64_t kept = 0, keep_checked = 0, keep_wrong = 0; // NPS5_PSM_BINDLESS_KEEP
		uint64_t eager_big = 0; // heaps of more than 256 keys resolved whole (NPS5_PSM_FEEDBACK_DROP)
		uint64_t read_keys = 0, read_clusters = 0, read_clustered = 0; // T# reads: alone, clustered, keys in clusters
		uint64_t same_tick_skips = 0, updates = 0; // NPS5_PSM_BINDLESS_SAME_TICK: heap updates left out / of all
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
	[[nodiscard]] const Options& GetOptions() const { return m_options; }
	[[nodiscard]] const void*    TranslationForTests() const { return m_translation.contents; } // (the words, tests)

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
		// NPS5_PSM_BINDLESS_KEEP: what BIND_PLAN's rule saw when the word was looked up (global 0: may not be kept).
		void*    surface = nullptr;
		uint64_t global = 0, gen = 0, serial = 0;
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
		uint64_t used_before = 0; // the tick before `used` that used it (copy_first: the newest older reader)
		uint64_t checked  = 0; // last tick every key's texture was looked up in
		std::vector<Key>                       keys; // those a shader asked for
		std::unordered_map<uint32_t, uint32_t> at;   // key index -> position in keys
		std::vector<Words>                     runtime_words; // of a runtime heap's key indices
		BindlessBulk::Plan                     bulk;          // NPS5_PSM_BINDLESS_BULK: the cluster plan of `keys`
		bool                                   bulk_dirty = true; // a key was added or forgotten since the plan
		// NPS5_PSM_BINDLESS_SAME_TICK: key-set epoch (added/forgotten), the span of the keys at span_epoch, the last
		// full check, the targets list (rebuilt when target_epoch moved past targets_epoch).
		uint64_t                               key_epoch = 1, span_epoch = 0;
		uint32_t                               span_low = 1, span_high = 0;
		BindlessSameTick::Seen                 seen;
		std::vector<uint8_t>                   span_copy; // =2: the span's bytes before the last full check
		uint64_t                               span_address = 0;
		mutable uint64_t                       target_epoch = 1; // (Resolve moves it: a const heap)
		uint64_t                               targets_epoch = 0;
		std::vector<__unsafe_unretained id<MTLTexture>> targets; // (as Key::target: not owned)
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
	// needed_commit: the word waited for the residency commit (PublishDeferred); copy_first copies the region first.
	void     SetEntry(Heap& heap, Key& key, uint32_t entry, bool needed_commit = false);
	// psm_bindless_publish.h, batched: whether this word must wait for the residency commit; the words that waited.
	[[nodiscard]] bool NeedsCommit(uint32_t entry) const;
	void               PublishDeferred();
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
	struct Deferred {
		Heap*    heap  = nullptr;
		size_t   key   = 0; // position in heap->keys
		uint32_t entry = 0;
	};
	std::vector<Deferred> m_deferred; // Update -> PublishDeferred, within one Prepare
	Heap*                   m_runtime_heaps[Arrays] {};
	std::map<std::pair<uint32_t, Words>, uint32_t>  m_runtime_keys; // (array, T#) -> key
	std::unordered_map<uint64_t, uint32_t>          m_slots[Arrays]; // resource id -> slot
	uint32_t                                        m_next_slot[Arrays] {};
	std::vector<uint32_t>                           m_slot_keys[Arrays]; // keys that name each slot
	std::deque<Region>                              m_free_slots[Arrays]; // named by none since tick
	uint32_t                                        m_next_region = 0;
	std::vector<Region>                             m_retired; // reusable once their tick completed
	std::vector<uint8_t>                            m_scratch;
	std::vector<uint8_t>                            m_cluster_ok; // per cluster of the heap being updated: its read worked
	Stats                                           m_stats;
};

} // namespace Libs::Graphics::Psm

#endif // __OBJC__

#endif // KYTY_GRAPHICS_PSM_BINDLESS_H_
