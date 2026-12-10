#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_METAREADSTATE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_METAREADSTATE_H_

// nps5 rylight: compute reads of hardware metadata (HTILE / CMASK) as data.
//
// On the console the depth block keeps a depth target's HTILE and the colour block a colour
// target's CMASK up to date for every tile a draw touches; some engines read those bytes from
// compute as a free "tile has geometry" mask (a compute pass loads the HTILE words through the
// console's HTILE address equation and keeps the tiles whose zmask is not 0). Kyty never writes
// them: draws do not update HTILE, and a write-only fill of a registered HTILE is consumed as a
// clear (the dispatch does not run). A compute read of metadata gets whatever bytes the memory
// holds (stale bytes of a transient pool, zeros, an old fill), so such a mask is garbage.
//
// Stage 1b, KYTY_CS_PREFILL=<cs hash>:<buffer index>:<hex word>[,...] (renderer only, default
// off, read once): a listed program's listed buffer binding that the program reads and does not
// write is bound, for that dispatch only, to a host scratch buffer that holds the word in every
// dword (SubstituteBinding), instead of the guest bytes. Guest memory is never written: the first
// form filled the guest range on the GPU, and when that range was transient memory that images
// reuse later in the frame, the fill bytes reached those images (an alias record marked as taking
// the buffer bytes uploaded them at its next bind: saturated blocks in the scene colour).
// HTILE 0xFFFC000F = expanded, full depth range, zmask 15; CMASK 0xFFFFFFFF = every tile
// expanded.
// nps5 rylight5: an item may end in :<hex byte size> (hash:index:word:size). It then serves only a
// binding of exactly that range; a binding of another size keeps its guest bytes. For a program
// that reads the metadata of several targets when not all of them are in the state the word
// stands for: "every tile expanded" is only true of a target Kyty cleared and drew. A target
// whose draws all were dropped (a program Kyty skips) was never written on the host; its guest
// metadata bytes still hold the game's own clear fill, which is its true state (no tile touched).
//
// Header only (no Vulkan objects), unit tested without a GPU (tests/CsPrefillTests.cpp).

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::MetaReadState {

// One KYTY_CS_PREFILL item.
struct PrefillEntry {
	uint64_t hash   = 0; // guest compute shader hash
	uint32_t buffer = 0; // index of the program's buffer binding
	uint32_t word   = 0; // the dword the bound range is filled with
	uint64_t size   = 0; // nps5 rylight5: only a binding of this byte range (0 = any)
};

// Parses a hexadecimal number of at most `max_digits` digits (0x optional), the whole text.
[[nodiscard]] constexpr bool ParseHex(std::string_view text, uint32_t max_digits,
                                      uint64_t& value) noexcept {
	if (text.size() >= 2 && text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) {
		text.remove_prefix(2);
	}
	if (text.empty() || text.size() > max_digits) {
		return false;
	}
	uint64_t result = 0;
	for (const char c: text) {
		uint32_t digit = 0;
		if (c >= '0' && c <= '9') {
			digit = static_cast<uint32_t>(c - '0');
		} else if (c >= 'a' && c <= 'f') {
			digit = static_cast<uint32_t>(c - 'a') + 10u;
		} else if (c >= 'A' && c <= 'F') {
			digit = static_cast<uint32_t>(c - 'A') + 10u;
		} else {
			return false;
		}
		result = (result << 4u) | digit;
	}
	value = result;
	return true;
}

// A decimal buffer index (a program has far fewer bindings than this).
[[nodiscard]] constexpr bool ParseIndex(std::string_view text, uint32_t& value) noexcept {
	constexpr uint32_t MaxIndex = 1023;
	if (text.empty() || text.size() > 4) {
		return false;
	}
	uint32_t result = 0;
	for (const char c: text) {
		if (c < '0' || c > '9') {
			return false;
		}
		result = result * 10u + static_cast<uint32_t>(c - '0');
	}
	if (result > MaxIndex) {
		return false;
	}
	value = result;
	return true;
}

[[nodiscard]] constexpr std::string_view Trim(std::string_view text) noexcept {
	while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) {
		text.remove_prefix(1);
	}
	while (!text.empty() && (text.back() == ' ' || text.back() == '\t')) {
		text.remove_suffix(1);
	}
	return text;
}

// KYTY_CS_PREFILL's list. Unset, empty or "0" = off. Items are separated by commas; an item that
// is not <hex hash, nonzero, at most 16 digits>:<decimal index, at most 1023>:<hex word, at most
// 8 digits>[:<hex byte size, nonzero, at most 16 digits>] is rejected (counted, the others kept),
// and so is a repeated (hash, index) pair (the first one stays), unless both items carry a size and
// the sizes differ (nps5 rylight6: one word per byte range of the same binding, e.g. a 0x4000
// surface "every tile expanded" and a 0x1000 surface "no tile touched" read by one kernel).
struct PrefillList {
	std::vector<PrefillEntry> entries;
	uint32_t                  rejected = 0;

	[[nodiscard]] bool Active() const noexcept { return !entries.empty(); }
	[[nodiscard]] bool Lists(uint64_t hash) const noexcept {
		return std::any_of(entries.begin(), entries.end(),
		                   [hash](const PrefillEntry& entry) { return entry.hash == hash; });
	}
	[[nodiscard]] const PrefillEntry* Find(uint64_t hash, uint32_t buffer) const noexcept {
		for (const auto& entry: entries) {
			if (entry.hash == hash && entry.buffer == buffer) {
				return &entry;
			}
		}
		return nullptr;
	}
	// nps5 rylight6: whether a new item {hash, buffer, size} would serve a byte range an earlier
	// item already serves (an unsized item serves every range).
	[[nodiscard]] bool Conflicts(uint64_t hash, uint32_t buffer, uint64_t size) const noexcept {
		return std::any_of(entries.begin(), entries.end(), [=](const PrefillEntry& entry) {
			return entry.hash == hash && entry.buffer == buffer &&
			       (entry.size == 0 || size == 0 || entry.size == size);
		});
	}

	[[nodiscard]] static PrefillList Parse(const char* text) {
		PrefillList list;
		if (text == nullptr) {
			return list;
		}
		std::string_view rest(text);
		if (Trim(rest).empty() || Trim(rest) == "0") {
			return list;
		}
		while (true) {
			const auto comma = rest.find(',');
			const auto item  = Trim(rest.substr(0, comma));
			if (!item.empty()) {
				const auto first  = item.find(':');
				const auto second = first == std::string_view::npos ? std::string_view::npos
				                                                    : item.find(':', first + 1u);
				const auto third  = second == std::string_view::npos ? std::string_view::npos
				                                                     : item.find(':', second + 1u);
				const bool sized  = third != std::string_view::npos;
				uint64_t   hash = 0, word = 0, size = 0;
				uint32_t   index = 0;
				const bool ok =
				    second != std::string_view::npos &&
				    (!sized || (item.find(':', third + 1u) == std::string_view::npos &&
				                ParseHex(Trim(item.substr(third + 1u)), 16, size) && size != 0)) &&
				    ParseHex(Trim(item.substr(0, first)), 16, hash) && hash != 0 &&
				    ParseIndex(Trim(item.substr(first + 1u, second - first - 1u)), index) &&
				    ParseHex(Trim(item.substr(second + 1u, sized ? third - second - 1u
				                                                 : std::string_view::npos)),
				             8, word);
				if (!ok || list.Conflicts(hash, index, size)) {
					list.rejected++;
				} else {
					list.entries.push_back({hash, index, static_cast<uint32_t>(word), size});
				}
			}
			if (comma == std::string_view::npos) {
				break;
			}
			rest.remove_prefix(comma + 1u);
		}
		return list;
	}
};

// KYTY_CS_PREFILL, read once.
[[nodiscard]] inline const PrefillList& PrefillRequest() {
	static const PrefillList list = PrefillList::Parse(std::getenv("KYTY_CS_PREFILL"));
	return list;
}

// Why a listed binding keeps its guest bytes.
enum class PrefillSkip : uint8_t {
	None,      // substituted
	Written,   // the program writes the binding (or uses atomics on it): its own data
	NotRead,   // the program does not read it
	Unbound,   // no binding (no address, nothing mapped, or no such buffer index)
	TooLarge,  // more than MaxPrefillBytes (an unbounded V#; no metadata surface is that large)
	OtherSize, // nps5 rylight5: the item names another byte range (hash:index:word:size)
};

[[nodiscard]] constexpr const char* SkipName(PrefillSkip skip) noexcept {
	switch (skip) {
		case PrefillSkip::None: return "none";
		case PrefillSkip::Written: return "written";
		case PrefillSkip::NotRead: return "not-read";
		case PrefillSkip::Unbound: return "unbound";
		case PrefillSkip::TooLarge: return "too-large";
		case PrefillSkip::OtherSize: return "other-size";
	}
	return "?";
}

// Larger metadata surfaces do not exist (an 8K depth target's HTILE is about 2 MiB).
inline constexpr uint64_t MaxPrefillBytes = uint64_t {64} << 20u;

// Whether a listed binding is served from the word's scratch buffer. range: the descriptor range
// the renderer bound for it (0 = no binding).
// only_size: the item's byte range (0 = any).
[[nodiscard]] constexpr PrefillSkip PrefillDecision(bool read, bool written, uint64_t range,
                                                    uint64_t only_size = 0) noexcept {
	if (written) {
		return PrefillSkip::Written;
	}
	if (!read) {
		return PrefillSkip::NotRead;
	}
	if (range == 0) {
		return PrefillSkip::Unbound;
	}
	if (range > MaxPrefillBytes) {
		return PrefillSkip::TooLarge;
	}
	if (only_size != 0 && range != only_size) {
		return PrefillSkip::OtherSize;
	}
	return PrefillSkip::None;
}

// Stage 1b: the substitution of one bound read-only buffer. The renderer bound
// {buffer, offset, range} for the guest range and packed the offset adjustment (guest base minus
// the aligned descriptor offset) into the shader data; the shader reads at adjustment + its
// byte offset, below `range`. The scratch buffer holds the word in every dword from its start, so
// binding it at offset 0 with the same range (and the adjustment kept) makes every in-range read
// return the word. Nothing else changes: no guest byte is written, no image or buffer-cache state
// (ownership, known fills, metadata clears) is touched, and no GPU command is recorded (the
// scratch is host memory written once before any submission that reads it).
template <typename Descriptor, typename Handle>
[[nodiscard]] constexpr bool SubstituteBinding(Descriptor& descriptor, Handle scratch,
                                               uint64_t scratch_size) noexcept {
	if (descriptor.range == 0 || descriptor.range > scratch_size) {
		return false;
	}
	descriptor.buffer = scratch;
	descriptor.offset = 0;
	return true;
}

// The scratch size for a range: whole 64 KiB granules, so a few growths cover every binding.
[[nodiscard]] constexpr uint64_t ScratchBytes(uint64_t range) noexcept {
	constexpr uint64_t Granule = uint64_t {64} << 10u;
	return range == 0 ? Granule : (range + Granule - 1u) / Granule * Granule;
}

// KYTY_ALIAS_WRITE_SUPERSEDES (TextureCache::SupersedeAliasBufferBytes): whether a whole GPU write
// of one image record ends the pending buffer bytes of `other`: another live colour record of the
// same texel grid (same guest range, same grid, same samples) that still takes buffer bytes at its
// next bind. Those bytes are older than the write.
struct AliasRecord {
	bool registered      = false;
	bool depth           = false; // a stencil association record (depth_id)
	bool buffer_modified = false;
	bool same_range      = false; // other.info.data == image.info.data
	bool same_grid       = false; // SameAliasGrid(other, image)
	bool same_samples    = false;
};
[[nodiscard]] constexpr bool AliasWriteSupersedes(const AliasRecord& other) noexcept {
	return other.registered && !other.depth && other.buffer_modified && other.same_range &&
	       other.same_grid && other.same_samples;
}

// KYTY_META_DROP_COVERED (TextureCache::DropCoveredMetas): whether an HTILE key inside a colour or
// storage image's GPU write is stale: its depth target is gone, or it was not used in this or the
// previous guest frame (a target used in this frame or the last keeps its key: its next clear may
// come before its next bind).
[[nodiscard]] constexpr bool MetaKeyStale(bool htile, bool owner_live, uint64_t owner_frame,
                                          uint64_t frame) noexcept {
	return htile && (!owner_live || owner_frame + 1u < frame);
}

// KYTY_CS_INPUT_ZERO=<cs hash>:<image slot>[,...] (default off, at most 8 entries).
struct InputZeroEntry {
	uint64_t hash  = 0; // guest compute shader hash
	uint32_t slot  = 0; // index of the program's image binding
	uint64_t count = 0; // uses, for log throttling
	// ryfog KYTY_CS_INPUT_FILL_UNLESS_WRITTEN: dispatches left alone, yield/act changes (log)
	uint64_t yields     = 0;
	uint32_t flips      = 0;
	bool     yielding   = false;
	uint64_t last_yield = UINT64_MAX; // ryfog _HOLD: last frame a counting write was seen
	uint64_t holds      = 0;          // dispatches left alone by the hold alone
	uint64_t writers[4] {};           // distinct counting writers seen (log)
};

[[nodiscard]] inline std::vector<InputZeroEntry> ParseInputZero(const char* text) {
	std::vector<InputZeroEntry> list;
	std::string_view            rest(text != nullptr ? text : "");
	while (!rest.empty() && list.size() < 8) {
		const auto comma = rest.find(',');
		const auto item  = Trim(rest.substr(0, comma));
		const auto colon = item.find(':');
		uint64_t   hash  = 0;
		uint32_t   slot  = 0;
		if (colon != std::string_view::npos && ParseHex(Trim(item.substr(0, colon)), 16, hash) &&
		    hash != 0 && ParseIndex(Trim(item.substr(colon + 1u)), slot)) {
			list.push_back({hash, slot, 0});
		}
		if (comma == std::string_view::npos) {
			break;
		}
		rest.remove_prefix(comma + 1u);
	}
	return list;
}

// Whether a listed entry clears this program's slot: the program matches, the slot is a bound
// image of the program, and the program does not write it (read-only input).
[[nodiscard]] constexpr bool InputZeroApplies(const InputZeroEntry& entry, uint64_t program_hash,
                                              size_t program_images, size_t bound_images,
                                              bool slot_written) noexcept {
	return entry.hash == program_hash && entry.slot < program_images && entry.slot < bound_images &&
	       !slot_written;
}

// nps5 rylight8 KYTY_CS_INPUT_FILL=<cs hash>:<image
// slot>:<w0>[:<w1>[:<w2>[:<w3>]]][/<first>[-<last>]][@<gate>][,...] (diagnostic, default off, at
// most 16 entries): like KYTY_CS_INPUT_ZERO, but the read-only image is cleared to the given raw
// clear words (hex, 32 bit; the Vulkan clear colour union: float bits for float/unorm/snorm
// formats, integers for uint formats; missing words are 0). With @<gate> the entry acts only while
// the file <KYTY_CS_INPUT_FILL_GATE>/<gate> exists (re-checked once per guest frame), so one run
// can compare with and without the fill. nps5 ryfog3: an optional /<first>[-<last>] after the words
// (before @<gate>) limits the clear to those array layers (volume images: depth slices; decimal,
// inclusive, clamped to the image; no last = to the end). Entries act in list order, so a ranged
// entry after a whole-image one overrides its slices (PPSA34056: froxel fog from a start slice on,
// near slices left clear).
struct InputFillEntry {
	uint64_t    hash = 0;                 // guest compute shader hash
	uint32_t    slot = 0;                 // index of the program's image binding
	uint32_t    words[4] {};              // raw clear colour words
	std::string gate;                     // empty: always on
	uint64_t    count       = 0;          // uses, for log throttling
	uint32_t    first_layer = 0;          // ryfog3: first cleared layer / slice
	uint32_t    last_layer  = UINT32_MAX; // ryfog3: last cleared layer / slice (inclusive)
	// ryfog KYTY_CS_INPUT_FILL_UNLESS_WRITTEN: dispatches left alone, yield/act changes (log)
	uint64_t yields     = 0;
	uint32_t flips      = 0;
	bool     yielding   = false;
	uint64_t last_yield = UINT64_MAX; // ryfog _HOLD: last frame a counting write was seen
	uint64_t holds      = 0;          // dispatches left alone by the hold alone
	uint64_t writers[4] {};           // distinct counting writers seen (log)
};

// ryfog3: the layers an entry clears in an image of `total` layers (volume: depth slices);
// count 0 = none (range starts past the image).
struct InputFillSpan {
	uint32_t base  = 0;
	uint32_t count = 0;
};
[[nodiscard]] inline InputFillSpan InputFillLayers(const InputFillEntry& entry,
                                                   uint32_t              total) noexcept {
	if (total == 0 || entry.first_layer >= total) {
		return {};
	}
	const uint32_t last = entry.last_layer < total - 1u ? entry.last_layer : total - 1u;
	return {entry.first_layer, last - entry.first_layer + 1u};
}

// A gate name: 1..32 characters of [A-Za-z0-9_-] (a plain file name, no paths).
[[nodiscard]] constexpr bool ValidGateName(std::string_view name) noexcept {
	if (name.empty() || name.size() > 32) {
		return false;
	}
	for (const char c: name) {
		const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
		                (c >= '0' && c <= '9') || c == '_' || c == '-';
		if (!ok) {
			return false;
		}
	}
	return true;
}

// The KYTY_CS_INPUT_FILL syntax with another entry cap (nps5 rydust: KYTY_PS_INPUT_FILL keeps 32).
[[nodiscard]] inline std::vector<InputFillEntry> ParseInputFillCapped(const char* text,
                                                                      size_t      cap) {
	std::vector<InputFillEntry> list;
	std::string_view            rest(text != nullptr ? text : "");
	while (!rest.empty() && list.size() < cap) {
		const auto       comma = rest.find(',');
		std::string_view item  = Trim(rest.substr(0, comma));
		InputFillEntry   entry;
		bool             ok = true;
		if (const auto at = item.find('@'); at != std::string_view::npos) {
			const auto gate = Trim(item.substr(at + 1u));
			ok              = ValidGateName(gate);
			entry.gate      = std::string(gate);
			item            = Trim(item.substr(0, at));
		}
		// ryfog3: /<first>[-<last>] layer range
		if (const auto slash = item.find('/'); ok && slash != std::string_view::npos) {
			const auto range = Trim(item.substr(slash + 1u));
			const auto dash  = range.find('-');
			item             = Trim(item.substr(0, slash));
			ok               = ParseIndex(Trim(range.substr(0, dash)), entry.first_layer);
			if (ok && dash != std::string_view::npos) {
				ok = ParseIndex(Trim(range.substr(dash + 1u)), entry.last_layer) &&
				     entry.last_layer >= entry.first_layer;
			}
		}
		// fields: hash, slot, 1..4 words
		std::string_view fields[6];
		uint32_t         n = 0;
		while (ok) {
			const auto colon = item.find(':');
			if (n == 6) {
				ok = false;
				break;
			}
			fields[n++] = Trim(item.substr(0, colon));
			if (colon == std::string_view::npos) {
				break;
			}
			item.remove_prefix(colon + 1u);
		}
		ok            = ok && n >= 3;
		uint64_t hash = 0;
		ok = ok && ParseHex(fields[0], 16, hash) && hash != 0 && ParseIndex(fields[1], entry.slot);
		for (uint32_t k = 2; ok && k < n; k++) {
			uint64_t word       = 0;
			ok                  = ParseHex(fields[k], 8, word);
			entry.words[k - 2u] = static_cast<uint32_t>(word);
		}
		if (ok) {
			entry.hash = hash;
			list.push_back(std::move(entry));
		}
		if (comma == std::string_view::npos) {
			break;
		}
		rest.remove_prefix(comma + 1u);
	}
	return list;
}

[[nodiscard]] inline std::vector<InputFillEntry> ParseInputFill(const char* text) {
	return ParseInputFillCapped(text, 16);
}

// nps5 rydust KYTY_PS_INPUT_STANDIN=<ps hash>:<image slot>:<w0>[:<w1>[:<w2>[:<w3>]]][@<gate>][,...]
// (descriptors.cpp RenderExecutor::ApplyPsStandIns; default off, at most 32 entries; the
// KYTY_CS_INPUT_FILL item syntax, a /<layers> range is accepted and ignored): a listed pixel
// program's read-only image binding at the slot is bound to a stand-in image instead of the image
// its T# names: a host-only 1x1 (1x1x1 for a 3D binding) image of the binding's format and
// dimensionality, cleared once to the raw words (the Vulkan clear-colour union: float bits for
// float / unorm / snorm formats, integers for integer formats). Only the listed draws read it; the
// guest image and every other reader of it are untouched, and nothing is cleared per draw. For an
// input whose producer the title dropped and whose placeholder (a shared default texture) reads as
// zero: PPSA34056 under -noraytracing binds its black 3D default texture where the lit particle
// programs read the per-emitter lighting volume that only ray-traced passes write.
// KYTY_PS_INPUT_STANDIN_ONLY=<address> limits the entries to bindings of that placeholder.
[[nodiscard]] inline std::vector<InputFillEntry> ParsePsInputStandIn(const char* text) {
	return ParseInputFillCapped(text, 32);
}

// The entries of `list` that act on this draw's pixel program, in list order, at most one per slot
// (the first listed entry of a slot wins): program, slot in range of the program's and the bound
// images, slot read-only, gate (if any) open, and with `only` != 0 (KYTY_PS_INPUT_STANDIN_ONLY) the
// slot's T# base (`base_of(slot)`) is that placeholder address.
template <typename Written, typename GateOpen, typename BaseOf>
[[nodiscard]] inline std::vector<size_t>
PlanPsStandIns(const std::vector<InputFillEntry>& list, uint64_t program_hash,
               size_t program_images, size_t bound_images, Written written, GateOpen gate_open,
               uint64_t only, BaseOf base_of) {
	std::vector<size_t> out;
	for (size_t i = 0; i < list.size(); i++) {
		const auto& entry = list[i];
		if (entry.hash != program_hash || entry.slot >= program_images ||
		    entry.slot >= bound_images || written(entry.slot) ||
		    !(entry.gate.empty() || gate_open(entry.gate)) ||
		    (only != 0 && base_of(entry.slot) != only)) {
			continue;
		}
		bool taken = false;
		for (const size_t k: out) {
			taken = taken || list[k].slot == entry.slot;
		}
		if (!taken) {
			out.push_back(i);
		}
	}
	return out;
}

// nps5 revB: KYTY_PS_INPUT_STANDIN_ONLY. Unset or empty: 0 (no filter). A hex address (0x
// optional): that address. Anything else (junk, trailing characters, 0): PsStandInOnlyNone, an
// address no T# base has, so a mistyped filter replaces nothing instead of every listed binding.
inline constexpr uint64_t     PsStandInOnlyNone = UINT64_MAX;
[[nodiscard]] inline uint64_t ParsePsStandInOnly(const char* text) {
	if (text == nullptr || text[0] == '\0') {
		return 0;
	}
	char*      end   = nullptr;
	const auto value = std::strtoull(text, &end, 16);
	if (end == text || *end != '\0' || value == 0 || text[0] == '-') {
		return PsStandInOnlyNone;
	}
	return value;
}

// nps5 revB: whether a stand-in (TextureCache::GetStandInImage: 1x1 or 1x1x1, one level, one layer,
// one sample) can stand for a binding of this shape. Not a cube view (six faces), not multisampled,
// and not a binding whose shader selects among several levels (Dynamic mips: one view per level).
struct PsStandInShape {
	bool     cube_view    = false;
	uint32_t samples      = 1;
	uint32_t dynamic_mips = 0; // Dynamic mip mode: the shader's level count; 0 otherwise
};
[[nodiscard]] inline bool PsStandInShapeFits(const PsStandInShape& shape) {
	return !shape.cube_view && shape.samples <= 1 && shape.dynamic_mips <= 1;
}

// nps5 revB: the stand-in binding's view: the binding's view type, format and swizzle over the
// stand-in's only level and layer (a view of the T#'s levels or layers does not fit a 1-level,
// 1-layer image: Image::FindView exits on it), no minimum LOD.
template <typename ViewInfo>
void PsStandInView(ViewInfo& view) {
	view.base_level  = 0;
	view.level_count = 1;
	view.base_layer  = 0;
	view.layer_count = 1;
	view.min_lod     = 0;
}

// Whether a fill entry acts on this dispatch: as InputZeroApplies, and its gate (if any) is open.
[[nodiscard]] inline bool InputFillApplies(const InputFillEntry& entry, uint64_t program_hash,
                                           size_t program_images, size_t bound_images,
                                           bool slot_written, bool gate_open) noexcept {
	return entry.hash == program_hash && entry.slot < program_images && entry.slot < bound_images &&
	       !slot_written && (entry.gate.empty() || gate_open);
}

// nps5 rayreview: what a list switch's parser kept. ParseInputZero (at most 8 entries) and
// ParseInputFill (KYTY_CS_INPUT_FILL, KYTY_CS_SKIP_FILL; at most 16) skip a malformed item and
// every valid item past their cap without a word, so a typo in a rig row (a hash digit, a missing
// slot) silently loses that fill. ReportList re-parses item by item: the items in the text (empty
// ones between commas do not count), the entries kept, the refused items (the first one quoted) and
// the valid items past the cap. renderCompute.cpp prints FormatListReport once when the variable is
// set.
struct ListReport {
	uint32_t           items    = 0;
	uint32_t           kept     = 0;
	uint32_t           refused  = 0;
	uint32_t           over_cap = 0;
	std::string        first_refused;
	[[nodiscard]] bool Clean() const noexcept { return refused == 0 && over_cap == 0; }
};

// `parse(text)` is the list's parser (ParseInputZero / ParseInputFill), `cap` its entry cap.
template <typename Parse>
[[nodiscard]] inline ListReport ReportList(const char* text, size_t cap, Parse&& parse) {
	ListReport       r;
	std::string_view rest(text != nullptr ? text : "");
	size_t           valid = 0;
	while (!rest.empty()) {
		const auto comma = rest.find(',');
		const auto item  = Trim(rest.substr(0, comma));
		if (!item.empty()) {
			r.items++;
			const std::string one(item);
			if (parse(one.c_str()).size() == 1u) {
				valid++;
			} else {
				r.refused++;
				if (r.first_refused.empty()) {
					r.first_refused = one;
				}
			}
		}
		if (comma == std::string_view::npos) {
			break;
		}
		rest.remove_prefix(comma + 1u);
	}
	r.over_cap = valid > cap ? static_cast<uint32_t>(valid - cap) : 0u;
	r.kept     = static_cast<uint32_t>(valid) - r.over_cap;
	return r;
}

// "KYTY_CS_INPUT_FILL: 7 entries kept of 7 items" (+ "; WARNING: 1 refused (first 'x'), 2 past the
// 16-entry cap").
[[nodiscard]] inline std::string FormatListReport(std::string_view name, const ListReport& r,
                                                  size_t cap) {
	std::string line = std::string(name) + ": " + std::to_string(r.kept) + " entries kept of " +
	                   std::to_string(r.items) + " items";
	if (!r.Clean()) {
		line += "; WARNING:";
		if (r.refused != 0) {
			std::string first = r.first_refused.substr(0, 80);
			line += " " + std::to_string(r.refused) + " refused (malformed; first '" + first + "')";
		}
		if (r.over_cap != 0) {
			line += std::string(r.refused != 0 ? "," : "") + " " + std::to_string(r.over_cap) +
			        " past the " + std::to_string(cap) + "-entry cap (dropped)";
		}
	}
	return line;
}

// nps5 rycs KYTY_CS_SKIP_FILL=<cs hash>:<image slot>:<w0>[:<w1>[:<w2>[:<w3>]]][@<gate>][,...]
// (default off, at most 16 entries, the KYTY_CS_INPUT_FILL syntax; ParseInputFill reads it): a
// listed compute program is NOT dispatched; each listed WRITTEN image slot is cleared to the raw
// words instead, as if the program had written that constant. For a producer whose output is
// replaced by a constant anyway (PPSA34056 under -noraytracing: the GI upsample kernel whose
// per-pixel GI image the four tile-lighting kernels read and KYTY_CS_INPUT_FILL overwrites). The
// other outputs of the program keep their old contents, so list only programs whose unlisted
// outputs nobody else reads (e.g. their own temporal history).
[[nodiscard]] inline bool SkipFillApplies(const InputFillEntry& entry, uint64_t program_hash,
                                          size_t program_images, size_t bound_images,
                                          bool slot_written, bool gate_open) noexcept {
	return entry.hash == program_hash && entry.slot < program_images && entry.slot < bound_images &&
	       slot_written && (entry.gate.empty() || gate_open);
}

// The entries naming one program: its dispatch is skipped only when at least one entry names it
// and EVERY entry naming it applies (an output that cannot be cleared means the program runs).
// -> indices into `list` of the entries to clear; empty = dispatch as usual.
// written(slot) -> bool: the program writes that image slot; gate_open(gate) -> bool.
template <typename Written, typename GateOpen>
[[nodiscard]] std::vector<size_t>
PlanSkipFill(const std::vector<InputFillEntry>& list, uint64_t program_hash, size_t program_images,
             size_t bound_images, Written written, GateOpen gate_open) {
	std::vector<size_t> out;
	for (size_t i = 0; i < list.size(); i++) {
		const auto& entry = list[i];
		if (entry.hash != program_hash) {
			continue;
		}
		const bool slot_written = entry.slot < program_images && written(entry.slot);
		if (!SkipFillApplies(entry, program_hash, program_images, bound_images, slot_written,
		                     entry.gate.empty() || gate_open(entry.gate))) {
			return {};
		}
		out.push_back(i);
	}
	return out;
}

// nps5 rycs KYTY_CS_INPUT_FILL_AFTER_SKIP=1 (default off): an input fill is left out when a skip
// fill cleared the SAME image (texture cache id incl. generation) with the SAME words earlier in
// the SAME guest frame: the skipped producer's output already holds the constant. In a frame
// without the producer (or after the image was re-created) the input fill clears as before.
// Assumes nothing else writes that image between the producer and its readers in a frame (true
// for the PPSA34056 GI image: passtrace l6A + 40/40 rygpu1 captures, rycs-2026-12-07.md).
struct SkipFillMarks {
	struct Mark {
		uint64_t image = 0;
		uint32_t words[4] {};
	};
	uint64_t          frame = UINT64_MAX;
	std::vector<Mark> marks;

	void Note(uint64_t frame_now, uint64_t image, const uint32_t (&words)[4]) {
		if (frame_now != frame) {
			frame = frame_now;
			marks.clear();
		}
		for (auto& mark: marks) {
			if (mark.image == image) {
				std::copy(std::begin(words), std::end(words), std::begin(mark.words));
				return;
			}
		}
		if (marks.size() < 64) {
			Mark mark;
			mark.image = image;
			std::copy(std::begin(words), std::end(words), std::begin(mark.words));
			marks.push_back(mark);
		}
	}
	[[nodiscard]] bool Covers(uint64_t frame_now, uint64_t image,
	                          const uint32_t (&words)[4]) const noexcept {
		if (frame_now != frame) {
			return false;
		}
		for (const auto& mark: marks) {
			if (mark.image == image) {
				return std::equal(std::begin(words), std::end(words), std::begin(mark.words));
			}
		}
		return false;
	}
};

// nps5 ryfog KYTY_CS_INPUT_FILL_UNLESS_WRITTEN=1 | <cs hash>[,<cs hash>...] (default off): a
// KYTY_CS_INPUT_ZERO / KYTY_CS_INPUT_FILL entry leaves its image alone for a dispatch when ANOTHER
// compute program (a different shader hash) wrote that image (same guest base address) earlier in
// the SAME guest frame: the producer the fill stands in for ran, so its output is kept. "1" = every
// entry; a hash list = only entries whose reader program is listed. In a frame where no other
// program wrote the image the entry acts as before. For a stand-in fill of a pass the title skips
// under one option and runs under another (Rayman fog: the froxel injection, KYTY_CS_INPUT_FILL on
// the temporal pass e2e5d3d7 / integration b48ff38a).
// KYTY_CS_INPUT_FILL_UNLESS_WRITTEN_BY=<cs hash>[,...] (optional): only writes by these programs
// count (default: any other program).
struct UnlessWrittenSetup {
	bool                  all = false;
	std::vector<uint64_t> readers; // empty with all = false: off
	std::vector<uint64_t> writers; // empty: any writer
	[[nodiscard]] bool    Enabled() const noexcept { return all || !readers.empty(); }
	[[nodiscard]] bool    Guards(uint64_t reader) const noexcept {
		return all || std::find(readers.begin(), readers.end(), reader) != readers.end();
	}
	[[nodiscard]] bool Counts(uint64_t writer) const noexcept {
		return writers.empty() ||
		       std::find(writers.begin(), writers.end(), writer) != writers.end();
	}
};

// A comma list of 16-digit-max hex hashes (at most 64; bad items are skipped).
[[nodiscard]] inline std::vector<uint64_t> ParseHashList(const char* text) {
	std::vector<uint64_t> out;
	std::string_view      rest(text != nullptr ? text : "");
	while (!rest.empty() && out.size() < 64) {
		const auto comma = rest.find(',');
		uint64_t   hash  = 0;
		if (ParseHex(Trim(rest.substr(0, comma)), 16, hash) && hash != 0) {
			out.push_back(hash);
		}
		if (comma == std::string_view::npos) {
			break;
		}
		rest.remove_prefix(comma + 1u);
	}
	return out;
}

[[nodiscard]] inline UnlessWrittenSetup ParseUnlessWritten(const char* readers,
                                                           const char* writers) {
	UnlessWrittenSetup     setup;
	const std::string_view r = Trim(std::string_view(readers != nullptr ? readers : ""));
	if (r == "1") {
		setup.all = true;
	} else if (!r.empty() && r != "0") {
		setup.readers = ParseHashList(readers);
	}
	setup.writers = ParseHashList(writers);
	return setup;
}

// The compute writes of the current guest frame: guest image base -> the first two different
// writer programs (enough to tell "another program than the reader" for any reader).
struct CsWriteMarks {
	struct Mark {
		uint64_t first  = 0;
		uint64_t second = 0; // a writer different from first, 0 = none yet
	};
	uint64_t                           frame = UINT64_MAX;
	std::unordered_map<uint64_t, Mark> marks; // newest frame only; at most 4096 images
	static constexpr size_t            kMaxMarks = 4096;

	void Note(uint64_t frame_now, uint64_t address, uint64_t writer) {
		if (address == 0 || writer == 0) {
			return;
		}
		if (frame_now != frame) {
			frame = frame_now;
			marks.clear();
		}
		if (const auto it = marks.find(address); it != marks.end()) {
			if (it->second.first != writer && it->second.second == 0) {
				it->second.second = writer;
			}
			return;
		}
		if (marks.size() < kMaxMarks) {
			marks.emplace(address, Mark {writer, 0});
		}
	}
	// The writer of `address` in this frame that is not `reader`, or 0.
	[[nodiscard]] uint64_t OtherWriter(uint64_t frame_now, uint64_t address,
	                                   uint64_t reader) const noexcept {
		if (frame_now != frame || address == 0) {
			return 0;
		}
		const auto it = marks.find(address);
		if (it == marks.end()) {
			return 0;
		}
		return it->second.first != reader ? it->second.first : it->second.second;
	}
};

// The decision for one zero / fill entry at one dispatch: the writer that makes it yield (0 = act
// as before). paused = the live KYTY_CS_INPUT_FILL_UNLESS_WRITTEN_PAUSE (guard off, fills as
// before).
[[nodiscard]] inline uint64_t FillYieldsTo(const UnlessWrittenSetup& setup,
                                           const CsWriteMarks& marks, bool paused, uint64_t reader,
                                           uint64_t address, uint64_t frame) noexcept {
	if (paused || !setup.Enabled() || !setup.Guards(reader)) {
		return 0;
	}
	return marks.OtherWriter(frame, address, reader);
}

// nps5 ryfog KYTY_CS_INPUT_FILL_UNLESS_WRITTEN_HOLD=<frames> (default 0 = decide per frame): once
// an entry yielded to a counting writer, it keeps yielding for that many guest frames even in a
// frame where no counting write of its image was seen (the producer wrote another transient copy,
// or ran a frame earlier): the stand-in fill never comes back for single frames between real
// producer frames (a fill frame inside a temporal filter = a flash). After `hold` frames without a
// counting write the entry acts again (a level without the producer). `last` = the entry's last
// yield frame (UINT64_MAX = never). -> true = leave the image alone. The _HOLD value (rayreview
// 12-09): decimal frames 0..kMaxHoldFrames; anything else (a sign, a unit, hex, a value past the
// cap) is 0 = per frame, so a typo never holds a fill off for the rest of the run ("-1" through
// strtoul was ~4e9).
constexpr uint32_t               kMaxHoldFrames = 100000;
[[nodiscard]] constexpr uint32_t ParseHoldFrames(const char* value) noexcept {
	if (value == nullptr || value[0] == '\0') {
		return 0;
	}
	uint32_t n = 0;
	for (const char* p = value; *p != '\0'; p++) {
		if (*p < '0' || *p > '9') {
			return 0;
		}
		n = n * 10u + static_cast<uint32_t>(*p - '0');
		if (n > kMaxHoldFrames) {
			return 0;
		}
	}
	return n;
}

[[nodiscard]] inline bool FillHoldYield(uint64_t writer, uint64_t frame, uint32_t hold,
                                        uint64_t& last) noexcept {
	if (writer != 0) {
		last = frame;
		return true;
	}
	return hold != 0 && last != UINT64_MAX && frame >= last && frame - last <= hold;
}

// Notes one dispatch's written images (guest bases) when the guard is on and the writer counts.
inline void NoteCsWrite(const UnlessWrittenSetup& setup, CsWriteMarks& marks, uint64_t frame,
                        uint64_t writer, uint64_t address) {
	if (setup.Enabled() && setup.Counts(writer)) {
		marks.Note(frame, address, writer);
	}
}

} // namespace Libs::Graphics::MetaReadState

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_METAREADSTATE_H_
