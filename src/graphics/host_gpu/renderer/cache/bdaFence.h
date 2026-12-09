#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_BDAFENCE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_BDAFENCE_H_

#include "graphics/shader/recompiler/ir/BdaFenceInfo.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

// KYTY_BDA_FENCE=0|verify|1 (default 0; nps5 ryfence = rysettle design E). A program that stores
// through BDA (ShaderInfo::bda_writes) is settled synchronously after each dispatch: the GPU is
// drained to learn the pages it wrote (BufferCache::SettleBdaWrites). Design E bounds those pages
// at record time instead:
//  F0 the recompiler proves which sources decide the program's store V#s (BdaWriteSlice.h);
//  F1 the program logs a witness: every word that decision read (where, which value) and the V#s;
//  F2 certificate: before dispatch k+1 every witnessed word of dispatch k still holds its value at
//     the same place (guest memory readable and not GPU-modified), and the host-checked sources
//     (user data words, SRT words, dispatch size, the bound V#s the slice reads) are equal. The
//     program then computes the same V#s;
//  F3 fence: the union of those V#s' extents under the emitter's OOB_SELECT rules (VsharpExtent);
//     a mode or shape whose extent is not bounded gives no fence;
//  F7 after the settle every written page and logged store must lie inside the fence (a miss is
//     a bug: counted, logged, the program stays synchronous).
// verify: the synchronous settle runs unchanged; certificate, fence and the miss check are computed
// beside it (this header). 1: the lazy settle on the fence (S2, bdaLazySettle.h).
// Pure logic (no Vulkan, no logging): tests/BdaFenceTests.cpp drives it with synthetic data.
namespace Libs::Graphics::BdaFence {

using Info        = ShaderRecompiler::IR::BdaFence::Info;
using SourceFacts = ShaderRecompiler::IR::BdaFence::SourceFacts;
using EntryKind   = ShaderRecompiler::IR::BdaFence::EntryKind;
using Entry       = std::array<uint32_t, 8>;

enum class Mode : uint8_t { Off, Verify, On };

[[nodiscard]] inline Mode ParseMode(const char* value) noexcept {
	if (value == nullptr || value[0] == '\0' || std::strcmp(value, "0") == 0 ||
	    std::strcmp(value, "off") == 0) {
		return Mode::Off;
	}
	return std::strcmp(value, "verify") == 0 ? Mode::Verify : Mode::On;
}

[[nodiscard]] constexpr const char* ModeName(Mode mode) noexcept {
	return mode == Mode::On ? "on" : mode == Mode::Verify ? "verify" : "off";
}

// Why a settle has no valid certificate (or fence).
enum class Why : uint8_t {
	Valid,
	First,      // no witness of the previous dispatch
	Ineligible, // the static slice is not host-checkable
	Empty,      // the previous dispatch logged nothing (e.g. a host MSL override)
	Overflow,   // more entries than the witness holds
	Shape,      // an entry the program info does not describe
	Conflict,   // one address witnessed with two values
	Context,    // user data, SRT, dispatch size or a bound V# changed
	Value,      // a witnessed word changed
	Unreadable, // a witnessed word is unmapped, GPU-modified or pending a GPU write
	Extent,     // a V# whose store extent is not bounded (OOB mode, swizzle, index)
	Count,
};
constexpr size_t                    WhyCount = static_cast<size_t>(Why::Count);
[[nodiscard]] constexpr const char* WhyName(Why why) noexcept {
	constexpr const char* names[] = {"valid",    "first",      "ineligible", "empty",
	                                 "overflow", "shape",      "conflict",   "context",
	                                 "value",    "unreadable", "extent"};
	return static_cast<size_t>(why) < WhyCount ? names[static_cast<size_t>(why)] : "?";
}

[[nodiscard]] constexpr uint64_t VsharpBase(const std::array<uint32_t, 4>& w) noexcept {
	return w[0] | (static_cast<uint64_t>(w[1] & 0xffffu) << 32u);
}

// The record-time values of the host-checked sources of one dispatch.
struct Context {
	std::vector<std::pair<uint32_t, uint32_t>>
	                        user_data; // (register, value) of the slice's registers
	std::vector<uint32_t>   srt;       // the slice's SRT words (or the whole SRT)
	std::array<uint32_t, 3> groups {};
	bool                    groups_known = false;
	// Dense binding -> its V# words (first four dwords), for the bindings the slice reads.
	std::vector<std::pair<uint32_t, std::array<uint32_t, 4>>> bindings;
	bool incomplete = false; // a source the host cannot read

	bool operator==(const Context&) const = default;

	[[nodiscard]] const std::array<uint32_t, 4>* Binding(uint32_t binding) const {
		for (const auto& [b, words]: bindings) {
			if (b == binding) return &words;
		}
		return nullptr;
	}
};

// Builds a dispatch's context. `binding_words(b, words)` fills dense binding b's V# words (false:
// unknown); `srt_gpu_filled(offset)` tells a flat SRT word the GPU fills (its host value is a
// placeholder).
template <typename BindingWords, typename SrtGpuFilled>
[[nodiscard]] Context MakeContext(const Info& info, std::span<const uint32_t> user_data,
                                  std::span<const uint32_t>      flat,
                                  const std::array<uint32_t, 3>& groups, bool groups_known,
                                  BindingWords&& binding_words, SrtGpuFilled&& srt_gpu_filled) {
	Context ctx;
	for (uint32_t reg = 0; reg < user_data.size(); reg++) {
		if (info.user_data_high || (reg < 64u && ((info.user_data_mask >> reg) & 1u) != 0)) {
			ctx.user_data.emplace_back(reg, user_data[reg]);
		}
	}
	for (uint32_t reg = static_cast<uint32_t>(user_data.size()); !info.user_data_high && reg < 64u;
	     reg++) {
		if (((info.user_data_mask >> reg) & 1u) != 0) {
			ctx.incomplete = true; // a register past the snapshot
		}
	}
	if (info.srt_dynamic) {
		ctx.srt.assign(flat.begin(), flat.end());
		for (uint32_t o = 0; o < flat.size(); o++) {
			if (srt_gpu_filled(o)) ctx.incomplete = true;
		}
	} else {
		for (const auto offset: info.srt_flat) {
			if (offset >= flat.size() || srt_gpu_filled(offset)) {
				ctx.incomplete = true;
				ctx.srt.push_back(0);
			} else {
				ctx.srt.push_back(flat[offset]);
			}
		}
	}
	ctx.groups       = groups;
	ctx.groups_known = info.builtins ? groups_known : true;
	if (!info.builtins) ctx.groups = {};
	if (info.builtins && !groups_known) ctx.incomplete = true;
	std::vector<uint32_t> seen;
	for (const auto binding: info.site_bindings) {
		if (binding == UINT32_MAX || std::find(seen.begin(), seen.end(), binding) != seen.end())
			continue;
		seen.push_back(binding);
		std::array<uint32_t, 4> words {};
		if (!binding_words(binding, words)) {
			ctx.incomplete = true;
		}
		ctx.bindings.emplace_back(binding, words);
	}
	return ctx;
}

struct Word {
	uint64_t address                       = 0;
	uint32_t value                         = 0;
	bool     operator==(const Word&) const = default;
};

struct Vsharp {
	uint32_t                source = 0;
	std::array<uint32_t, 4> words {};
	bool                    operator==(const Vsharp&) const = default;
};

// What dispatch k read and stored through, with its context: the certificate candidate of k+1.
// A witnessed dword of a bound buffer, relative to the binding's V# base: the certificate reads it
// at the base of the NEXT dispatch's binding. The shader reads a binding only relative to its base
// and the base is no slice value (bound loads leave their handle out of the slice; a V# word the
// slice reads as data is an SRT word compared by value), so a binding that moved with equal other
// V# fields and equal bytes at the same offsets gives the same loaded values (a per-frame ring
// buffer).
struct BoundWord {
	uint32_t binding = 0;
	bool     scalar  = false; // S_BUFFER_LOAD addressing: base and offset aligned on their own
	uint32_t offset  = 0;
	uint32_t k       = 0; // dword index past the element start
	uint32_t value   = 0;
	bool     operator==(const BoundWord&) const = default;
	[[nodiscard]] uint64_t Address(uint64_t base) const {
		return (scalar ? (base & ~uint64_t {3}) + (offset & ~3u)
		               : (base + offset) & ~uint64_t {3}) +
		       4u * k;
	}
};

struct Witness {
	Why     why = Why::First; // Valid when usable
	Context context;
	std::vector<Word>
	    words; // sorted by address, one per address (address loads, and bound words at
	           // the witnessed dispatch's bases, for the conflict check and diagnostics)
	std::vector<Word>      address_words; // address-load words only (absolute)
	std::vector<BoundWord> bound;         // bound-buffer words (relative to their binding)
	std::vector<Vsharp>    vsharps;       // unique
	uint32_t               entries = 0;
};

// Contexts equal except for the V# base of their bindings (word 0 and the low 16 bits of word 1).
[[nodiscard]] inline bool SameExceptBindingBases(const Context& a, const Context& b) {
	if (a.user_data != b.user_data || a.srt != b.srt || a.groups != b.groups ||
	    a.groups_known != b.groups_known || a.incomplete != b.incomplete ||
	    a.bindings.size() != b.bindings.size()) {
		return false;
	}
	for (size_t i = 0; i < a.bindings.size(); i++) {
		const auto& [ba, wa] = a.bindings[i];
		const auto& [bb, wb] = b.bindings[i];
		if (ba != bb || (wa[1] >> 16u) != (wb[1] >> 16u) || wa[2] != wb[2] || wa[3] != wb[3]) {
			return false;
		}
	}
	return true;
}

[[nodiscard]] inline Witness BuildWitness(const Info& info, const Context& ctx,
                                          std::span<const Entry> entries, uint32_t logged,
                                          uint32_t capacity) {
	Witness w;
	w.context = ctx;
	w.entries = logged;
	if (!info.eligible) {
		w.why = Why::Ineligible;
		return w;
	}
	if (ctx.incomplete) {
		w.why = Why::Context;
		return w;
	}
	if (logged > capacity || entries.size() < std::min(logged, capacity)) {
		w.why = Why::Overflow;
		return w;
	}
	if (entries.empty()) {
		w.why = Why::Empty;
		return w;
	}
	for (const auto& e: entries) {
		const auto kind  = ShaderRecompiler::IR::BdaFence::TagKind(e[0]);
		const auto site  = ShaderRecompiler::IR::BdaFence::TagSite(e[0]);
		const auto count = e[3];
		if (kind == EntryKind::Vsharp) {
			if (site >= info.sources.size() || count != 4u) {
				w.why = Why::Shape;
				return w;
			}
			const Vsharp v {site, {e[4], e[5], e[6], e[7]}};
			if (std::find(w.vsharps.begin(), w.vsharps.end(), v) == w.vsharps.end())
				w.vsharps.push_back(v);
			continue;
		}
		if (site >= info.site_bindings.size() || count == 0u || count > 4u) {
			w.why = Why::Shape;
			return w;
		}
		uint64_t first = 0;
		if (kind == EntryKind::Address) {
			if (info.site_bindings[site] != UINT32_MAX) {
				w.why = Why::Shape;
				return w;
			}
			first = (e[1] | (static_cast<uint64_t>(e[2]) << 32u)) & ~uint64_t {3};
		} else if (kind == EntryKind::Bound || kind == EntryKind::BoundScalar) {
			const auto* binding = info.site_bindings[site] == e[2] ? ctx.Binding(e[2]) : nullptr;
			if (binding == nullptr) {
				w.why = Why::Shape;
				return w;
			}
			const auto base = VsharpBase(*binding);
			first           = kind == EntryKind::BoundScalar ? (base & ~uint64_t {3}) + (e[1] & ~3u)
			                                                 : (base + e[1]) & ~uint64_t {3};
		} else {
			w.why = Why::Shape;
			return w;
		}
		for (uint32_t c = 0; c < count; c++) {
			w.words.push_back({first + 4u * c, e[4 + c]});
			if (kind == EntryKind::Address) {
				w.address_words.push_back({first + 4u * c, e[4 + c]});
			} else {
				w.bound.push_back({e[2], kind == EntryKind::BoundScalar, e[1], c, e[4 + c]});
			}
		}
	}
	std::sort(w.words.begin(), w.words.end(), [](const Word& a, const Word& b) {
		return a.address != b.address ? a.address < b.address : a.value < b.value;
	});
	for (size_t i = 1; i < w.words.size(); i++) {
		if (w.words[i].address == w.words[i - 1].address &&
		    w.words[i].value != w.words[i - 1].value) {
			w.why = Why::Conflict;
			return w;
		}
	}
	w.words.erase(std::unique(w.words.begin(), w.words.end()), w.words.end());
	std::sort(w.address_words.begin(), w.address_words.end(), [](const Word& a, const Word& b) {
		return a.address != b.address ? a.address < b.address : a.value < b.value;
	});
	w.address_words.erase(std::unique(w.address_words.begin(), w.address_words.end()),
	                      w.address_words.end());
	std::sort(w.bound.begin(), w.bound.end(), [](const BoundWord& a, const BoundWord& b) {
		return std::tie(a.binding, a.scalar, a.offset, a.k, a.value) <
		       std::tie(b.binding, b.scalar, b.offset, b.k, b.value);
	});
	w.bound.erase(std::unique(w.bound.begin(), w.bound.end()), w.bound.end());
	std::sort(w.vsharps.begin(), w.vsharps.end(), [](const Vsharp& a, const Vsharp& b) {
		return a.source != b.source ? a.source < b.source : a.words < b.words;
	});
	w.why = Why::Valid;
	return w;
}

// Diagnostics (verify): which part of the context moved between two dispatches. The bindings' V#
// base (word 0 and the low 16 bits of word 1) is told apart from their other fields.
struct ContextDiff {
	bool incomplete = false, user_data = false, srt = false, groups = false, binding_base = false,
	     binding_other = false;
	std::string        text;
	[[nodiscard]] bool Any() const {
		return incomplete || user_data || srt || groups || binding_base || binding_other;
	}
};

[[nodiscard]] inline ContextDiff DiffContext(const Context& a, const Context& b) {
	ContextDiff d;
	char        buf[160];
	const auto  add = [&](const char* fmt, auto... args) {
		if (d.text.size() < 900) {
			std::snprintf(buf, sizeof(buf), fmt, args...);
			d.text += buf;
		}
	};
	if (a.incomplete || b.incomplete) {
		d.incomplete = true;
		add(" incomplete %d->%d", a.incomplete ? 1 : 0, b.incomplete ? 1 : 0);
	}
	for (size_t i = 0; i < std::max(a.user_data.size(), b.user_data.size()); i++) {
		const auto x =
		    i < a.user_data.size() ? a.user_data[i] : std::pair<uint32_t, uint32_t> {~0u, 0};
		const auto y =
		    i < b.user_data.size() ? b.user_data[i] : std::pair<uint32_t, uint32_t> {~0u, 0};
		if (x != y) {
			d.user_data = true;
			add(" ud%u 0x%x->0x%x", y.first, x.second, y.second);
		}
	}
	for (size_t i = 0; i < std::max(a.srt.size(), b.srt.size()); i++) {
		const auto x = i < a.srt.size() ? a.srt[i] : 0u, y = i < b.srt.size() ? b.srt[i] : 0u;
		if (x != y || a.srt.size() != b.srt.size()) {
			d.srt = true;
			add(" srt[%zu] 0x%x->0x%x", i, x, y);
		}
	}
	if (a.groups != b.groups || a.groups_known != b.groups_known) {
		d.groups = true;
		add(" groups %ux%ux%u->%ux%ux%u", a.groups[0], a.groups[1], a.groups[2], b.groups[0],
		    b.groups[1], b.groups[2]);
	}
	for (const auto& [binding, words]: b.bindings) {
		const auto* old = a.Binding(binding);
		if (old == nullptr) {
			d.binding_other = true;
			add(" bind%u new", binding);
			continue;
		}
		if (VsharpBase(*old) != VsharpBase(words)) {
			d.binding_base = true;
			add(" bind%u base 0x%llx->0x%llx", binding,
			    static_cast<unsigned long long>(VsharpBase(*old)),
			    static_cast<unsigned long long>(VsharpBase(words)));
		}
		if ((*old)[1] >> 16u != words[1] >> 16u || (*old)[2] != words[2] || (*old)[3] != words[3]) {
			d.binding_other = true;
			add(" bind%u w1hi/w2/w3 %08x/%08x/%08x->%08x/%08x/%08x", binding, (*old)[1] >> 16u,
			    (*old)[2], (*old)[3], words[1] >> 16u, words[2], words[3]);
		}
	}
	return d;
}

// "base 0x.. records .. stride .. mode .. fmt .." of a V# (diagnostics).
[[nodiscard]] inline std::string DescribeVsharp(const std::array<uint32_t, 4>& w) {
	char buf[160];
	std::snprintf(buf, sizeof(buf), "base 0x%llx records 0x%x stride %u mode %u fmt %u%s%s",
	              static_cast<unsigned long long>(VsharpBase(w)), w[2], (w[1] >> 16u) & 0x3fffu,
	              (w[3] >> 28u) & 3u, (w[3] >> 12u) & 0x7fu,
	              ((w[3] >> 23u) & 1u) != 0 ? " add_tid" : "",
	              ((w[1] >> 31u) & 1u) != 0 && ((w[1] >> 16u) & 0x3fffu) != 0 ? " swizzle" : "");
	return buf;
}

// F2. `read(address, value)`: the dword the GPU will read at `address` now (false: unmapped,
// GPU-modified or with a pending GPU write: no certificate). Called after the dispatch's bindings
// were synchronized.
template <typename Read>
[[nodiscard]] Why Certify(const Witness& previous, const Context& now, Read&& read,
                          Word* mismatch = nullptr, bool relocate_bindings = true,
                          bool* relocated = nullptr) {
	if (previous.why != Why::Valid) return previous.why;
	if (now.incomplete) return Why::Context;
	const bool same = previous.context == now;
	if (!same && !(relocate_bindings && SameExceptBindingBases(previous.context, now)))
		return Why::Context;
	if (relocated != nullptr) *relocated = !same;
	const auto check = [&](uint64_t address, uint32_t expected) {
		uint32_t value = 0;
		if (!read(address, value)) {
			if (mismatch != nullptr) *mismatch = {address, expected};
			return Why::Unreadable;
		}
		if (value != expected) {
			if (mismatch != nullptr) *mismatch = {address, value};
			return Why::Value;
		}
		return Why::Valid;
	};
	for (const auto& word: previous.address_words) {
		if (const auto why = check(word.address, word.value); why != Why::Valid) return why;
	}
	for (const auto& word: previous.bound) {
		const auto* binding = now.Binding(word.binding);
		if (binding == nullptr) return Why::Context;
		if (const auto why = check(word.Address(VsharpBase(*binding)), word.value);
		    why != Why::Valid)
			return why;
	}
	return Why::Valid;
}

// Diagnostics: the certificate with the context compare left out (what the words alone would say).
template <typename Read>
[[nodiscard]] Why CertifyWordsOnly(const Witness& previous, Read&& read) {
	if (previous.why != Why::Valid) return previous.why;
	for (const auto& word: previous.words) {
		uint32_t value = 0;
		if (!read(word.address, value)) return Why::Unreadable;
		if (value != word.value) return Why::Value;
	}
	return Why::Valid;
}

// F3: the bytes a store through V# `w` may write, by the emitter's rules
// (spirvEmitterMemory.cpp IndirectBufferElementFromWords; address = base + index * stride + offset
// + soffset, offset = VGPR offset + immediate + 4 k):
//  FORMAT 0: no store lands (empty);
//  swizzle (stride != 0 and word 1 bit 31): not bounded here;
//  OOB_SELECT 3 (raw): offset + soffset + payload <= num_records, so with index * stride = 0 the
//    bytes lie in [base, base + num_records); with ADD_TID (index = lane) or a dynamic index and a
//    stride, [base, base + max_index * stride + num_records) if max_index is known;
//  OOB_SELECT 0 (structured): index < num_records, offset < stride: [base, base + num_records *
//    stride + soffset_max + payload) when SOFFSET is known (index bounded by the V# itself);
//  OOB_SELECT 1 / 2: the offset is not bounded: no extent.
// Begin is rounded down to a dword, end includes the last dword (+3).
struct Extent {
	bool     ok    = false;
	uint64_t begin = 0;
	uint64_t end   = 0; // exclusive; begin == end: no store lands
};

[[nodiscard]] inline Extent VsharpExtent(const std::array<uint32_t, 4>& w, const SourceFacts& f) {
	const uint64_t base    = VsharpBase(w);
	const uint64_t stride  = (w[1] >> 16u) & 0x3fffu;
	const bool     swizzle = stride != 0 && ((w[1] >> 31u) & 1u) != 0;
	const uint64_t records = w[2];
	const uint32_t format  = (w[3] >> 12u) & 0x7fu;
	const bool     add_tid = ((w[3] >> 23u) & 1u) != 0;
	const uint32_t mode    = (w[3] >> 28u) & 3u;
	if (format == 0) return {true, 0, 0};
	if (swizzle) return {};
	const auto limit = uint64_t {1} << 32u; // the emitter's byte address is 32-bit
	if (mode == 3u) {
		uint64_t index_bytes = 0;
		if (stride != 0) {
			if (f.index_dynamic) return {};
			index_bytes = add_tid ? 63u * stride : 0u;
		}
		const uint64_t hi = index_bytes + records;
		if (hi >= limit) return {};
		if (records == 0) return {true, 0, 0};
		return {true, base & ~uint64_t {3}, base + hi + 3u};
	}
	if (mode == 0u) {
		if (f.soffset_unknown) return {};
		if (records == 0 || stride == 0) return {true, 0, 0};
		const uint64_t hi = records * stride + f.soffset_max;
		if (hi >= limit) return {};
		// The element's start is checked (offset < stride), not its end: a payload past it.
		return {true, base & ~uint64_t {3}, base + hi + std::max<uint64_t>(f.payload, 4u)};
	}
	return {};
}

// The fence of a certified dispatch: merged byte ranges.
struct Fence {
	bool                                       ok = false;
	std::vector<std::pair<uint64_t, uint64_t>> ranges;
	[[nodiscard]] uint64_t                     Bytes() const {
		uint64_t b = 0;
		for (const auto& [x, y]: ranges)
			b += y - x;
		return b;
	}
	[[nodiscard]] bool Contains(uint64_t address) const {
		auto it = std::upper_bound(
		    ranges.begin(), ranges.end(), address,
		    [](uint64_t a, const std::pair<uint64_t, uint64_t>& r) { return a < r.first; });
		return it != ranges.begin() && address < std::prev(it)->second;
	}
	[[nodiscard]] bool Intersects(uint64_t begin, uint64_t size) const {
		const auto end = begin + size;
		auto       it  = std::lower_bound(
		    ranges.begin(), ranges.end(), begin,
		    [](const std::pair<uint64_t, uint64_t>& r, uint64_t a) { return r.second <= a; });
		return it != ranges.end() && it->first < end;
	}
};

[[nodiscard]] inline Fence BuildFence(const Info& info, const Witness& witness) {
	Fence fence;
	for (const auto& v: witness.vsharps) {
		if (v.source >= info.sources.size()) return {};
		const auto e = VsharpExtent(v.words, info.sources[v.source]);
		if (!e.ok) return {};
		if (e.end > e.begin) fence.ranges.emplace_back(e.begin, e.end);
	}
	std::sort(fence.ranges.begin(), fence.ranges.end());
	std::vector<std::pair<uint64_t, uint64_t>> merged;
	for (const auto& r: fence.ranges) {
		if (!merged.empty() && r.first <= merged.back().second) {
			merged.back().second = std::max(merged.back().second, r.second);
		} else {
			merged.push_back(r);
		}
	}
	fence.ranges = std::move(merged);
	fence.ok     = true;
	return fence;
}

// nps5 ryhitch KYTY_BDA_SYNC_EXACT (live, default 0): the fence of a dispatch from its OWN witness
// log, read after a synchronous settle (the dispatch completed). Only the logged V# entries are
// used: the fence premise (every store goes through a logged V#, its bytes inside VsharpExtent)
// needs no certificate for the dispatch that logged them, so it holds whatever the context did (a
// job-count change, a moved word). Not ok (no fence: the caller settles the whole written pages as
// before) for an ineligible program, a log that overflowed the witness, an entry the program info
// does not describe, or a V# whose extent is not bounded. An empty log gives an empty fence (every
// written page then misses it in CheckWrites).
[[nodiscard]] inline Fence OwnFence(const Info& info, std::span<const Entry> entries,
                                    uint32_t logged, uint32_t capacity) {
	if (!info.eligible || logged > capacity || entries.size() < std::min(logged, capacity))
		return {};
	Witness w;
	for (const auto& e: entries) {
		if (ShaderRecompiler::IR::BdaFence::TagKind(e[0]) != EntryKind::Vsharp) continue;
		const auto site = ShaderRecompiler::IR::BdaFence::TagSite(e[0]);
		if (site >= info.sources.size() || e[3] != 4u) return {};
		const Vsharp v {site, {e[4], e[5], e[6], e[7]}};
		if (std::find(w.vsharps.begin(), w.vsharps.end(), v) == w.vsharps.end())
			w.vsharps.push_back(v);
	}
	return BuildFence(info, w);
}

// nps5 ryhitch KYTY_BDA_FENCE_HISTORY=<n> (live, default 0): the certificate (F2) holds for ANY
// earlier witness of the program, not only the newest one: equal host-checked sources (the bindings
// may have moved) and every word that dispatch's decision read still holding its value give the
// same V#s as that dispatch computed. While the camera moves, the job count of PPSA34056's
// per-frame BDA programs changes every few frames (a context change: synchronous settle); a count
// the program had a little earlier certifies against the witness of that dispatch. History keeps
// the newest `capacity` VALID witnesses other than the program's `last`, one per shape (context
// except binding bases, words, V#s): a repeat moves to the front instead of filling the list.
[[nodiscard]] inline bool SameShape(const Witness& a, const Witness& b) {
	if (a.why != Why::Valid || b.why != Why::Valid) return false;
	if (!(a.context == b.context) && !SameExceptBindingBases(a.context, b.context)) return false;
	return a.address_words == b.address_words && a.bound == b.bound && a.vsharps == b.vsharps;
}

class WitnessHistory {
public:
	// `w` is the witness the program's `last` replaces (only a valid one is kept).
	void Push(Witness w, size_t capacity) {
		if (capacity == 0 || w.why != Why::Valid) return;
		for (size_t i = 0; i < m_items.size(); i++) {
			if (SameShape(m_items[i], w)) {
				m_items.erase(m_items.begin() + static_cast<std::ptrdiff_t>(i));
				break;
			}
		}
		m_items.insert(m_items.begin(), std::move(w));
		if (m_items.size() > capacity) m_items.resize(capacity);
	}
	void Trim(size_t capacity) {
		if (m_items.size() > capacity) m_items.resize(capacity);
	}
	[[nodiscard]] size_t         Size() const { return m_items.size(); }
	[[nodiscard]] const Witness& At(size_t i) const { return m_items[i]; }
	// The newest history witness that certifies `now` (-1: none). `tries` counts the Certify calls
	// made (only witnesses whose context matches up to binding bases are tried; at most
	// `max_tries`).
	template <typename Read>
	[[nodiscard]] int Find(const Context& now, Read&& read, size_t max_tries,
	                       uint32_t& tries) const {
		tries = 0;
		if (now.incomplete) return -1;
		for (size_t i = 0; i < m_items.size() && tries < max_tries; i++) {
			const auto& w = m_items[i];
			if (!(w.context == now) && !SameExceptBindingBases(w.context, now)) continue;
			tries++;
			if (Certify(w, now, read) == Why::Valid) return static_cast<int>(i);
		}
		return -1;
	}

private:
	std::vector<Witness> m_items; // newest first
};

// F7: written cache pages (page_size granules; a set page means some byte in it was written) and
// logged store dwords outside the fence.
struct Miss {
	uint64_t           cache_pages  = 0;
	uint64_t           store_dwords = 0;
	uint64_t           first        = 0; // first missing address
	[[nodiscard]] bool Any() const noexcept { return cache_pages != 0 || store_dwords != 0; }
};

[[nodiscard]] inline Miss CheckWrites(const Fence& fence, std::span<const uint64_t> cache_pages,
                                      uint64_t page_size, std::span<const uint64_t> store_addresses,
                                      bool overflow) {
	Miss miss;
	if (overflow) {
		miss.cache_pages = 1; // the written-page list lost pages: nothing can be proven
		return miss;
	}
	for (const auto page: cache_pages) {
		const auto base = page & ~(page_size - 1);
		if (!fence.Intersects(base, page_size)) {
			if (!miss.Any()) miss.first = base;
			miss.cache_pages++;
		}
	}
	for (const auto address: store_addresses) {
		if (!fence.Contains(address & ~uint64_t {3})) {
			if (!miss.Any()) miss.first = address;
			miss.store_dwords++;
		}
	}
	return miss;
}

// Window counters (the 10 s line).
struct Counters {
	uint64_t                       settles = 0, eligible = 0, valid = 0, fences = 0;
	std::array<uint64_t, WhyCount> why {};
	uint64_t                       fence_bytes = 0, fence_ranges = 0, vsharps = 0;
	// Of the certified fences: bytes inside cache buffers (R1 ownership on), settles whose fence
	// overlaps a GPU-modified image (the on mode settles those synchronously: taking ownership
	// there would drop image bytes the dispatch does not write).
	uint64_t fence_cache_bytes = 0, fence_image = 0;
	// On: settles run lazily on their fence; programs made synchronous by a miss (F7).
	uint64_t lazy = 0, sticky_new = 0;
	uint64_t flips_gated = 0; // F5 gate: flips recorded with pending settles
	// verify diagnostics: what moved in a context mismatch; the words-only certificate; whether the
	// dispatch logged the same V# set as the previous one of its program.
	uint64_t ctx_incomplete = 0, ctx_user_data = 0, ctx_srt = 0, ctx_groups = 0, ctx_bind_base = 0,
	         ctx_bind_other   = 0;
	uint64_t words_only_valid = 0, vsharp_same = 0, vsharp_changed = 0, would_fence_bytes = 0,
	         would_fences = 0;
	uint64_t relocated    = 0; // valid certificates whose bindings moved (read at the new bases)
	// F8 (KYTY_BDA_FENCE_BOUNDED): lazy settles whose unbounded mark was undone / kept (not their
	// own or re-marked).
	uint64_t bounded = 0, bounded_kept = 0;
	uint64_t miss_settles = 0, miss_cache_pages = 0, miss_store_dwords = 0;
	uint64_t witness_entries = 0, witness_entries_max = 0, witness_words = 0;
	uint64_t certify_ns = 0;
	// Readers of the latest fence of each program after its settle, by age: guest/CP reads that
	// went through the cache's readback (ReadMemory), CPU writes (InvalidateMemory), raw reads
	// (TryReadCleanBytes / BDA reach reads).
	std::array<uint64_t, 4> read_age {}, write_age {}, raw_age {};
	bool                    operator==(const Counters&) const = default;
};

// Age bucket of a reader `age_ns` after the settle: <1, 1-5, 5-15, >15 ms.
[[nodiscard]] constexpr size_t AgeBucket(uint64_t age_ns) noexcept {
	return age_ns < 1000000u ? 0u : age_ns < 5000000u ? 1u : age_ns < 15000000u ? 2u : 3u;
}

inline int FormatLine(char* out, size_t cap, Mode mode, const Counters& c, double seconds) {
	const auto u = [](uint64_t v) { return static_cast<unsigned long long>(v); };
	const auto w = [&](Why why) { return u(c.why[static_cast<size_t>(why)]); };
	const int  n = std::snprintf(
	    out, cap,
	    "BdaFence %.0fs: mode %s | settles %llu eligible %llu cert valid %llu lazy %llu sticky-new "
	    "%llu flips gated %llu (first %llu ineligible %llu empty %llu "
	    "overflow %llu shape %llu conflict %llu context %llu value %llu unreadable %llu extent "
	    "%llu) | fences %llu "
	    "%llu KiB (cache %llu KiB) %llu ranges %llu V# image-overlap %llu | fence miss %llu "
	    "settles (cache pages %llu, store dwords %llu) | witness "
	    "entries avg %.0f max %llu words %llu | certify %.3f ms | readers in fence by age "
	    "<1/1-5/5-15/>15 ms: read "
	    "%llu/%llu/%llu/%llu write %llu/%llu/%llu/%llu raw %llu/%llu/%llu/%llu",
	    seconds, ModeName(mode), u(c.settles), u(c.eligible), u(c.valid), u(c.lazy),
	    u(c.sticky_new), u(c.flips_gated), w(Why::First), w(Why::Ineligible), w(Why::Empty),
	    w(Why::Overflow), w(Why::Shape), w(Why::Conflict), w(Why::Context), w(Why::Value),
	    w(Why::Unreadable), w(Why::Extent), u(c.fences), u(c.fence_bytes / 1024u),
	    u(c.fence_cache_bytes / 1024u), u(c.fence_ranges), u(c.vsharps), u(c.fence_image),
	    u(c.miss_settles), u(c.miss_cache_pages), u(c.miss_store_dwords),
	    c.eligible != 0 ? static_cast<double>(c.witness_entries) / static_cast<double>(c.eligible)
	                    : 0.0,
	    u(c.witness_entries_max), u(c.witness_words), static_cast<double>(c.certify_ns) / 1e6,
	    u(c.read_age[0]), u(c.read_age[1]), u(c.read_age[2]), u(c.read_age[3]), u(c.write_age[0]),
	    u(c.write_age[1]), u(c.write_age[2]), u(c.write_age[3]), u(c.raw_age[0]), u(c.raw_age[1]),
	    u(c.raw_age[2]), u(c.raw_age[3]));
	// F8 (KYTY_BDA_FENCE_BOUNDED): only when it acted, so the line keeps its form otherwise.
	if (n > 0 && static_cast<size_t>(n) < cap && (c.bounded != 0 || c.bounded_kept != 0)) {
		const int m = std::snprintf(out + n, cap - static_cast<size_t>(n),
		                            " | bounded %llu kept %llu", u(c.bounded), u(c.bounded_kept));
		return m > 0 ? n + m : n;
	}
	return n;
}

// The verify diagnostics line ("BdaFence diag 10s: ...").
inline int FormatDiagLine(char* out, size_t cap, const Counters& c, double seconds) {
	const auto u = [](uint64_t v) { return static_cast<unsigned long long>(v); };
	return std::snprintf(
	    out, cap,
	    "BdaFence diag %.0fs: context moved: incomplete %llu user-data %llu srt %llu groups %llu "
	    "binding-base %llu binding-other %llu | words-only certificate valid %llu | logged V# set "
	    "same %llu changed %llu | would-be fence avg %llu KiB over %llu | relocated valid %llu",
	    seconds, u(c.ctx_incomplete), u(c.ctx_user_data), u(c.ctx_srt), u(c.ctx_groups),
	    u(c.ctx_bind_base), u(c.ctx_bind_other), u(c.words_only_valid), u(c.vsharp_same),
	    u(c.vsharp_changed),
	    u(c.would_fences != 0 ? c.would_fence_bytes / c.would_fences / 1024u : 0u),
	    u(c.would_fences), u(c.relocated));
}

// F8 bounded writer (KYTY_BDA_FENCE_BOUNDED=1 with KYTY_BDA_FENCE=1, nps5 rynext; live, default 0).
// A commit with an address-writing program marks the recording "unbounded"
// (BufferCache::InvalidateContentRevisions: its bytes carry no writer tick, so no side readback may
// skip the recording, and clean reads, page lifts, false-sharing writes and certificate
// publications wait for it). A synchronous settle drains that recording at once; a lazy settle on a
// certified fence leaves it pending for the whole GPU backlog, so every command- processor read of
// GPU-written bytes in the same recording drains the GPU (PPSA34056 rnx1: ~1 full drain/f, 6 ms/f
// in draw commit). With the certificate the dispatch writes only inside its fence, and R1 already
// made those pages GPU-owned with this recording's writer tick: it is not unbounded.
// RestoreForFence undoes the mark the certified dispatch made, but only while that mark is the
// newest one (another address writer marked after it, or a mark by an unknown program, keeps the
// recording unbounded). The unbounded serial (image ordering) and the content-revision
// invalidations of the mark stay (conservative).
struct UnboundedMark {
	uint64_t prev  = 0; // the unbounded writer tick before the mark
	uint64_t tick  = 0; // the tick the mark set
	uint64_t hash  = 0; // the address-writing program of the mark (0: several or unknown)
	bool     valid = false;

	// A commit with address-writing program(s): `unbounded` becomes `current` (as before F8).
	void Mark(uint64_t& unbounded, uint64_t current, uint64_t writer_hash) noexcept {
		prev      = unbounded;
		tick      = current;
		hash      = writer_hash;
		valid     = writer_hash != 0;
		unbounded = current;
	}
	// The certified lazy settle of `writer_hash`: true (and `unbounded` back to the value before
	// the mark) when the newest mark is this program's own and nothing re-marked since. Consumes
	// the mark either way.
	bool RestoreForFence(uint64_t& unbounded, uint64_t writer_hash) noexcept {
		const bool own = valid && writer_hash != 0 && hash == writer_hash && unbounded == tick;
		valid          = false;
		if (own) {
			unbounded = prev;
		}
		return own;
	}
};

// F5 flip gate (KYTY_BDA_FENCE_FLIP=gate with KYTY_BDA_FENCE=1): a flip recorded while lazy settles
// are pending completes (VideoOut::CompleteFlip, its guest-visible point) only after the GPU thread
// finished the settles its tick covers. The completion runner moves a gated request to `ready` when
// the flip's tick completed and wakes the GPU thread, which finishes the completed settles, then
// completes the ready flips (Sync::ServiceBdaFenceFlips; also called inside the flip-queue waits
// the GPU thread may block in, so a full flip queue cannot deadlock). Thread-safe bookkeeping only.
class FlipGate {
public:
	void Gate(uint64_t request) {
		std::scoped_lock lock(m_mutex);
		m_gated.push_back(request);
	}
	// The completion runner: true when `request` was gated (now ready; the caller wakes the GPU
	// thread).
	bool TakeGated(uint64_t request) {
		std::scoped_lock lock(m_mutex);
		const auto       it = std::find(m_gated.begin(), m_gated.end(), request);
		if (it == m_gated.end()) return false;
		m_gated.erase(it);
		m_ready.push_back(request);
		return true;
	}
	// The GPU thread: the ready requests, oldest first (cleared).
	std::vector<uint64_t> TakeReady() {
		std::scoped_lock      lock(m_mutex);
		std::vector<uint64_t> out;
		out.swap(m_ready);
		return out;
	}
	[[nodiscard]] bool AnyReady() {
		std::scoped_lock lock(m_mutex);
		return !m_ready.empty();
	}
	[[nodiscard]] size_t Gated() {
		std::scoped_lock lock(m_mutex);
		return m_gated.size();
	}

private:
	std::mutex            m_mutex;
	std::vector<uint64_t> m_gated, m_ready;
};

} // namespace Libs::Graphics::BdaFence

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_BDAFENCE_H_
