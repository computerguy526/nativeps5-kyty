#ifndef KYTY_GRAPHICS_PSM_PSM_FEEDBACK_EARLY_H_
#define KYTY_GRAPHICS_PSM_PSM_FEEDBACK_EARLY_H_

// NPS5_PSM_FEEDBACK_EARLY=1 (default off; ShaderFlagFeedbackEarly on every pixel module): a pixel program whose only memory
// writes are our own bindless feedback (`bindless_feedback`: "this key was sampled / is pending") declares
// [[early_fragment_tests]], when it has no discard, no depth export, no sample-mask export and no early tests of its own.
//
// Why: Metal runs the depth/stencil tests AFTER a fragment function that writes device memory (Vulkan's rule for side
// effects), so every covered fragment of such a pixel program is shaded, also where the depth buffer already holds a nearer
// surface: no early-Z rejection and no hidden-surface removal. psm's bindless translation adds a feedback store to every
// bindless sample, so every pixel program that samples a bindless texture pays this, whatever the guest asked for. Laptop
// M4 Pro microbench (16 full-screen layers at 1280x720, 4 colour targets, depth LESS): front-to-back or depth pre-pass +
// EQUAL 0.12-0.39 ms without the store, 1.6-7.8 ms with it (every layer shaded), 0.13-0.41 ms with it and
// [[early_fragment_tests]]. Without the feedback the guest program has no side effect, so the tests could run early anyway
// (the guest's own DB_SHADER_CONTROL early-Z modes are declared by the recompiler already: GuestEarlyTests); with early tests a
// fragment that fails the depth test records no feedback, which is what its feedback-free twin would do: it was not seen.
//
// Not taken (the module stays as it is): any store / atomic / image write to memory other than a Function / Private / Output
// variable or bindless_feedback (guest buffers, BDA pointers, images, GDS); OpKill / OpTerminateInvocation /
// OpDemoteToHelperInvocation (a discarded fragment must not write depth); DepthReplacing / DepthGreater / DepthLess /
// DepthUnchanged, an output FragDepth or SampleMask; fragment shader interlock modes; no feedback store at all (nothing to
// gain: Metal already tests early). Limitation: alpha-to-coverage is pipeline state (psm enables it only for multisampled
// passes with the guest's alpha-to-mask): an early-tested program there writes depth for fragments whose coverage the alpha
// later removes. Pure; tests: tests/psm/psm_feedback_early_test.cpp.

#include <cstdint>
#include <cstring>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics::Psm::FeedbackEarly {

// NPS5_PSM_FEEDBACK_EARLY: 0 / unset off, 1 the form above (every pixel module), 2 that and the per-draw kill form (KillEarlyOk below).
[[nodiscard]] constexpr int Mode(const char* value) {
	return value == nullptr ? 0 : value[0] == '1' ? 1 : value[0] == '2' ? 2 : 0;
}
[[nodiscard]] constexpr bool ParseOn(const char* value) {
	return Mode(value) >= 1;
}

enum class Verdict : uint32_t {
	Early = 0,      // eligible: EarlyFragmentTests is added
	NotPixel,       // no Fragment entry point
	AlreadyEarly,   // the module declares EarlyFragmentTests itself
	NoFeedback,     // writes nothing through bindless_feedback (no side effect of ours to undo)
	Discard,        // kill / terminate / demote
	DepthExport,    // DepthReplacing and kin, or an output FragDepth
	MaskExport,     // an output SampleMask
	Interlock,      // fragment shader interlock
	OtherWrites,    // memory writes other than the feedback (guest buffers, images, BDA, atomics elsewhere)
	Malformed,      // not a SPIR-V module we can walk
	Count
};

[[nodiscard]] constexpr const char* Name(Verdict v) {
	constexpr const char* names[] = {"early", "not-pixel", "already-early", "no-feedback", "discard", "depth-export",
	                                 "mask-export", "interlock", "other-writes", "malformed"};
	return static_cast<uint32_t>(v) < static_cast<uint32_t>(Verdict::Count) ? names[static_cast<uint32_t>(v)] : "?";
}

namespace Op { // SPIR-V opcodes / enums used here (spirv.hpp numbers)
inline constexpr uint32_t Name = 5, EntryPoint = 15, ExecutionMode = 16, TypePointer = 32, Function = 54,
                          FunctionParameter = 55, Variable = 59, Load = 61, Store = 62, CopyMemory = 63,
                          CopyMemorySized = 64, AccessChain = 65, InBoundsAccessChain = 66, PtrAccessChain = 67,
                          InBoundsPtrAccessChain = 70, Decorate = 71, ImageWrite = 99, Kill = 252,
                          TerminateInvocation = 4416, Demote = 5380, AtomicFlagTestAndSet = 318, AtomicFlagClear = 319,
                          AtomicFAdd = 6035, AtomicFMin = 5614, AtomicFMax = 5615, ImageTexelPointer = 60,
                          CopyObject = 83;
inline constexpr uint32_t ModelFragment = 4, ModeEarlyFragmentTests = 9, ModeDepthReplacing = 12, ModeDepthGreater = 14,
                          ModeDepthLess = 15, ModeDepthUnchanged = 16, ModeInterlockFirst = 5366, ModeInterlockLast = 5371,
                          DecorationBuiltIn = 11, DecorationBinding = 33, DecorationDescriptorSet = 34, BuiltInFragDepth = 22,
                          BuiltInSampleMask = 20;
inline constexpr uint32_t StorageOutput = 3, StorageFunction = 7, StoragePrivate = 6;
} // namespace Op

// Atomics that write memory: OpAtomicStore .. OpAtomicXor (228..242) and the float/flag ones.
[[nodiscard]] constexpr bool AtomicWrite(uint32_t op) {
	return (op >= 228 && op <= 242) || op == Op::AtomicFlagTestAndSet || op == Op::AtomicFlagClear || op == Op::AtomicFAdd ||
	       op == Op::AtomicFMin || op == Op::AtomicFMax;
}

struct Result {
	Verdict  verdict        = Verdict::Malformed;
	uint32_t entry          = 0; // the Fragment entry point's function id
	uint32_t feedback_writes = 0;
	uint32_t feedback        = 0; // the feedback variable's id (0: none found)
	// What the verdict does not say once an earlier reason is found (KillEarlyOk needs them with a discard):
	bool depth_export = false, other_writes = false;
};

// Decides for one SPIR-V module (header of 5 words, then instructions). The feedback buffer is the variable decorated with
// (feedback_set, feedback_binding) (IR::BindlessDescriptorSet / IR::BindlessFeedback) or named "bindless_feedback".
[[nodiscard]] inline Result Check(std::span<const uint32_t> words, uint32_t feedback_set = 1, uint32_t feedback_binding = 5) {
	Result r;
	if (words.size() < 5 || words[0] != 0x07230203u) return r;
	uint32_t                                 feedback = 0;
	std::unordered_map<uint32_t, uint32_t>   pointer_class;  // OpTypePointer id -> storage class
	std::unordered_map<uint32_t, uint32_t>   result_type;    // id -> its type id (pointer-valued ids)
	std::unordered_map<uint32_t, uint32_t>   root;           // pointer id -> the variable it was derived from
	std::unordered_set<uint32_t>             frag_depth, sample_mask;
	std::unordered_map<uint32_t, uint32_t>   set_of, binding_of;
	std::unordered_map<uint32_t, uint32_t>   variable_class; // variable id -> storage class
	bool                                     early = false, depth_mode = false, interlock = false, discard = false;
	struct Write {
		uint32_t pointer;
	};
	std::vector<Write> writes;
	bool               other = false;
	// First pass: everything is declared before use except forward references inside functions, which a second walk of the
	// collected writes resolves (roots and types are complete by then).
	for (size_t i = 5; i < words.size();) {
		const uint32_t count = words[i] >> 16u, op = words[i] & 0xffffu;
		if (count == 0 || i + count > words.size()) return r;
		const uint32_t* w = &words[i];
		switch (op) {
			case Op::Name:
				if (count >= 3 && std::strncmp(reinterpret_cast<const char*>(&w[2]), "bindless_feedback", (count - 2) * 4) == 0 &&
				    std::strlen(reinterpret_cast<const char*>(&w[2])) == 17) {
					feedback = w[1];
				}
				break;
			case Op::EntryPoint:
				if (count >= 3 && w[1] == Op::ModelFragment && r.entry == 0) r.entry = w[2];
				break;
			case Op::ExecutionMode:
				if (count >= 3 && w[1] == r.entry) {
					early |= w[2] == Op::ModeEarlyFragmentTests;
					depth_mode |= w[2] == Op::ModeDepthReplacing || w[2] == Op::ModeDepthGreater || w[2] == Op::ModeDepthLess ||
					              w[2] == Op::ModeDepthUnchanged;
					interlock |= w[2] >= Op::ModeInterlockFirst && w[2] <= Op::ModeInterlockLast;
				}
				break;
			case Op::Decorate:
				if (count >= 4 && w[2] == Op::DecorationDescriptorSet) set_of[w[1]] = w[3];
				if (count >= 4 && w[2] == Op::DecorationBinding) binding_of[w[1]] = w[3];
				if (count >= 4 && w[2] == Op::DecorationBuiltIn) {
					if (w[3] == Op::BuiltInFragDepth) frag_depth.insert(w[1]);
					if (w[3] == Op::BuiltInSampleMask) sample_mask.insert(w[1]);
				}
				break;
			case Op::TypePointer:
				if (count >= 4) pointer_class[w[1]] = w[2];
				break;
			case Op::Variable:
				if (count >= 4) {
					variable_class[w[2]] = w[3];
					result_type[w[2]]    = w[1];
					root[w[2]]           = w[2];
				}
				break;
			case Op::AccessChain:
			case Op::InBoundsAccessChain:
			case Op::PtrAccessChain:
			case Op::InBoundsPtrAccessChain:
			case Op::CopyObject:
				if (count >= 4) {
					result_type[w[2]] = w[1];
					if (const auto it = root.find(w[3]); it != root.end()) root[w[2]] = it->second;
				}
				break;
			case Op::FunctionParameter:
			case Op::Load:
			case Op::ImageTexelPointer:
				if (count >= 3) result_type[w[2]] = w[1];
				break;
			case Op::Store:
				if (count >= 3) writes.push_back({w[1]});
				break;
			case Op::CopyMemory:
			case Op::CopyMemorySized:
				if (count >= 3) writes.push_back({w[1]});
				break;
			case Op::ImageWrite: other = true; break;
			case Op::Kill:
			case Op::TerminateInvocation:
			case Op::Demote: discard = true; break;
			default:
				if (AtomicWrite(op) && count >= 4) {
					// OpAtomicStore: pointer at w[1]; the others: result type, result, pointer.
					writes.push_back({op == 228 ? w[1] : (op == Op::AtomicFlagClear ? w[1] : w[3])});
				}
				break;
		}
		i += count;
	}
	if (feedback == 0) {
		for (const auto& [id, set]: set_of) {
			const auto b = binding_of.find(id);
			if (set == feedback_set && b != binding_of.end() && b->second == feedback_binding && variable_class.contains(id)) feedback = id;
		}
	}
	r.feedback = feedback;
	if (r.entry == 0) {
		r.verdict = Verdict::NotPixel;
		return r;
	}
	for (const auto& [id, cls]: variable_class) {
		if (cls != Op::StorageOutput) continue;
		if (frag_depth.contains(id)) depth_mode = true;
		if (sample_mask.contains(id)) {
			r.verdict = Verdict::MaskExport;
			return r;
		}
	}
	for (const auto& write: writes) {
		const auto base = root.find(write.pointer);
		if (feedback != 0 && base != root.end() && base->second == feedback) {
			r.feedback_writes++;
			continue;
		}
		uint32_t cls = UINT32_MAX;
		if (base != root.end()) {
			cls = variable_class[base->second];
		} else if (const auto t = result_type.find(write.pointer); t != result_type.end()) {
			if (const auto p = pointer_class.find(t->second); p != pointer_class.end()) cls = p->second;
		}
		if (cls == Op::StorageOutput || cls == Op::StorageFunction || cls == Op::StoragePrivate) continue;
		other = true;
	}
	r.depth_export = depth_mode;
	r.other_writes = other;
	if (early) r.verdict = Verdict::AlreadyEarly;
	else if (interlock) r.verdict = Verdict::Interlock;
	else if (discard) r.verdict = Verdict::Discard;
	else if (depth_mode) r.verdict = Verdict::DepthExport;
	else if (other) r.verdict = Verdict::OtherWrites;
	else if (r.feedback_writes == 0) r.verdict = Verdict::NoFeedback;
	else r.verdict = Verdict::Early;
	return r;
}

// NPS5_PSM_FEEDBACK_EARLY=2 (ShaderFlagKillEarly, a per-draw pixel variant; psm_early_census.h TakesKillEarly decides the draw):
// a program WITH a discard whose only memory writes are the bindless feedback, without depth / sample-mask export, interlock or
// early tests of its own. Exact only in draws that write neither depth nor stencil (then a discarded fragment writes nothing
// whether the tests ran before or after it; the feedback of a fragment that fails the tests is not recorded, as with =1).
// wolvdiag 12-23 microbench (M6 + M4 Pro, 8 layers): discard + store 7.8 layers shaded, early + discard + store 1.03-1.08.
[[nodiscard]] constexpr bool KillEarlyOk(const Result& r) {
	return r.verdict == Verdict::Discard && !r.depth_export && !r.other_writes && r.feedback_writes != 0;
}

// Adds `OpExecutionMode %entry EarlyFragmentTests` in front of the module's first OpExecutionMode (or after its last
// OpEntryPoint): the layout's execution-mode section. False: no place found (the words are unchanged).
inline bool AddEarlyTests(std::vector<uint32_t>& words, uint32_t entry) {
	size_t at = 0;
	for (size_t i = 5; i < words.size();) {
		const uint32_t count = words[i] >> 16u, op = words[i] & 0xffffu;
		if (count == 0 || i + count > words.size()) return false;
		if (op == Op::EntryPoint) at = i + count;
		if (op == Op::ExecutionMode || op == 331 /* OpExecutionModeId */) {
			at = i;
			break;
		}
		i += count;
	}
	if (at == 0) return false;
	const uint32_t mode[3] = {(3u << 16u) | Op::ExecutionMode, entry, Op::ModeEarlyFragmentTests};
	words.insert(words.begin() + static_cast<std::ptrdiff_t>(at), mode, mode + 3);
	return true;
}

// NPS5_PSM_FEEDBACK_DROP=1 (default off; ShaderFlagFeedbackDrop on every pixel module): the pixel program's own bindless feedback
// stores are taken out, so a program whose only memory writes they were has no side effect any more and Metal tests depth early
// for it (also with discard: early test, late write), and HSR works for the opaque ones. The feedback has two jobs, both kept by
// the host side of the word (psm_bind.mm: every non-runtime heap is resolved whole, "eager", which needs no feedback at all):
// a "pending" key raises 1 to be looked up (an eager heap looks every key up itself), and a sampled key stores 0 to stay alive
// (eager heaps are never aged out). Vertex / compute stages keep their stores.
// MEASURED (wolvgpu4, Wolverine b1 12-22): NOT usable there: one heap has 6,948 keys, most of them stale T#s; resolving it whole
// made 3,306 textures (14.7 GB, dropped stale) and the GPU ran out of memory (17 command-buffer errors in 56 s). Titles whose
// heaps are small and clean only. Next form: feedback only every Nth frame (two pixel pipelines), see wolvnight doc.
// Not taken (unchanged): modules with other memory writes (OtherWrites: e.g. the runtime image requests, whose keys still need
// the feedback, guest buffers, images), interlock, no feedback, malformed; and any module where a feedback write is an atomic
// whose result has an id (only OpStore / OpAtomicStore are removed: nothing reads their result).
struct Drop {
	bool     dropped = false; // the module was changed
	Verdict  verdict = Verdict::Malformed;
	uint32_t removed = 0;
};
[[nodiscard]] constexpr bool DropAllowed(Verdict v) {
	return v == Verdict::Early || v == Verdict::AlreadyEarly || v == Verdict::Discard || v == Verdict::DepthExport ||
	       v == Verdict::MaskExport;
}
inline Drop DropFeedback(std::vector<uint32_t>& words, uint32_t feedback_set = 1, uint32_t feedback_binding = 5) {
	Drop       d;
	const auto check = Check(words, feedback_set, feedback_binding);
	d.verdict        = check.verdict;
	if (!DropAllowed(check.verdict) || check.feedback == 0 || check.feedback_writes == 0) return d;
	std::unordered_set<uint32_t> derived {check.feedback};
	std::vector<std::pair<size_t, uint32_t>> cuts; // (word offset, word count)
	for (size_t i = 5; i < words.size();) {
		const uint32_t count = words[i] >> 16u, op = words[i] & 0xffffu;
		if (count == 0 || i + count > words.size()) return d;
		const uint32_t* w = &words[i];
		switch (op) {
			case Op::AccessChain:
			case Op::InBoundsAccessChain:
			case Op::PtrAccessChain:
			case Op::InBoundsPtrAccessChain:
			case Op::CopyObject:
				if (count >= 4 && derived.contains(w[3])) derived.insert(w[2]);
				break;
			case Op::Store:
			case 228: // OpAtomicStore
				if (count >= 3 && derived.contains(w[1])) cuts.emplace_back(i, count);
				break;
			default:
				// An atomic with a result on the feedback (or a copy into it): not ours to drop.
				if ((AtomicWrite(op) && count >= 4 && op != Op::AtomicFlagClear && derived.contains(w[3])) ||
				    ((op == Op::CopyMemory || op == Op::CopyMemorySized) && count >= 3 && derived.contains(w[1]))) {
					return d;
				}
				break;
		}
		i += count;
	}
	if (cuts.size() != check.feedback_writes) return d; // a write the walk did not find: leave the module alone
	for (auto it = cuts.rbegin(); it != cuts.rend(); ++it) {
		words.erase(words.begin() + static_cast<std::ptrdiff_t>(it->first),
		            words.begin() + static_cast<std::ptrdiff_t>(it->first + it->second));
	}
	d.dropped = !cuts.empty();
	d.removed = static_cast<uint32_t>(cuts.size());
	return d;
}

} // namespace Libs::Graphics::Psm::FeedbackEarly

#endif // KYTY_GRAPHICS_PSM_PSM_FEEDBACK_EARLY_H_
