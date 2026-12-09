#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_WRITE_RANGE_GATHER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_WRITE_RANGE_GATHER_H_

// KYTY_WRITE_RANGE_GATHER=1 (default 0): exact write sets of compute scatters through loaded
// indices, at the binding.
//
// A compute shader that copies records to indices it loads from another buffer (a sparse update:
// the CPU writes (payload, destination index) records and a count, the kernel stores each payload
// at its index) writes a handful of records, but no interval of its store addresses exists: the
// interval proof (KYTY_PRECISE_WRITE_RANGES) answers "unbounded" and the renderer marks the whole
// binding GPU-written. Every byte of it then refuses CPU-side reads (DrawPrep certificates) until
// a drain or settle publishes it. With such a kernel bound every few frames (a whole per-draw
// constant buffer rebound three times a second) that is thousands of serial fallbacks per second.
//
// The recompiler (WriteRangeAnalysis.h, AddGatherDescriptions) describes these accesses for a
// per-invocation evaluation: invocation ids, the loaded dwords, the store's EXEC predicate. Here,
// at the binding, every combination of the invocation identities the accesses use is evaluated
// with the dispatch's inputs; a Load reads the guest bytes of its binding through `Inputs::read`
// (the renderer passes the exact clean read: bytes the GPU will read as they are now). Each
// invocation whose predicate is not known to be 0 contributes the bytes its stores can write.
//
// Soundness (every byte the dispatch can write is in the answer; otherwise false):
// - the description is the IR's (same visitor as the interval proof); an operation it does not
//   model is unknown, and an invocation that may store with an unknown address fails the whole
//   evaluation (the caller then marks the whole binding, as before);
// - the identities are enumerated independently (their cross product), a superset of the
//   invocations whatever the host's layout of lanes, and the workgroup ids cover the dispatch;
// - a Load is known only when its dword lies inside the binding by every rounding of the
//   descriptor range the renderer may bind (else unknown), is dword-aligned, its binding is not
//   swizzled or ADD_TID, and the read succeeded; the caller only offers bindings the dispatch
//   cannot write (no overlap with a written binding, no device-address or image writes);
// - shifts past 31, a division by zero, a bit field past bit 31 and 32-bit wrap-around of an
//   address are unknown, as in the interval evaluator;
// - written bytes are widened to whole 8-byte units (the dword and the 64-bit element paths).
//
// Renderer only: no codegen change (the description comes with the program).

#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics::WriteRangeGather {

// KYTY_WRITE_RANGE_GATHER=1 (read once; default 0 = the whole binding, as before).
[[nodiscard]] inline bool ParseEnabled(const char* value) {
	return value != nullptr && value[0] == '1' && value[1] == '\0';
}
// nps5 ryhitch2: KYTY_WRITE_RANGE_GATHER_SHADERS=<hex>[,<hex>...] (read once): the programs the
// evaluation is limited to; empty (unset, or nothing parsable) = every program. Parsing stops at
// the first malformed item.
[[nodiscard]] inline std::vector<uint64_t> ParseShaderList(const char* value) {
	std::vector<uint64_t> out;
	while (value != nullptr && *value != '\0') {
		char*      end = nullptr;
		const auto h   = std::strtoull(value, &end, 16);
		if (end == value || (*end != ',' && *end != '\0')) {
			break;
		}
		out.push_back(h);
		if (*end == '\0') {
			break;
		}
		value = end + 1;
	}
	return out;
}
[[nodiscard]] inline bool ShaderAllowed(const std::vector<uint64_t>& list, uint64_t hash) {
	return list.empty() || std::find(list.begin(), list.end(), hash) != list.end();
}
[[nodiscard]] inline bool Enabled() {
	static const bool enabled = ParseEnabled(std::getenv("KYTY_WRITE_RANGE_GATHER"));
	return enabled;
}

using Node = ShaderRecompiler::IR::WriteRangeNode;
using Op   = Node::Op;

enum class Failure : uint8_t {
	None,
	NotGather, // the buffer has no gather description
	Stride,    // the written binding is swizzled or ADD_TID
	Groups,    // a workgroup id is needed and the dispatch size is unknown
	Combos,    // more invocation combinations than the cap
	Address,   // an invocation that may store has an unknown address
	Count,
};

inline const char* FailureName(Failure failure) {
	switch (failure) {
		case Failure::None: return "none";
		case Failure::NotGather: return "not-gather";
		case Failure::Stride: return "stride";
		case Failure::Groups: return "groups";
		case Failure::Combos: return "combos";
		case Failure::Address: return "address";
		case Failure::Count: break;
	}
	return "?";
}

// A binding a Load may read: its guest size and the packed stride the program was specialized with
// (ShaderBufferResource::PackedStride bits; bit 23 BufferOobOffsetCheck as in BufferResource).
struct LoadBinding {
	uint64_t size          = 0;
	uint32_t packed_stride = 0;
	bool     readable      = false;
	// nps5 ryhitch2 (KYTY_WRITE_RANGE_GATHER_EXACT_TAIL): the bytes of the binding the shader sees
	// when the renderer knows them (0: unknown, the 3-byte slack below). A storage binding is bound
	// in whole dwords from a dword-aligned host offset (descriptors.cpp BindBuffer: range =
	// AlignDown(size + adjustment, 4)), so a binding whose host offset is dword-aligned shows
	// exactly AlignDown(size, 4) bytes.
	uint64_t visible = 0;
};

struct Inputs {
	std::span<const uint32_t>    user_data;
	std::span<const uint32_t>    flattened_srt;
	std::array<uint32_t, 3>      groups {};
	bool                         has_groups = false;
	std::span<const LoadBinding> bindings;
	// Reads [offset, offset + size) of binding `binding`, as the GPU will read it; false: not
	// readable so (the Loads of those bytes are then unknown).
	std::function<bool(uint32_t binding, uint64_t offset, void* data, uint64_t size)> read;
	uint64_t max_combos = uint64_t {1} << 16u;
	size_t   max_spans  = 128;
};

struct Stats {
	uint64_t combos     = 0; // invocation combinations evaluated
	uint64_t stores     = 0; // stores that contributed bytes
	uint64_t pages_read = 0; // 4 KiB pieces read through Inputs::read
	uint64_t unreadable = 0; // of those, refused
	// nps5 ryhitch2 (diagnostic): why Loads were unknown. closed = the binding is not offered (it
	// overlaps a written binding, or a stride / range the evaluator does not model); refused = its
	// page read failed (not clean for a backing read); other = alignment, bounds, unknown index or
	// offset.
	uint64_t load_closed  = 0;
	uint64_t load_refused = 0;
	uint64_t load_other   = 0;
};

class Evaluator {
public:
	static constexpr uint64_t PageBytes = 4096;

	// Whether the program describes `buffer`'s accesses for this evaluation.
	[[nodiscard]] static bool HasGather(const ShaderRecompiler::IR::WriteRangeProgram& program,
	                                    uint32_t                                       buffer) {
		const auto* entry = program.Find(buffer);
		if (entry == nullptr || !entry->bounded || entry->accesses.empty()) {
			return false;
		}
		return std::ranges::all_of(entry->accesses, [&](const auto& access) {
			return access.index < program.nodes.size() &&
			       program.nodes[access.index].op == Op::Gather;
		});
	}

	// The byte spans [first, second) of `buffer` (relative to its base, clipped to `size`) that the
	// dispatch can write: sorted, disjoint, at most inputs.max_spans (gaps merged, smallest first).
	// `packed_stride` is the written binding's (BufferWriteRange::packed_stride, checked against
	// the descriptor by the caller). False (and `why`): not known; the whole binding is written.
	bool Spans(const ShaderRecompiler::IR::WriteRangeProgram& program, uint32_t buffer,
	           uint64_t size, uint32_t packed_stride, const Inputs& inputs,
	           std::vector<std::pair<uint64_t, uint64_t>>& spans, Failure& why) {
		spans.clear();
		why       = Failure::None;
		m_program = &program;
		m_inputs  = &inputs;
		m_pages.clear();
		if (!HasGather(program, buffer)) {
			return Fail(Failure::NotGather, why);
		}
		const auto&    entry  = *program.Find(buffer);
		const uint64_t stride = packed_stride & 0x3fffu;
		if ((stride != 0u && (packed_stride & (1u << 14u)) != 0u) ||
		    (packed_stride & (1u << 20u)) != 0u) {
			return Fail(Failure::Stride, why);
		}
		// The nodes the accesses need, in tape (dependency) order, and the invocation identities.
		const auto count = program.nodes.size();
		m_value.assign(count, 0);
		m_known.assign(count, 0);
		m_stamp.assign(count, 0);
		std::vector<uint8_t>  needed(count, 0);
		std::vector<uint32_t> stack;
		const auto            concrete = [&](uint32_t node) {
			return node < count && program.nodes[node].op == Op::Twin ? program.nodes[node].c
			                                                          : node;
		};
		for (const auto& access: entry.accesses) {
			const auto& gather = program.nodes[access.index];
			stack.push_back(gather.a);
			if (stride != 0u) stack.push_back(gather.c);
			stack.push_back(concrete(access.offset));
			stack.push_back(concrete(access.soffset));
		}
		while (!stack.empty()) {
			const auto node = stack.back();
			stack.pop_back();
			if (node >= count || needed[node] != 0) continue;
			needed[node] = 1;
			for (const auto operand: Operands(program.nodes[node], node)) {
				stack.push_back(operand);
			}
		}
		m_dims.clear();
		for (uint32_t node = 0; node < count; node++) {
			if (needed[node] == 0) continue;
			const auto& item   = program.nodes[node];
			uint64_t    extent = 0;
			switch (item.op) {
				case Op::WorkgroupId:
				case Op::GlobalInvocationId:
					if (item.a >= 3u) {
						continue; // unknown value
					}
					if (!inputs.has_groups) {
						return Fail(Failure::Groups, why);
					}
					extent = item.op == Op::WorkgroupId
					             ? inputs.groups[item.a]
					             : uint64_t {inputs.groups[item.a]} * item.hi;
					break;
				case Op::LocalId:
				case Op::LocalIndex:
				case Op::LaneId: extent = item.hi; break;
				default: continue;
			}
			// One dimension per identity (the same builtin twice is one value per invocation).
			const auto key = Key(item);
			if (std::ranges::none_of(m_dims, [&](const Dim& d) { return d.key == key; })) {
				m_dims.push_back({key, extent, 0,
				                  item.op == Op::WorkgroupId || item.op == Op::GlobalInvocationId});
			}
		}
		uint64_t combos = 1;
		for (const auto& dim: m_dims) {
			if (dim.extent == 0u) {
				// A dispatch without workgroups on an axis runs nothing; a local extent is never 0.
				return dim.groups ? true : Fail(Failure::Address, why);
			}
			if (combos > inputs.max_combos / dim.extent) {
				return Fail(Failure::Combos, why);
			}
			combos *= dim.extent;
		}
		m_raw.clear();
		for (uint64_t combo = 0; combo < combos; combo++) {
			// Mixed-radix digits of the combination.
			uint64_t rest = combo;
			for (auto& dim: m_dims) {
				dim.value = static_cast<uint32_t>(rest % dim.extent);
				rest /= dim.extent;
			}
			m_epoch++;
			m_stats.combos++;
			for (const auto& access: entry.accesses) {
				const auto& gather    = program.nodes[access.index];
				uint32_t    predicate = 0;
				if (Value(gather.a, predicate) && predicate == 0u) {
					continue; // this invocation does not store
				}
				uint32_t index = 0, offset = 0, soffset = 0;
				if ((stride != 0u && !Value(gather.c, index)) ||
				    !Value(concrete(access.offset), offset) ||
				    !Value(concrete(access.soffset), soffset) || access.extent < 4u ||
				    access.extent > 16u) {
					return Fail(Failure::Address, why);
				}
				const uint64_t start = (stride != 0u ? uint64_t {index} * stride : 0u) + offset +
				                       access.immediate + soffset;
				// The emitters form addresses in 32 bits (plus the binding's sub-alignment).
				if (start + access.extent > uint64_t {UINT32_MAX} - 512u) {
					return Fail(Failure::Address, why);
				}
				const uint64_t begin = start & ~uint64_t {7};
				const uint64_t end =
				    std::min<uint64_t>((start + access.extent + 7u) & ~uint64_t {7}, size);
				if (begin < end) {
					m_raw.emplace_back(begin, end);
					m_stats.stores++;
				}
			}
		}
		Normalize(m_raw, inputs.max_spans);
		spans = m_raw;
		return true;
	}

	[[nodiscard]] const Stats& GetStats() const { return m_stats; }
	void                       ResetStats() { m_stats = {}; }

	// Sorted, touching and overlapping spans merged, then the smallest gaps closed until at most
	// `max_spans` remain (closing a gap only adds bytes).
	static void Normalize(std::vector<std::pair<uint64_t, uint64_t>>& spans, size_t max_spans) {
		std::sort(spans.begin(), spans.end());
		size_t out = 0;
		for (size_t i = 0; i < spans.size(); i++) {
			if (out != 0 && spans[i].first <= spans[out - 1].second) {
				spans[out - 1].second = std::max(spans[out - 1].second, spans[i].second);
			} else {
				spans[out++] = spans[i];
			}
		}
		spans.resize(out);
		max_spans = std::max<size_t>(max_spans, 1);
		if (spans.size() <= max_spans) {
			return;
		}
		std::vector<uint64_t> gaps;
		gaps.reserve(spans.size() - 1u);
		for (size_t i = 1; i < spans.size(); i++) {
			gaps.push_back(spans[i].first - spans[i - 1].second);
		}
		// Close every gap up to the (spans - max_spans)-th smallest.
		const size_t close = spans.size() - max_spans;
		std::nth_element(gaps.begin(), gaps.begin() + static_cast<std::ptrdiff_t>(close - 1u),
		                 gaps.end());
		const uint64_t limit = gaps[close - 1u];
		out                  = 0;
		for (size_t i = 0; i < spans.size(); i++) {
			if (out != 0 && spans[i].first - spans[out - 1].second <= limit) {
				spans[out - 1].second = spans[i].second;
			} else {
				spans[out++] = spans[i];
			}
		}
		spans.resize(out);
	}

private:
	struct Dim {
		uint64_t key    = 0;
		uint64_t extent = 0;
		uint32_t value  = 0;
		bool     groups = false; // a workgroup identity (extent from the dispatch size)
	};

	static bool Fail(Failure failure, Failure& why) {
		why = failure;
		return false;
	}

	static uint64_t Key(const Node& item) {
		return (uint64_t {static_cast<uint8_t>(item.op)} << 32u) | item.a;
	}

	// The node operands an operation reads (none for leaves).
	static std::array<uint32_t, 3> NoOperands() { return {UINT32_MAX, UINT32_MAX, UINT32_MAX}; }
	static std::array<uint32_t, 3> Operands(const Node& item, uint32_t self) {
		std::array<uint32_t, 3> result = NoOperands();
		const auto below = [&](uint32_t node) { return node < self ? node : UINT32_MAX; };
		switch (item.op) {
			case Op::Range:
			case Op::UserData:
			case Op::FlatSrt:
			case Op::WorkgroupId:
			case Op::GlobalInvocationId:
			case Op::LocalId:
			case Op::LocalIndex:
			case Op::LaneId: return result;
			case Op::Load: return {below(item.b), below(item.c), below(item.hi)};
			case Op::Twin: return {below(item.c), UINT32_MAX, UINT32_MAX};
			case Op::Gather: return {below(item.a), below(item.c), UINT32_MAX};
			case Op::BitExtract:
			case Op::Select: return {below(item.a), below(item.b), below(item.c)};
			case Op::Union:
			case Op::Add:
			case Op::Sub:
			case Op::Mul:
			case Op::Shl:
			case Op::Shr:
			case Op::Sar:
			case Op::And:
			case Op::Or:
			case Op::Xor:
			case Op::UMin:
			case Op::UMax:
			case Op::SMin:
			case Op::SMax:
			case Op::UDiv:
			case Op::UMulHi:
			case Op::ULt:
			case Op::ULe:
			case Op::SLt:
			case Op::SLe:
			case Op::Eq: return {below(item.a), below(item.b), UINT32_MAX};
			default: return {below(item.a), below(item.b), UINT32_MAX};
		}
	}

	// The node's value for the current combination (memoized per combination). False: unknown.
	bool Value(uint32_t node, uint32_t& value) {
		const auto& nodes = m_program->nodes;
		if (node >= nodes.size()) {
			return false;
		}
		// Operands first (they precede the node), then the node itself.
		m_work.clear();
		m_work.push_back(node);
		while (!m_work.empty()) {
			const auto top = m_work.back();
			if (m_stamp[top] == m_epoch) {
				m_work.pop_back();
				continue;
			}
			bool pending = false;
			for (const auto operand: Needs(nodes[top], top)) {
				if (operand != UINT32_MAX && m_stamp[operand] != m_epoch) {
					m_work.push_back(operand);
					pending = true;
				}
			}
			if (pending) {
				continue;
			}
			m_work.pop_back();
			uint32_t   result = 0;
			const bool known  = Compute(nodes[top], top, result);
			m_value[top]      = result;
			m_known[top]      = known ? 1u : 0u;
			m_stamp[top]      = m_epoch;
		}
		value = m_value[node];
		return m_known[node] != 0u;
	}

	// The operands needed now: a Select first evaluates its condition, then only the side a known
	// condition picks (a Load an inactive invocation would make is never read).
	std::array<uint32_t, 3> Needs(const Node& item, uint32_t self) const {
		auto ops = Operands(item, self);
		if (item.op != Op::Select || ops[0] == UINT32_MAX) {
			return ops;
		}
		if (m_stamp[ops[0]] != m_epoch) {
			return {ops[0], UINT32_MAX, UINT32_MAX};
		}
		if (m_known[ops[0]] != 0u) {
			return {UINT32_MAX, m_value[ops[0]] != 0u ? ops[1] : ops[2], UINT32_MAX};
		}
		return ops;
	}

	bool Get(uint32_t node, uint32_t& value) const {
		if (node == UINT32_MAX || node >= m_stamp.size() || m_stamp[node] != m_epoch ||
		    m_known[node] == 0u) {
			return false;
		}
		value = m_value[node];
		return true;
	}

	bool Compute(const Node& item, uint32_t self, uint32_t& r) {
		const auto ops = Operands(item, self);
		uint32_t   a = 0, b = 0, c = 0;
		const bool ka = Get(ops[0], a);
		const bool kb = Get(ops[1], b);
		const bool kc = Get(ops[2], c);
		switch (item.op) {
			case Op::Range:
				if (item.lo != item.hi) return false;
				r = item.lo;
				return true;
			case Op::UserData:
				if (item.a >= m_inputs->user_data.size()) return false;
				r = m_inputs->user_data[item.a];
				return true;
			case Op::FlatSrt:
				if (item.a >= m_inputs->flattened_srt.size()) return false;
				r = m_inputs->flattened_srt[item.a];
				return true;
			case Op::WorkgroupId:
			case Op::LocalId:
			case Op::LocalIndex:
			case Op::LaneId:
			case Op::GlobalInvocationId: {
				if ((item.op == Op::WorkgroupId || item.op == Op::GlobalInvocationId) &&
				    item.a >= 3u) {
					return false;
				}
				const auto key = Key(item);
				for (const auto& dim: m_dims) {
					if (dim.key == key) {
						r = dim.value;
						return true;
					}
				}
				return false;
			}
			case Op::Add: r = a + b; return ka && kb;
			case Op::Sub: r = a - b; return ka && kb;
			case Op::Mul: r = a * b; return ka && kb;
			case Op::Shl:
				if (!ka || !kb || b >= 32u) return false;
				r = a << b;
				return true;
			case Op::Shr:
				if (!ka || !kb || b >= 32u) return false;
				r = a >> b;
				return true;
			case Op::Sar:
				if (!ka || !kb || b >= 32u) return false;
				r = static_cast<uint32_t>(static_cast<int32_t>(a) >> b);
				return true;
			case Op::And:
				// A known zero decides it whatever the other operand is.
				if ((ka && a == 0u) || (kb && b == 0u)) {
					r = 0;
					return true;
				}
				r = a & b;
				return ka && kb;
			case Op::Or: r = a | b; return ka && kb;
			case Op::Xor: r = a ^ b; return ka && kb;
			case Op::UMin: r = std::min(a, b); return ka && kb;
			case Op::UMax: r = std::max(a, b); return ka && kb;
			case Op::SMin:
				r = static_cast<uint32_t>(
				    std::min(static_cast<int32_t>(a), static_cast<int32_t>(b)));
				return ka && kb;
			case Op::SMax:
				r = static_cast<uint32_t>(
				    std::max(static_cast<int32_t>(a), static_cast<int32_t>(b)));
				return ka && kb;
			case Op::UDiv:
				if (!ka || !kb || b == 0u) return false;
				r = a / b;
				return true;
			case Op::UMulHi: r = static_cast<uint32_t>((uint64_t {a} * b) >> 32u); return ka && kb;
			case Op::BitExtract:
				if (!ka || !kb || !kc || uint64_t {b} + c > 32u) return false;
				r = c == 0u ? 0u : c == 32u ? a : (a >> b) & ((uint32_t {1} << c) - 1u);
				return true;
			case Op::Union:
				// One of the operands, which one is not described: known only when they agree.
				r = a;
				return ka && kb && a == b;
			case Op::Select:
				if (ka) {
					r = a != 0u ? b : c;
					return a != 0u ? kb : kc;
				}
				r = b;
				return kb && kc && b == c;
			case Op::ULt: r = a < b ? 1u : 0u; return ka && kb;
			case Op::ULe: r = a <= b ? 1u : 0u; return ka && kb;
			case Op::SLt:
				r = static_cast<int32_t>(a) < static_cast<int32_t>(b) ? 1u : 0u;
				return ka && kb;
			case Op::SLe:
				r = static_cast<int32_t>(a) <= static_cast<int32_t>(b) ? 1u : 0u;
				return ka && kb;
			case Op::Eq: r = a == b ? 1u : 0u; return ka && kb;
			case Op::Twin: r = a; return ka;   // operand 0 is the gather twin (node c)
			case Op::Gather: r = b; return kb; // the index (node c)
			case Op::Load: return Load(item, ka, a, kb, b, kc, c, r);
		}
		return false;
	}

	bool Load(const Node& item, bool k_index, uint32_t index, bool k_offset, uint32_t offset,
	          bool k_soffset, uint32_t soffset, uint32_t& r) {
		const uint32_t binding   = item.a & 0xffffu;
		const uint32_t component = (item.a >> 16u) & 3u;
		const uint32_t dwords    = ((item.a >> 20u) & 3u) + 1u;
		if (binding >= m_inputs->bindings.size() || !m_inputs->bindings[binding].readable) {
			m_stats.load_closed++;
			return false;
		}
		if (!k_offset || !k_soffset || component >= dwords) {
			m_stats.load_other++;
			return false;
		}
		const auto&    load   = m_inputs->bindings[binding];
		const uint32_t packed = load.packed_stride;
		const uint64_t stride = packed & 0x3fffu;
		if ((stride != 0u && (packed & (1u << 14u)) != 0u) || (packed & (1u << 20u)) != 0u ||
		    (stride != 0u && !k_index)) {
			m_stats.load_other++;
			return false;
		}
		const uint64_t in_record = uint64_t {offset} + item.lo + soffset;
		const uint64_t start     = (stride != 0u ? uint64_t {index} * stride : 0u) + in_record;
		const uint64_t bytes     = uint64_t {dwords} * 4u;
		// KYTY_BUFFER_OOB_MODES (BufferOobOffsetCheck): an offset past the stride is out of range.
		if ((packed & (1u << 23u)) != 0u && stride != 0u && in_record + bytes > stride) {
			m_stats.load_other++;
			return false;
		}
		// Inside the binding by every rounding the renderer may bind (down to 3 bytes less), or
		// inside the bytes it is known to show (visible).
		const uint64_t limit = load.visible != 0 ? std::min(load.visible, load.size)
		                                         : (load.size >= 3u ? load.size - 3u : 0u);
		if ((start & 3u) != 0u || start + bytes > uint64_t {UINT32_MAX} - 512u ||
		    start + bytes > limit) {
			m_stats.load_other++;
			return false;
		}
		const uint64_t at    = start + uint64_t {component} * 4u;
		const uint64_t page  = at / PageBytes;
		const uint64_t key   = (uint64_t {binding} << 48u) | page;
		auto           found = m_pages.find(key);
		if (found == m_pages.end()) {
			Page           fresh;
			const uint64_t begin = page * PageBytes;
			const uint64_t end   = std::min(begin + PageBytes, load.size);
			fresh.bytes.resize(static_cast<size_t>(end - begin));
			fresh.ok =
			    m_inputs->read && m_inputs->read(binding, begin, fresh.bytes.data(), end - begin);
			m_stats.pages_read++;
			m_stats.unreadable += fresh.ok ? 0u : 1u;
			found = m_pages.emplace(key, std::move(fresh)).first;
		}
		const auto& piece = found->second;
		const auto  local = static_cast<size_t>(at - page * PageBytes);
		if (!piece.ok || local + 4u > piece.bytes.size()) {
			(piece.ok ? m_stats.load_other : m_stats.load_refused)++;
			return false;
		}
		std::memcpy(&r, piece.bytes.data() + local, sizeof(r));
		return true;
	}

	struct Page {
		std::vector<uint8_t> bytes;
		bool                 ok = false;
	};

	const ShaderRecompiler::IR::WriteRangeProgram* m_program = nullptr;
	const Inputs*                                  m_inputs  = nullptr;
	std::vector<uint32_t>                          m_value;
	std::vector<uint8_t>                           m_known;
	std::vector<uint64_t>                          m_stamp;
	uint64_t                                       m_epoch = 0;
	std::vector<uint32_t>                          m_work;
	std::vector<Dim>                               m_dims;
	std::vector<std::pair<uint64_t, uint64_t>>     m_raw;
	std::unordered_map<uint64_t, Page>             m_pages;
	Stats                                          m_stats;
};

} // namespace Libs::Graphics::WriteRangeGather

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_WRITE_RANGE_GATHER_H_
