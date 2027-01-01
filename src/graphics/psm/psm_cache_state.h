#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_CACHE_STATE_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_CACHE_STATE_H_

// psmetal: a pipeline key's fixed-function state in its one normal form, and as the words of a
// journal record (psm_cache.h). Header only (tests/psm/cache_keys_test.cpp).

#include "graphics/psm/psm_cache.h"
#include "graphics/psm/psm_pipeline.h"

#include <algorithm>

namespace Libs::Graphics::Psm::Cache {

inline constexpr uint32_t StateVersion = 1; // of the words' layout

// Two keys that make the same Metal pipeline become equal: what Metal does not read is cleared.
[[nodiscard]] inline PipelineKey NormalizeKey(const PipelineKey& in) {
	PipelineKey out {}; // (no padding: static_assert in psm_pipeline.h)
	out.vertex_key     = in.vertex_key;
	out.fragment_key   = in.fragment_key;
	out.depth_format   = in.depth_format;
	out.stencil_format = in.stencil_format;
	out.samples        = in.samples != 0 ? in.samples : 1;
	out.mesh           = in.mesh != 0 ? 1 : 0;
	out.variant        = in.variant;
	out.topology       = out.mesh != 0 ? 0 : in.topology; // a mesh pipeline has none
	// Coverage comes from the pixel stage's alpha.
	out.alpha_to_coverage = out.samples > 1 && in.fragment_key != 0 && in.alpha_to_coverage != 0 ? 1 : 0;
	for (uint32_t i = 0; i < 8; i++) {
		out.color_format[i] = in.color_format[i];
		const auto& from    = in.blend[i];
		if (in.color_format[i] == 0 || in.fragment_key == 0 || from.write_mask == 0) {
			continue; // nothing is written
		}
		auto& to      = out.blend[i];
		to.write_mask = from.write_mask;
		if (from.enable != 0) {
			to        = from;
			to.enable = 1;
		}
	}
	if (out.mesh != 0) {
		return out;
	}
	for (uint32_t i = 0; i < PipelineKey::MaxAttributes; i++) {
		if (in.attributes[i].format != 0 && in.attributes[i].binding < PipelineKey::MaxVertexBuffers) {
			out.attributes[i]                         = in.attributes[i];
			out.buffers[in.attributes[i].binding]     = in.buffers[in.attributes[i].binding];
			out.buffers[in.attributes[i].binding].used = 1;
		}
	}
	return out;
}

// Bytes of an attribute of a MTLVertexFormat; 0: not one.
[[nodiscard]] inline uint32_t VertexFormatBytes(uint32_t format) {
	static constexpr uint8_t bytes[] {0, 2, 3, 4, 2, 3, 4, 2, 3, 4, 2,  3,  4, 4, 6,  8,  4, 6, 8,  4,  6, 8, 4, 6, 8, 4, 6, 8, 4,
	                                  8, 12, 16, 4, 8, 12, 16, 4, 8, 12, 16, 4, 4, 4, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 4, 4};
	return format < sizeof(bytes) ? bytes[format] : 0u;
}

// The vertex input of a key that came from another renderer, as psm_draw makes one: only the
// attributes the vertex stage reads (mask), and a constant buffer as long as what is read of it.
inline void SettleVertexInput(PipelineKey& key, uint32_t attributes) {
	uint32_t ends[PipelineKey::MaxVertexBuffers] {};
	for (uint32_t i = 0; i < PipelineKey::MaxAttributes; i++) {
		auto& a = key.attributes[i];
		if ((attributes & (1u << i)) == 0) {
			a = {};
		} else if (a.format != 0 && a.binding < PipelineKey::MaxVertexBuffers) {
			ends[a.binding] = std::max(ends[a.binding], a.offset + VertexFormatBytes(a.format));
		}
	}
	for (uint32_t b = 0; b < PipelineKey::MaxVertexBuffers; b++) {
		auto& buffer = key.buffers[b];
		if (ends[b] == 0) {
			buffer = {};
		} else if (buffer.step == 0) { // MTLVertexStepFunctionConstant
			buffer.stride = static_cast<uint16_t>((ends[b] + 3u) & ~3u);
		}
	}
}

// Why Metal would not take a key's blending (it ends the process); null: it would. One colour target only
// blends with two sources: a draw that does cannot be in a pass with more of them.
[[nodiscard]] inline const char* BlendProblem(const PipelineKey& key) {
	uint32_t colours = 0;
	bool     two     = false;
	for (uint32_t i = 0; i < 8; i++) {
		if (key.color_format[i] == 0) {
			continue;
		}
		colours++;
		const auto& b      = key.blend[i];
		const auto  second = [](uint8_t factor) { return factor >= 15 && factor <= 18; }; // MTLBlendFactorSource1Color ...
		two |= key.fragment_key != 0 && b.enable != 0 && b.write_mask != 0 && (second(b.src) || second(b.dst) || second(b.asrc) || second(b.adst));
	}
	return two && colours > 1 ? "two blend sources with several colour targets" : nullptr;
}

// Why Metal would not take a key's blending or vertex input (it ends the process); null: it would.
[[nodiscard]] inline const char* KeyProblem(const PipelineKey& key) {
	if (const char* problem = BlendProblem(key); problem != nullptr) {
		return problem;
	}
	for (uint32_t i = 0; key.mesh == 0 && i < PipelineKey::MaxAttributes; i++) {
		const auto& a = key.attributes[i];
		if (a.format == 0) {
			continue;
		}
		if (a.binding >= PipelineKey::MaxVertexBuffers || VertexFormatBytes(a.format) == 0) {
			return "a vertex attribute that is none";
		}
		const auto& buffer = key.buffers[a.binding];
		if (buffer.stride == 0) {
			return "a vertex buffer without a stride";
		}
		if (buffer.stride % 4u != 0) {
			return "a vertex stride that is no multiple of 4";
		}
		if (a.offset + VertexFormatBytes(a.format) > buffer.stride) {
			return "a vertex attribute past its stride";
		}
	}
	return nullptr;
}

// visit(name, index, field, value) for every word of the normal form, in order.
template <typename Fn>
void VisitState(const PipelineKey& key, Fn&& visit) {
	visit("version", -1, "", StateVersion);
	visit("mesh", -1, "", key.mesh);
	visit("samples", -1, "", key.samples);
	visit("alphaToCoverage", -1, "", key.alpha_to_coverage);
	visit("topology", -1, "", key.topology);
	visit("depthFormat", -1, "", key.depth_format);
	visit("stencilFormat", -1, "", key.stencil_format);
	uint32_t colors = 0, buffers = 0, attributes = 0;
	for (uint32_t i = 0; i < 8; i++) {
		colors |= key.color_format[i] != 0 ? 1u << i : 0u;
	}
	for (uint32_t i = 0; i < PipelineKey::MaxVertexBuffers; i++) {
		buffers |= key.buffers[i].used != 0 ? 1u << i : 0u;
	}
	for (uint32_t i = 0; i < PipelineKey::MaxAttributes; i++) {
		attributes |= key.attributes[i].format != 0 ? 1u << i : 0u;
	}
	visit("colors", -1, "", colors);
	for (uint32_t i = 0; i < 8; i++) {
		if ((colors & (1u << i)) == 0) {
			continue;
		}
		const auto& b = key.blend[i];
		const int   n = static_cast<int>(i);
		visit("color", n, ".format", key.color_format[i]);
		visit("color", n, ".writeMask", b.write_mask);
		visit("color", n, ".blend", b.enable);
		if (b.enable != 0) {
			visit("color", n, ".src", b.src);
			visit("color", n, ".dst", b.dst);
			visit("color", n, ".op", b.op);
			visit("color", n, ".srcAlpha", b.asrc);
			visit("color", n, ".dstAlpha", b.adst);
			visit("color", n, ".opAlpha", b.aop);
		}
	}
	visit("buffers", -1, "", buffers);
	for (uint32_t i = 0; i < PipelineKey::MaxVertexBuffers; i++) {
		if ((buffers & (1u << i)) != 0) {
			visit("buffer", static_cast<int>(i), ".stride", key.buffers[i].stride);
			visit("buffer", static_cast<int>(i), ".step", key.buffers[i].step);
		}
	}
	visit("attributes", -1, "", attributes);
	for (uint32_t i = 0; i < PipelineKey::MaxAttributes; i++) {
		if ((attributes & (1u << i)) != 0) {
			visit("attribute", static_cast<int>(i), ".format", key.attributes[i].format);
			visit("attribute", static_cast<int>(i), ".offset", key.attributes[i].offset);
			visit("attribute", static_cast<int>(i), ".buffer", key.attributes[i].binding);
		}
	}
}

// The record words of a key (normalised here). The shader keys are not in them.
[[nodiscard]] inline StateWords EncodeState(const PipelineKey& key) {
	StateWords out;
	VisitState(NormalizeKey(key), [&](const char*, int, const char*, uint32_t value) { out.push_back(value); });
	return out;
}

// The key of a record's words (shader keys 0: the caller sets them). False: not such words.
[[nodiscard]] inline bool DecodeState(std::span<const uint32_t> words, PipelineKey& out) {
	out             = PipelineKey {};
	size_t     at   = 0;
	bool       good = true;
	const auto next = [&](uint32_t limit) -> uint32_t {
		if (at >= words.size() || words[at] > limit) {
			good = false;
			return 0;
		}
		return words[at++];
	};
	if (next(StateVersion) != StateVersion) {
		return false;
	}
	out.mesh              = static_cast<uint8_t>(next(1));
	out.samples           = static_cast<uint8_t>(next(64));
	out.alpha_to_coverage = static_cast<uint8_t>(next(1));
	out.topology          = static_cast<uint8_t>(next(3));
	out.depth_format      = next(1000);
	out.stencil_format    = next(1000);
	const auto colors     = next(0xff);
	for (uint32_t i = 0; good && i < 8; i++) {
		if ((colors & (1u << i)) == 0) {
			continue;
		}
		auto& b             = out.blend[i];
		out.color_format[i] = next(1000);
		b.write_mask        = static_cast<uint8_t>(next(0xff));
		b.enable            = static_cast<uint8_t>(next(1));
		if (b.enable != 0) {
			b.src  = static_cast<uint8_t>(next(0xff));
			b.dst  = static_cast<uint8_t>(next(0xff));
			b.op   = static_cast<uint8_t>(next(0xff));
			b.asrc = static_cast<uint8_t>(next(0xff));
			b.adst = static_cast<uint8_t>(next(0xff));
			b.aop  = static_cast<uint8_t>(next(0xff));
		}
	}
	const auto buffers = next((1u << PipelineKey::MaxVertexBuffers) - 1u);
	for (uint32_t i = 0; good && i < PipelineKey::MaxVertexBuffers; i++) {
		if ((buffers & (1u << i)) != 0) {
			out.buffers[i].used   = 1;
			out.buffers[i].stride = static_cast<uint16_t>(next(0xffff));
			out.buffers[i].step   = static_cast<uint8_t>(next(0xff));
		}
	}
	const auto attributes = next((1u << PipelineKey::MaxAttributes) - 1u);
	for (uint32_t i = 0; good && i < PipelineKey::MaxAttributes; i++) {
		if ((attributes & (1u << i)) != 0) {
			out.attributes[i].format  = static_cast<uint8_t>(next(0xff));
			out.attributes[i].offset  = static_cast<uint16_t>(next(0xffff));
			out.attributes[i].binding = static_cast<uint8_t>(next(PipelineKey::MaxVertexBuffers - 1));
		}
	}
	return good && at == words.size();
}

// The words with their names (the diagnostics of a live build).
[[nodiscard]] inline std::vector<Field> DescribeState(const StateWords& words) {
	std::vector<Field> out;
	PipelineKey        key;
	if (!DecodeState(words, key)) {
		return out;
	}
	VisitState(key, [&](const char* name, int index, const char* field, uint32_t value) {
		out.push_back({index < 0 ? std::string(name) : std::string(name) + "[" + std::to_string(index) + "]" + field, value});
	});
	return out;
}

// The variants the guest asks for, out of a module's ShaderFlags (our own options are not in it).
[[nodiscard]] inline uint32_t VariantOf(uint32_t shader_flags) {
	return ((shader_flags & ShaderFlagFixupClipSpace) != 0 ? VariantFixupClip : 0u) |
	       ((shader_flags & ShaderFlagFlipY) != 0 ? VariantFlipY : 0u) |
	       ((shader_flags & ShaderFlagRectList) != 0 ? VariantRectList : 0u) |
	       ((shader_flags & ShaderFlagRayLimit) != 0 ? VariantRayLimit : 0u) |
	       ((shader_flags & ShaderFlagNoDepthExport) != 0 ? VariantNoDepthExport : 0u) |
	       ((shader_flags & ShaderFlagKillEarly) != 0 ? VariantKillEarly : 0u); // (compute: merged groups, never a record)
}
[[nodiscard]] inline uint32_t FlagsOf(uint32_t variant) {
	return ((variant & VariantFixupClip) != 0 ? ShaderFlagFixupClipSpace : 0u) |
	       ((variant & VariantFlipY) != 0 ? ShaderFlagFlipY : 0u) |
	       ((variant & VariantRectList) != 0 ? ShaderFlagRectList : 0u) |
	       ((variant & VariantRayLimit) != 0 ? ShaderFlagRayLimit : 0u) |
	       ((variant & VariantNoDepthExport) != 0 ? ShaderFlagNoDepthExport : 0u) |
	       ((variant & VariantKillEarly) != 0 ? ShaderFlagKillEarly : 0u);
}

} // namespace Libs::Graphics::Psm::Cache

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_CACHE_STATE_H_
