#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_CACHE_STATE_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_CACHE_STATE_H_

// psmetal: a pipeline key's fixed-function state in its one normal form, and as the words of a
// journal record (psm_cache.h). Header only (tests/psm/cache_keys_test.cpp).

#include "graphics/psm/psm_cache.h"
#include "graphics/psm/psm_pipeline.h"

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
	       ((shader_flags & ShaderFlagRayLimit) != 0 ? VariantRayLimit : 0u);
}
[[nodiscard]] inline uint32_t FlagsOf(uint32_t variant) {
	return ((variant & VariantFixupClip) != 0 ? ShaderFlagFixupClipSpace : 0u) |
	       ((variant & VariantFlipY) != 0 ? ShaderFlagFlipY : 0u) |
	       ((variant & VariantRectList) != 0 ? ShaderFlagRectList : 0u) |
	       ((variant & VariantRayLimit) != 0 ? ShaderFlagRayLimit : 0u);
}

} // namespace Libs::Graphics::Psm::Cache

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_CACHE_STATE_H_
