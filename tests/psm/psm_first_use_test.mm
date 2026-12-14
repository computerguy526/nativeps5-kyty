// Synthetic Metal pass descriptors and upload plans. These checks need no GPU.
#include "graphics/psm/psm_first_use.h"
#include "psm_test.h"

using namespace Libs::Graphics::Psm;

PSM_TEST(first_use_probes_are_independent_and_off_by_default) {
	const char* a = "NPS5_PSM_ZERO_NEW_TARGETS";
	const char* b = "NPS5_PSM_ZERO_SHORT_UPLOADS";
	const char* c = "NPS5_PSM_ZERO_NEW_TEXTURES";
	const char* d = "NPS5_PSM_ALIAS_CLEAR_ALL";
	unsetenv(a);
	unsetenv(b);
	unsetenv(c);
	unsetenv(d);
	auto o = FirstUse::FromEnv();
	PSM_CHECK(!o.targets && !o.short_uploads && !o.all_textures && !o.alias_clear_all);
	setenv(a, "1", 1);
	o = FirstUse::FromEnv();
	PSM_CHECK(o.targets && !o.short_uploads && !o.all_textures && !o.alias_clear_all);
	setenv(a, "0", 1);
	setenv(b, "1", 1);
	o = FirstUse::FromEnv();
	PSM_CHECK(!o.targets && o.short_uploads && !o.all_textures && !o.alias_clear_all);
	setenv(b, "0", 1);
	setenv(c, "1", 1);
	o = FirstUse::FromEnv();
	PSM_CHECK(!o.targets && !o.short_uploads && o.all_textures && !o.alias_clear_all);
	setenv(c, "0", 1);
	setenv(d, "1", 1);
	o = FirstUse::FromEnv();
	PSM_CHECK(!o.targets && !o.short_uploads && !o.all_textures && o.alias_clear_all);
	setenv(d, "0", 1);
	o = FirstUse::FromEnv();
	PSM_CHECK(!o.targets && !o.short_uploads && !o.all_textures && !o.alias_clear_all);
}

PSM_TEST(clear_all_planes_at_every_level) {
	for (NSUInteger level = 0; level < 4; ++level) {
		for (NSUInteger depth : {1u, 5u}) {
			auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
			auto* a = FirstUse::ZeroAttachment(pass, MTLPixelFormatRGBA16Float, level, depth == 1 ? 3 : 1, depth);
			PSM_CHECK(a == pass.colorAttachments[0]);
			PSM_EQ(a.level, level);
			PSM_EQ(a.loadAction, MTLLoadActionClear);
			PSM_EQ(a.storeAction, MTLStoreActionStore);
			const NSUInteger planes[] = {5, 2, 1, 1};
			PSM_EQ(pass.renderTargetArrayLength, depth == 1 ? 3u : planes[level]);
			const auto c = pass.colorAttachments[0].clearColor;
			PSM_CHECK(c.red == 0 && c.green == 0 && c.blue == 0 && c.alpha == 0);
		}
	}
	for (auto fmt : {MTLPixelFormatDepth16Unorm, MTLPixelFormatDepth32Float, MTLPixelFormatStencil8}) {
		auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
		pass.stencilAttachment.clearStencil = 255;
		auto* a = FirstUse::ZeroAttachment(pass, fmt, 0, 4, 1);
		if (fmt == MTLPixelFormatStencil8) {
			PSM_CHECK(a == pass.stencilAttachment && pass.stencilAttachment.clearStencil == 0);
		} else {
			PSM_CHECK(a == pass.depthAttachment && pass.depthAttachment.clearDepth == 0);
		}
		PSM_EQ(pass.renderTargetArrayLength, 4u);
		PSM_EQ(a.loadAction, MTLLoadActionClear);
		PSM_EQ(a.storeAction, MTLStoreActionStore);
	}
}

PSM_TEST(short_upload_preserves_complete_regions_and_skips_stale_staging) {
	struct Region {
		uint64_t tiled_offset, tiled_size, linear_offset;
		uint32_t slice_bytes, depth;
	};
	// The smallest mip is first in guest memory and last in staging.
	const std::vector<Region> plan {{512, 512, 0, 128, 3}, {256, 256, 512, 64, 1}, {0, 256, 768, 16, 1}};
	struct Case { uint64_t size, complete; };
	for (const auto [size, complete]: {Case {0, 0}, Case {511, 1}, Case {512, 2}, Case {1024, 3}}) {
		auto valid = plan;
		std::vector<Region> missing;
		const auto span = FirstUse::SplitMissing(valid, missing, size);
		PSM_EQ(span, size < 1024 ? 384u : 0u);
		PSM_EQ(valid.size(), complete);
		PSM_EQ(valid.size() + missing.size(), plan.size());
		for (const auto& r : missing) {
			PSM_EQ(r.linear_offset, 0u);
			PSM_CHECK(r.tiled_offset + r.tiled_size > size);
		}
		for (const auto& r : valid) {
			PSM_CHECK(r.tiled_offset + r.tiled_size <= size);
			PSM_EQ(r.linear_offset, r.tiled_offset == 0 ? 768u : r.tiled_offset == 256 ? 512u : 0u);
		}
	}
}

PSM_TEST(blit_zero_plan_covers_rgb9e5_volume_array_and_odd_bc_strips) {
	std::vector<FirstUse::BlitZeroCopy> copies;
	// Invalid inputs fail cleanly.
	PSM_EQ(FirstUse::BuildBlitZeroPlan(0, 16, 1, 1, 1, 4, 1, false, 4096, copies), 0u);
	PSM_CHECK(copies.empty());
	PSM_EQ(FirstUse::BuildBlitZeroPlan(16, 16, 1, 1, 1, 0, 1, false, 4096, copies), 0u);
	PSM_CHECK(copies.empty());

	// RGB9E5Float (4 B/px, block 1), 64x10, 3 mips, tiny strip cap (512 B -> 2 rows/strip at mip 0).
	const uint64_t need_rgb9e5 = FirstUse::BuildBlitZeroPlan(64, 10, 1, 1, 3, 4, 1, false, 512, copies);
	PSM_EQ(need_rgb9e5, 512u);
	// Mip 0: 64x10 -> 5 strips of 2 rows; mip 1: 32x5 -> 2 strips (4 + 1); mip 2: 16x2 -> 1 strip.
	PSM_EQ(copies.size(), 8u);
	for (uint32_t mip = 0; mip < 3; ++mip) {
		const uint32_t th = std::max(10u >> mip, 1u);
		uint32_t       next_y = 0;
		for (const auto& c: copies) {
			if (c.level != mip) continue;
			PSM_EQ(c.origin_y, next_y);
			PSM_EQ(c.slice, 0u);
			PSM_EQ(c.origin_z, 0u);
			PSM_CHECK(c.image_bytes <= need_rgb9e5);
			next_y += c.texel_height;
		}
		PSM_EQ(next_y, th);
	}

	// 3D volume 16x10x5, 3 mips, RGBA16F (8 B/px): depth shrinks 5 -> 2 -> 1 (total 8 depth planes).
	const uint64_t need_vol = FirstUse::BuildBlitZeroPlan(16, 10, 5, 1, 3, 8, 1, true, 65536, copies);
	PSM_EQ(need_vol, 16u * 10u * 8u);
	PSM_EQ(copies.size(), 8u);
	uint32_t z_counts[3] = {};
	for (const auto& c: copies) {
		PSM_EQ(c.slice, 0u);
		PSM_EQ(c.origin_z, z_counts[c.level]);
		z_counts[c.level]++;
	}
	PSM_EQ(z_counts[0], 5u);
	PSM_EQ(z_counts[1], 2u);
	PSM_EQ(z_counts[2], 1u);

	// 2D array 12x12, 3 layers, 2 mips: 3 layers at each mip.
	PSM_EQ(FirstUse::BuildBlitZeroPlan(12, 12, 1, 3, 2, 4, 1, false, 65536, copies), 12u * 12u * 4u);
	PSM_EQ(copies.size(), 6u);
	PSM_EQ(copies[2].level, 0u);
	PSM_EQ(copies[2].slice, 2u);
	PSM_EQ(copies[5].level, 1u);
	PSM_EQ(copies[5].slice, 2u);

	// BC7 (16 B / 4x4 block) with odd mip chain 10x10 -> 5x5 -> 2x2 -> 1x1 and strip cap 96 B (2 block rows/strip at mip 0).
	const uint64_t need_bc = FirstUse::BuildBlitZeroPlan(10, 10, 1, 1, 4, 16, 4, false, 96, copies);
	// Mip 0: bw=3 (row=48 B), bh=3 -> 2 block rows (height 8, 96 B) + 1 block row (height 2, 48 B).
	PSM_EQ(need_bc, 96u);
	PSM_EQ(copies.size(), 5u); // 2 strips for mip 0, 1 each for mips 1..3
	PSM_EQ(copies[0].origin_y, 0u);
	PSM_EQ(copies[0].texel_height, 8u);
	PSM_EQ(copies[1].origin_y, 8u);
	PSM_EQ(copies[1].texel_height, 2u);
	PSM_EQ(copies[2].texel_width, 5u);
	PSM_EQ(copies[2].texel_height, 5u);
	PSM_EQ(copies[3].texel_width, 2u);
	PSM_EQ(copies[4].texel_width, 1u);
}

PSM_TEST(alias_evaluation_handles_partial_multi_target_and_safe_subranges) {
	constexpr uint64_t Base = 0x10000000ull;
	constexpr uint64_t MiB  = 1ull << 20u;
	FirstUse::TargetSpan s {};
	s.uid          = 1;
	s.address      = Base;
	s.size         = 4 * MiB;
	s.write_serial = 100;
	s.width        = 1024;
	s.height       = 1024;
	s.bytes        = 4;

	// 1. Cross-boundary partial overlap (ReachedFromOutside): default keeps, strict clears.
	FirstUse::TargetSpan partial {};
	partial.uid          = 2;
	partial.address      = Base + 2 * MiB;
	partial.size         = 4 * MiB;
	partial.write_serial = 150;
	{
		const std::vector<FirstUse::TargetSpan> list {partial};
		const auto def = FirstUse::EvaluateAlias(s, list, false);
		const auto str = FirstUse::EvaluateAlias(s, list, true);
		PSM_CHECK(def.action == FirstUse::AliasAction::Keep);
		PSM_CHECK(str.action == FirstUse::AliasAction::Clear);
		PSM_EQ(str.newest_serial, 150u);
		// Decided once: bumping write_serial to newest_serial makes subsequent checks Keep.
		auto settled = s;
		settled.write_serial = str.newest_serial;
		PSM_CHECK(FirstUse::EvaluateAlias(settled, list, true).action == FirstUse::AliasAction::Keep);
	}

	// 2. Two smaller targets covering all of `s`: default keeps, strict clears with max serial.
	FirstUse::TargetSpan half0 = partial, half1 = partial;
	half0.uid = 3; half0.address = Base;           half0.size = 2 * MiB; half0.write_serial = 120;
	half1.uid = 4; half1.address = Base + 2 * MiB; half1.size = 2 * MiB; half1.write_serial = 135;
	{
		const std::vector<FirstUse::TargetSpan> list {half0, half1};
		PSM_CHECK(FirstUse::EvaluateAlias(s, list, false).action == FirstUse::AliasAction::Keep);
		const auto str = FirstUse::EvaluateAlias(s, list, true);
		PSM_CHECK(str.action == FirstUse::AliasAction::Clear);
		PSM_EQ(str.newest_serial, 135u);
	}

	// 3. Single sub-mip / sub-slice target strictly inside `s`: both default and strict Keep!
	{
		const std::vector<FirstUse::TargetSpan> list {half0};
		PSM_CHECK(FirstUse::EvaluateAlias(s, list, false).action == FirstUse::AliasAction::Keep);
		PSM_CHECK(FirstUse::EvaluateAlias(s, list, true).action == FirstUse::AliasAction::Keep);
	}

	// 4. Same-extent non-float reinterpret (RGBA8 -> R32Uint): CopyReinterpret in both modes.
	FirstUse::TargetSpan reinterpret = s;
	reinterpret.uid          = 5;
	reinterpret.write_serial = 200;
	{
		const std::vector<FirstUse::TargetSpan> list {reinterpret};
		const auto def = FirstUse::EvaluateAlias(s, list, false);
		const auto str = FirstUse::EvaluateAlias(s, list, true);
		PSM_CHECK(def.action == FirstUse::AliasAction::CopyReinterpret && def.copy_uid == 5u);
		PSM_CHECK(str.action == FirstUse::AliasAction::CopyReinterpret && str.copy_uid == 5u);
	}

	// 5. Two distinct float formats at same address/extent: Clear (not reinterpret).
	auto sf = s, tf = reinterpret;
	sf.is_float = true;
	tf.is_float = true;
	{
		const std::vector<FirstUse::TargetSpan> list {tf};
		PSM_CHECK(FirstUse::EvaluateAlias(sf, list, true).action == FirstUse::AliasAction::Clear);
	}

	// 6. Older overlapping target does not invalidate.
	partial.write_serial = 99;
	{
		const std::vector<FirstUse::TargetSpan> list {partial};
		PSM_CHECK(FirstUse::EvaluateAlias(s, list, true).action == FirstUse::AliasAction::Keep);
	}
}

PSM_TEST_MAIN()
