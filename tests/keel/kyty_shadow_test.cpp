// SPDX-License-Identifier: GPL-2.0-only
// Owner: part shadow. shadow_kyty.cpp: Kyty CpSeq op -> canonical tuple, and the HW:: register hash (stable, sensitive).
// Needs the Kyty headers, so it is NOT picked up by build_cp_tests.sh (no cp_ prefix). Build (laptop or box, no game, no link of Kyty objects):
//   clang++ -std=c++20 -arch arm64 -fno-rtti -fno-exceptions -DTRACY_ENABLE -DTRACY_MANUAL_LIFETIME -DTRACY_NO_CRASH_HANDLER -DTRACY_ON_DEMAND
//     -I<build dir with cmake_config.h> -I src -I src/keel/include -I src/compat/arm64 -I 3rdparty/{fmt/include,magic_enum/include/magic_enum,xxHash,
//     Vulkan-Headers/include,VulkanMemoryAllocator/include,spdlog/include,SPIRV-Headers/include,stb,nlohmann_json/include,SDL3/include,imgui}
//     -isystem 3rdparty/tracy/public tests/keel/kyty_shadow_test.cpp src/keel/cp/shadow.cpp -o kyty_shadow_test
#include "check.h"
#include "../../src/keel/cp/shadow_kyty.cpp"

using namespace Keel::Cp;
namespace KS = Keel::Cp::shadow;

static HW::Shader MakeShader() { return HW::Shader(); }

int main() {
	// ---- register hash -------------------------------------------------------------------------------------------------------
	HW::Context c; HW::UserConfig u; HW::Shader s;
	const KS::RegsDigest base = KS::HashRegs(c, u, s);
	CHECK(base.fields > 500);
	CHECK(base == KS::HashRegs(c, u, s));                      // stable
	{ HW::Context c2 = c; HW::UserConfig u2 = u; HW::Shader s2 = s; CHECK(base == KS::HashRegs(c2, u2, s2)); } // a copy hashes alike
	{ HW::Context c2; HW::UserConfig u2; HW::Shader s2; CHECK(base == KS::HashRegs(c2, u2, s2)); }              // independent of object identity / padding
	{ Keel::Regs r{&c, &u, &s}; uint64_t h = 0, n = 0; Keel::CpRegsHash(r, &h, &n); CHECK(h == base.hash && n == base.fields * 8ull); }
	{ Keel::Regs r{}; uint64_t h = 5, n = 5; Keel::CpRegsHash(r, &h, &n); CHECK(h == 0 && n == 0); }
	// sensitivity: one change in each of many different fields changes the hash, and every change gives its own value
	std::vector<uint64_t> seen; seen.push_back(base.hash);
	auto probe = [&](auto&& mutate) {
		HW::Context c2 = c; HW::UserConfig u2 = u; HW::Shader s2 = s;
		mutate(c2, u2, s2);
		const auto d = KS::HashRegs(c2, u2, s2);
		CHECK(d.hash != base.hash);
		for (uint64_t h: seen) CHECK(h != d.hash);
		seen.push_back(d.hash);
	};
	probe([](HW::Context& c2, HW::UserConfig&, HW::Shader&) { c2.SetColorBase(3, HW::ColorBase{0x1000}); });
	probe([](HW::Context& c2, HW::UserConfig&, HW::Shader&) { c2.SetColorBase(7, HW::ColorBase{0x1000}); });
	probe([](HW::Context& c2, HW::UserConfig&, HW::Shader&) { HW::ColorView v; v.last_array_slice_index = 5; c2.SetColorView(0, v); });
	probe([](HW::Context& c2, HW::UserConfig&, HW::Shader&) { HW::ColorInfo i; i.blend_clamp = true; c2.SetColorInfo(1, i); });
	probe([](HW::Context& c2, HW::UserConfig&, HW::Shader&) { HW::ColorAttrib a; a.num_samples = 2; c2.SetColorAttrib(2, a); });
	probe([](HW::Context& c2, HW::UserConfig&, HW::Shader&) { HW::ColorDccControl d; d.color_transform = 3; c2.SetColorDccControl(4, d); });
	probe([](HW::Context& c2, HW::UserConfig&, HW::Shader&) { c2.SetColorCmask(5, HW::ColorCmask{0x20}); });
	probe([](HW::Context& c2, HW::UserConfig&, HW::Shader&) { c2.SetColorClearWord1(6, HW::ColorClearWord1{9}); });
	probe([](HW::Context& c2, HW::UserConfig&, HW::Shader&) { HW::BlendControl b; b.enable = true; c2.SetBlendControl(6, b); });
	probe([](HW::Context& c2, HW::UserConfig&, HW::Shader&) { c2.SetRenderTargetMask(0xff); });
	probe([](HW::Context& c2, HW::UserConfig&, HW::Shader&) { c2.SetShaderStages(0x20); });
	probe([](HW::Context& c2, HW::UserConfig&, HW::Shader&) { HW::DepthControl d; d.z_enable = true; c2.SetDepthControl(d); });
	probe([](HW::Context& c2, HW::UserConfig&, HW::Shader&) { HW::StencilMask m; m.stencil_opval_bf = 1; c2.SetStencilMask(m); });
	probe([](HW::Context& c2, HW::UserConfig&, HW::Shader&) { c2.SetDepthClearValue(0.5f); });
	probe([](HW::Context& c2, HW::UserConfig&, HW::Shader&) { c2.SetDepthBoundsMax(2.0f); });
	probe([](HW::Context& c2, HW::UserConfig&, HW::Shader&) { c2.SetLineWidth(3.0f); });
	probe([](HW::Context& c2, HW::UserConfig&, HW::Shader&) { c2.SetPrimitiveResetIndex(7); });
	probe([](HW::Context& c2, HW::UserConfig&, HW::Shader&) { c2.SetAaMask(1, 0x1234); });
	probe([](HW::Context& c2, HW::UserConfig&, HW::Shader&) { c2.SetUserClipPlane(23, 1); });
	probe([](HW::Context& c2, HW::UserConfig&, HW::Shader&) { c2.SetViewportXScale(15, 2.0f); });
	probe([](HW::Context& c2, HW::UserConfig&, HW::Shader&) { c2.SetPsInputSettings(31, 9); });
	probe([](HW::Context& c2, HW::UserConfig&, HW::Shader&) { c2.SetTargetOutputMode(7, 3); });
	probe([](HW::Context& c2, HW::UserConfig&, HW::Shader&) { c2.SetVsOutConfig(0x40); });
	probe([](HW::Context& c2, HW::UserConfig&, HW::Shader&) { c2.SetTfParam(0x40); });
	probe([](HW::Context& c2, HW::UserConfig&, HW::Shader&) { c2.SetAlphaToMaskEnable(true); });
	probe([](HW::Context&, HW::UserConfig& u2, HW::Shader&) { u2.SetPrimitiveType(static_cast<Libs::Graphics::Prospero::PrimitiveType>(4)); });
	probe([](HW::Context&, HW::UserConfig& u2, HW::Shader&) { u2.SetIndexOffset(9); });
	probe([](HW::Context&, HW::UserConfig& u2, HW::Shader&) { u2.SetGdsOaCntl(3); });
	probe([](HW::Context&, HW::UserConfig& u2, HW::Shader&) { u2.SetFsrWindow(1, 4); });
	probe([](HW::Context&, HW::UserConfig&, HW::Shader& s2) { s2.SetPsShaderBase(0x10000); });
	probe([](HW::Context&, HW::UserConfig&, HW::Shader& s2) { s2.SetGsUserSgpr(31, 7, HW::UserSgprType::Vsharp); });
	probe([](HW::Context&, HW::UserConfig&, HW::Shader& s2) { s2.SetGsUserSgpr(31, 7, HW::UserSgprType::Region); });
	probe([](HW::Context&, HW::UserConfig&, HW::Shader& s2) { s2.SetCsUserSgpr(15, 7, HW::UserSgprType::Unknown); });
	probe([](HW::Context&, HW::UserConfig&, HW::Shader& s2) { s2.SetHsUserSgpr(0, 7, HW::UserSgprType::Unknown); });
	probe([](HW::Context&, HW::UserConfig&, HW::Shader& s2) { HW::CsStageRegisters r; r.num_thread_z = 4; s2.SetCsShader(r); });
	probe([](HW::Context&, HW::UserConfig&, HW::Shader& s2) { s2.SetStartInstanceUserSgpr(3); });
	probe([](HW::Context&, HW::UserConfig&, HW::Shader& s2) { s2.SetHsShaderBase(0x40); });
	(void)MakeShader;

	// ---- Kyty op -> tuple ----------------------------------------------------------------------------------------------------
	using KO = Libs::Graphics::CpSeq::OpKind;
	auto kt = [&](KO k, const void* payload, uint16_t flags, const void* data = nullptr, uint32_t dsz = 0) {
		KS::Tuple t; const bool ok = KS::KytyToTuple(static_cast<uint32_t>(k), 11, flags, payload, data, dsz, &t); CHECK(ok); return t; };
	{ // draw index with transport fields set: they vanish, InheritInstances becomes the tuple flag
		Libs::Graphics::CpSeq::DrawIndexOp k{}; k.index_addr = 0x1000; k.index_count = 3; k.instance_count = 2; k.base_vertex = -4; k.flags = Libs::Graphics::CpSeq::DrawFlagInheritInstances | Libs::Graphics::CpSeq::DrawFlagSnapshot; k.window = 99; k.snapshot = 7;
		Keel::Cp::DrawIndexOp e{}; e.index_addr = 0x1000; e.index_count = 3; e.instance_count = 2; e.base_vertex = -4;
		const KS::Tuple got = kt(KO::DrawIndex, &k, 0), want = KS::MakeTuple(OpKind::DrawIndex, 11, &e, sizeof e, nullptr, 0, FlagInheritInstances);
		CHECK(KS::Compare(want, got).Equal());
		k.window = 5; k.snapshot = 1; CHECK(KS::Compare(want, kt(KO::DrawIndex, &k, 0)).Equal()); // transport differences do not matter
		k.flags = 0; CHECK(KS::Compare(want, kt(KO::DrawIndex, &k, 0)).where == KS::Diff::Where::Flags);
		k.flags = Libs::Graphics::CpSeq::DrawFlagInheritInstances; k.index_count = 4; const auto d = KS::Compare(want, kt(KO::DrawIndex, &k, 0)); CHECK(d.where == KS::Diff::Where::Field && std::strcmp(d.field, "index_count") == 0);
	}
	{ Libs::Graphics::CpSeq::DrawIndirectOp k{}; k.args_base = 0x20000; k.data_offset = 8; k.stride = 16; k.flags = Libs::Graphics::CpSeq::IndirectFlagIndexed | Libs::Graphics::CpSeq::IndirectFlagSnapshot | Libs::Graphics::CpSeq::IndirectFlagPrepared; k.window = 3; k.snapshot = 2;
		Keel::Cp::DrawIndirectOp e{}; e.args_base = 0x20000; e.data_offset = 8; e.stride = 16; e.flags = IndirectFlagIndexed;
		CHECK(KS::Compare(KS::MakeTuple(OpKind::DrawIndirectMulti, 11, &e, sizeof e, nullptr, 0), kt(KO::DrawIndirectMulti, &k, 0)).Equal()); }
	{ Libs::Graphics::CpSeq::DispatchDirectOp k{}; k.x = 4; k.y = 5; k.z = 6; k.mode = 1; k.flags = Libs::Graphics::CpSeq::DispatchFlagSnapshot; k.snapshot = 9; k.window = 4;
		Keel::Cp::DispatchDirectOp e{}; e.x = 4; e.y = 5; e.z = 6; e.mode = 1; CHECK(KS::Compare(KS::MakeTuple(OpKind::DispatchDirect, 11, &e, sizeof e, nullptr, 0), kt(KO::DispatchDirect, &k, 0)).Equal()); }
	{ const uint32_t data[3] = {1, 2, 3}; Libs::Graphics::CpSeq::WriteDataOp k{}; k.dst = 0x5000; k.dw_num = 3; k.write_control = 0x100;
		Keel::Cp::WriteDataOp e{}; e.dst = 0x5000; e.dw_num = 3; e.write_control = 0x100;
		CHECK(KS::Compare(KS::MakeTuple(OpKind::WriteData, 11, &e, sizeof e, data, 12), kt(KO::WriteData, &k, 0, data, 12)).Equal());
		const uint32_t data2[3] = {1, 2, 4}; CHECK(!KS::Compare(KS::MakeTuple(OpKind::WriteData, 11, &e, sizeof e, data, 12), kt(KO::WriteData, &k, 0, data2, 12)).Equal()); }
	{ Libs::Graphics::CpSeq::EndOfPipeOp k{}; k.dst = 8; k.value = 9; k.interrupt_selector = 2; k.interrupt_context_id = 5; k.size = 8; Keel::Cp::EndOfPipeOp e{}; e.dst = 8; e.value = 9; e.interrupt_selector = 2; e.interrupt_context_id = 5; e.size = 8;
		CHECK(KS::Compare(KS::MakeTuple(OpKind::EndOfPipe, 11, &e, sizeof e, nullptr, 0), kt(KO::EndOfPipe, &k, 0)).Equal()); }
	{ Libs::Graphics::CpSeq::ReleaseMemOp k{}; for (int i = 0; i < 7; i++) k.body[i] = 100 + i; Keel::Cp::ReleaseMemOp e{}; for (int i = 0; i < 7; i++) e.body[i] = 100 + i;
		CHECK(KS::Compare(KS::MakeTuple(OpKind::ReleaseMem, 11, &e, sizeof e, nullptr, 0), kt(KO::ReleaseMem, &k, 0)).Equal()); }
	{ Libs::Graphics::CpSeq::WaitRegMemOp k{}; k.addr = 0x40; k.ref = 1; k.mask = 0xff; k.func = 3; k.poll = 10; k.wait_op = 1; k.size = 8; Keel::Cp::WaitRegMemOp e{}; e.addr = 0x40; e.ref = 1; e.mask = 0xff; e.func = 3; e.poll = 10; e.wait_op = 1; e.size = 8;
		CHECK(KS::Compare(KS::MakeTuple(OpKind::WaitRegMem, 11, &e, sizeof e, nullptr, 0), kt(KO::WaitRegMem, &k, 0)).Equal()); }
	{ Libs::Graphics::CpSeq::ReadCheckOp k{}; k.address = 0x70; k.size = 24; k.hash = 0xabc; Keel::Cp::ReadCheckOp e{}; e.address = 0x70; e.size = 24; e.hash = 0xabc;
		CHECK(KS::Compare(KS::MakeTuple(OpKind::ReadCheck, 11, &e, sizeof e, nullptr, 0), kt(KO::ReadCheck, &k, 0)).Equal()); }
	{ Libs::Graphics::CpSeq::FlipOp k{}; k.flip_arg = -1; k.handle = 1; k.variant = 2; Keel::Cp::FlipOp e{}; e.flip_arg = -1; e.handle = 1; e.variant = 2;
		CHECK(KS::Compare(KS::MakeTuple(OpKind::Flip, 11, &e, sizeof e, nullptr, 0), kt(KO::Flip, &k, 0)).Equal()); }
	{ Libs::Graphics::CpSeq::BundleCompactOp k{}; for (int i = 0; i < 16; i++) k.user_data[i] = i; Keel::Cp::BundleCompactOp e{}; for (int i = 0; i < 16; i++) e.user_data[i] = i;
		CHECK(KS::Compare(KS::MakeTuple(OpKind::BundleCompact, 11, &e, sizeof e, nullptr, 0), kt(KO::BundleCompact, &k, 0)).Equal()); }
	// not compared: transport kinds, Pssr
	{ KS::Tuple t; char junk[256] = {};
		for (KO k: {KO::StreamBegin, KO::StreamEnd, KO::Handoff, KO::LockstepRead, KO::SkipSlots, KO::Pssr}) CHECK(!KS::KytyToTuple(static_cast<uint32_t>(k), 1, 0, junk, nullptr, 0, &t)); }
	// every Kyty kind that has a Keel counterpart maps to the Keel kind of the same name
	{ OpKind o; CHECK(KS::MapKytyKind(static_cast<uint32_t>(KO::DrawIndirectMulti), &o) && o == OpKind::DrawIndirectMulti); CHECK(KS::MapKytyKind(static_cast<uint32_t>(KO::BundleCompact), &o) && o == OpKind::BundleCompact); }
	// shadow off = zero cost: the tap's guard is one bool, false unless KEEL_CP=2
	CHECK(!ShadowTap::Active());
	return Finish("kyty_shadow_test");
}
