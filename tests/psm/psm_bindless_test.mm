// psm-src: src/graphics/psm/psm_segptr.cpp
// psm_bindless: a synthetic kernel with runtime image arrays (its SPIR-V converted by psm_spirv), on
// a real device: keys of a guest table, keys out of range, T#s that change between two dispatches of
// one command buffer, the feedback path, runtime T#s, a 2D texture of a 3D array, replaced textures,
// record pointer tables, residency through a residency set only.
// psm-src: src/graphics/psm/psm_bindless.mm
// psm-src: src/graphics/psm/psm_spirv.cpp
// psm-flags: -I/opt/homebrew/opt/spirv-cross/include -Wno-invalid-offsetof
// psm-flags: /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-msl.a /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-glsl.a /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-core.a

#include "graphics/psm/psm.h"
#include "graphics/psm/psm_bindless.h"
#include "graphics/psm/psm_spirv.h"
#include "psm_bindless_spv.inc"
#include "psm_test.h"

#include <map>
#include <vector>

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;
namespace IR = ShaderRecompiler::IR;
using Kind   = IR::DescriptorBindingKind;
using Dim    = ShaderRecompiler::Decoder::ImageDimension;

namespace Libs::Graphics::Psm {
static int g_unsupported = 0;
void Unsupported(const char*) {
	g_unsupported++;
}
} // namespace Libs::Graphics::Psm

namespace {

constexpr uint64_t GuestBase = 0x100000;

// The stand-ins of psm_sync, psm_memory and psm_texture.
uint64_t             g_tick = 1, g_done = 0;
std::vector<uint8_t> g_guest(1u << 20u);
id<MTLResidencySet>  g_residency = nil;
struct Made {
	id<MTLTexture> texture;
	uint32_t       generation = 0;
};
std::map<std::pair<uint32_t, uint32_t>, Made> g_textures; // (T# address, dim)
uint32_t                                      g_generation = 0; // of every texture
uint32_t                                      g_made = 0, g_commit_at = 0;

id<MTLTexture> NewTexture(ViewUse::Dim dim, uint8_t value) {
	auto* d        = [MTLTextureDescriptor new];
	d.textureType  = dim == ViewUse::Dim::D3 ? MTLTextureType3D : dim == ViewUse::Dim::D2 ? MTLTextureType2D : MTLTextureType2DArray;
	d.pixelFormat  = MTLPixelFormatRGBA8Unorm;
	d.width        = d.height = 1;
	d.storageMode  = MTLStorageModeShared;
	d.usage        = MTLTextureUsageShaderRead;
	auto texture   = [PsmTest::Device() newTextureWithDescriptor:d];
	const uint8_t px[4] = {value, 0, 0, 255};
	[texture replaceRegion:dim == ViewUse::Dim::D3 ? MTLRegionMake3D(0, 0, 0, 1, 1, 1) : MTLRegionMake2D(0, 0, 1, 1)
	           mipmapLevel:0 slice:0 withBytes:px bytesPerRow:4 bytesPerImage:4];
	[g_residency addAllocation:texture];
	[g_residency commit];
	return texture;
}

// A T# of a texture that reads `value`: the address is the value.
void Tsharp(uint32_t* w, uint32_t value, Prospero::ImageType type = Prospero::ImageType::kColor2D,
            uint32_t format = 56) {
	std::memset(w, 0, 32);
	w[0] = value;
	w[1] = format << 20u;
	w[3] = static_cast<uint32_t>(type) << 28u;
}

BindlessTable* NewTable(uint32_t eager, uint32_t budget = 256, bool volumes = true, uint32_t age = 0,
                        uint32_t slots = 4096) {
	BindlessTable::Host host {
	    .tick      = [] { return g_tick; },
	    .completed = [] { return g_done; },
	    .read =
	        [](uint64_t address, void* out, uint64_t size) {
		        if (address < GuestBase || address + size > GuestBase + g_guest.size()) return false;
		        std::memcpy(out, g_guest.data() + (address - GuestBase), size);
		        return true;
	        },
	    .texture =
	        [](const uint32_t* words, const ViewUse& use) {
		        TextureRef ref;
		        ref.null   = words[0] == 0;
		        auto& made = g_textures[{words[0], static_cast<uint32_t>(use.dim)}];
		        if (made.texture == nil || (!ref.null && made.generation != g_generation)) {
			        made = {NewTexture(use.dim, static_cast<uint8_t>(words[0] + g_generation)), g_generation};
			        g_made++;
			        if (g_commit_at != 0 && g_made == g_commit_at) g_tick++; // an upload that commits
		        }
		        ref.texture = ref.base = made.texture;
		        ref.resource_id        = made.texture.gpuResourceID._impl;
		        ref.target             = words[7] == 77;
		        return ref;
	        },
	    .numeric  = [](Prospero::BufferFormat f) {
            return static_cast<uint32_t>(f) == 57 ? Prospero::TextureNumericClass::Uint : Prospero::TextureNumericClass::Float;
        },
	    .view =
	        [](const IR::ImageResource& r) {
		        ViewUse use;
		        use.dim = r.dimension == Dim::Dim3D ? ViewUse::Dim::D3 : r.dimension == Dim::Dim2DArray ? ViewUse::Dim::D2Array : ViewUse::Dim::D2;
		        return use;
	        },
	    .resident = [](id<MTLAllocation> a) { [g_residency addAllocation:a]; [g_residency commit]; }};
	BindlessTable::Options options;
	options.entries           = 1u << 18u;
	options.slots             = slots;
	options.eager             = eager;
	options.budget            = budget;
	options.age               = age;
	options.volumes_as_arrays = volumes;
	return new BindlessTable(PsmTest::Device(), host, options);
}

struct Rig {
	id<MTLComputePipelineState> pipeline = nil;
	id<MTLCommandQueue>         queue    = nil;
	id<MTLBuffer>               data     = nil; // the output, then per dispatch argument blocks
	ShaderReflection            refl;
	id<MTLSamplerState>         sampler = nil;
	uint64_t                    next    = 65536;
	id<MTLCommandBuffer>        cb      = nil;
	id<MTLComputeCommandEncoder> encoder = nil;
	std::vector<IR::ImageResource> images;
	std::vector<id<MTLTexture>>    targets;

	bool Init() {
		static MslResult                   msl;
		static id<MTLComputePipelineState> made = nil;
		id<MTLDevice>                      device = PsmTest::Device();
		if (device == nil) return false;
		if (made == nil) {
			msl = SpirvToMsl(BindlessComp, ShaderType::Compute, 0);
			if (!msl.ok) std::printf("convert: %s\n", msl.error.c_str());
			PSM_CHECK(msl.ok && msl.refl.uses_bindless && msl.refl.writes_memory);
			if (!msl.ok) return false;
			auto* options = [MTLCompileOptions new];
			options.languageVersion = MTLLanguageVersion3_2;
			NSError* error = nil;
			id<MTLLibrary> library = [device newLibraryWithSource:@(msl.msl.c_str()) options:options error:&error];
			if (library == nil) std::printf("%s\n%s\n", error.localizedDescription.UTF8String, msl.msl.c_str());
			PSM_CHECK(library != nil);
			if (library == nil) return false;
			made = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"main0"] error:&error];
			PSM_CHECK(made != nil);
		}
		pipeline = made;
		refl     = msl.refl;
		queue    = [device newCommandQueue];
		g_residency = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
		[queue addResidencySet:g_residency];
		data = [device newBufferWithLength:1u << 20u options:MTLResourceStorageModeShared];
		[g_residency addAllocation:data];
		[g_residency commit];
		auto* sd = [MTLSamplerDescriptor new];
		sd.supportArgumentBuffers = YES;
		sampler = [device newSamplerStateWithDescriptor:sd];
		g_textures.clear();
		g_tick = 1, g_done = 0, g_generation = 0, g_made = 0, g_commit_at = 0, g_unsupported = 0;
		std::memset(g_guest.data(), 0, g_guest.size());
		images.assign(1, {});
		images[0].dimension = Dim::Dim2D;
		images[0].bindless  = true;
		return made != nil;
	}
	uint32_t* Out() { return static_cast<uint32_t*>(data.contents); }
	// One dispatch that reads keys [first, +count) into out[at...].
	void Dispatch(BindlessTable& table, const IR::BindlessHeapUse& use, uint32_t at, uint32_t first, uint32_t count,
	              uint32_t mode = 0, const uint32_t* tsharp = nullptr) {
		std::vector<uint32_t> srt(8, 0u);
		targets.clear();
		for (uint32_t attempt = 0; attempt < 3; attempt++) { // as ResolveStage
			const auto tick = g_tick;
			srt.assign(8, 0u);
			table.Prepare({use}, images, srt, targets);
			if (tick == g_tick) break;
		}
		if (cb == nil) {
			cb      = [queue commandBuffer];
			encoder = [cb computeCommandEncoder];
			[encoder setComputePipelineState:pipeline];
		}
		auto* bytes = static_cast<uint8_t*>(data.contents);
		ArgWriter args(refl, bytes + next, data.gpuAddress + next);
		std::memcpy(bytes + next + 1024, srt.data(), srt.size() * 4);
		args.Buffer(refl.Find(Kind::Buffers)->slot, data.gpuAddress, 65536);
		args.Buffer(refl.Find(Kind::FlattenedSrt)->slot, data.gpuAddress + next + 1024, srt.size() * 4);
		args.Resource(refl.Find(Kind::Samplers)->slot, sampler.gpuResourceID);
		uint32_t push[32] = {at, count, first, mode, use.mapping_offset};
		if (tsharp != nullptr) std::copy_n(tsharp, 8, push + 8);
		[encoder setBuffer:data offset:next atIndex:ArgsBufferIndex];
		[encoder setBytes:push length:sizeof(push) atIndex:PushBufferIndex];
		table.Bind(encoder, EncoderStage::Compute);
		[encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
		[encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
		next += 2048;
	}
	void Finish() {
		[encoder endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		PSM_CHECK(cb.error == nil);
		if (cb.error != nil) std::printf("%s\n", cb.error.localizedDescription.UTF8String);
		cb      = nil;
		encoder = nil;
		g_done  = g_tick++;
	}
};

IR::BindlessHeapUse Use(uint32_t keys) {
	IR::BindlessHeapUse use;
	use.base           = GuestBase;
	use.size           = keys * 32u;
	use.mapping_offset = 2;
	return use;
}
uint32_t* Guest(uint64_t offset) {
	return reinterpret_cast<uint32_t*>(g_guest.data() + offset);
}
constexpr uint32_t V(uint32_t value) { return 0x100u | value; }

} // namespace

PSM_TEST(keys_and_out_of_range) {
	Rig rig;
	if (!rig.Init()) return;
	auto* table = NewTable(256);
	for (uint32_t i = 0; i < 8; i++) Tsharp(Guest(i * 32), 10 + i);
	Tsharp(Guest(3 * 32), 0);                                         // a null T#
	Tsharp(Guest(4 * 32), 14, Prospero::ImageType::kColor3D);         // not for a 2D array
	Tsharp(Guest(5 * 32), 15, Prospero::ImageType::kColor2D, 57);     // an integer format
	rig.Dispatch(*table, Use(8), 0, 0, 12);
	rig.Dispatch(*table, Use(8), 32, 0xfffffff0u, 2);
	rig.Finish();
	const uint32_t want[12] = {10, 11, 12, 0, 0, 0, 16, 17, 0, 0, 0, 0};
	for (uint32_t i = 0; i < 12; i++) PSM_CHECK(rig.Out()[i] == V(want[i]));
	PSM_CHECK(rig.Out()[32] == V(0) && rig.Out()[33] == V(0));
	const auto s = table->GetStats();
	PSM_CHECK(s.heaps == 1 && s.keys == 8 && s.slots == 5 && s.versions == 0 && g_unsupported == 0);
}

// T#s that change between two dispatches of one command buffer: each sees its own.
PSM_TEST(tsharp_changes_between_dispatches) {
	Rig rig;
	if (!rig.Init()) return;
	auto* table = NewTable(256);
	for (uint32_t i = 0; i < 4; i++) Tsharp(Guest(i * 32), 20 + i);
	for (uint32_t n = 0; n < 6; n++) {
		Tsharp(Guest(1 * 32), 50 + n);
		if (n == 3) Tsharp(Guest(2 * 32), 0);
		if (n == 5) Tsharp(Guest(2 * 32), 90);
		rig.Dispatch(*table, Use(4), n * 4, 0, 4);
	}
	rig.Finish();
	for (uint32_t n = 0; n < 6; n++) {
		PSM_CHECK(rig.Out()[n * 4 + 0] == V(20));
		PSM_CHECK(rig.Out()[n * 4 + 1] == V(50 + n));
		PSM_CHECK(rig.Out()[n * 4 + 2] == V(n < 3 ? 22 : n < 5 ? 0 : 90));
		PSM_CHECK(rig.Out()[n * 4 + 3] == V(23));
	}
	PSM_CHECK(table->GetStats().versions == 5);
	// Completed: the old versions are used again, and nothing moves when nothing changes.
	const auto used = table->GetStats().used;
	for (uint32_t n = 0; n < 20; n++) {
		Tsharp(Guest(1 * 32), 60 + (n & 7u));
		rig.Dispatch(*table, Use(4), 0, 0, 4);
		rig.Finish();
		PSM_CHECK(rig.Out()[1] == V(60 + (n & 7u)));
	}
	PSM_CHECK(table->GetStats().used == used);
}

// A large heap: a key is null until a shader asked for it, then resolved in the next tick.
PSM_TEST(feedback) {
	Rig rig;
	if (!rig.Init()) return;
	auto*      table = NewTable(0);
	const auto use   = Use(4000);
	for (uint32_t i = 0; i < 4000; i++) Tsharp(Guest(i * 32), 1 + i % 250);
	rig.Dispatch(*table, use, 0, 3000, 8);
	rig.Finish();
	for (uint32_t i = 0; i < 8; i++) PSM_CHECK(rig.Out()[i] == V(0));
	PSM_CHECK(g_made <= 4); // (the null textures)
	rig.Dispatch(*table, use, 0, 2999, 9);
	rig.Finish();
	PSM_CHECK(rig.Out()[0] == V(0)); // asked for now
	for (uint32_t i = 1; i < 9; i++) PSM_CHECK(rig.Out()[i] == V(1 + (2999 + i) % 250));
	rig.Dispatch(*table, use, 0, 2999, 9);
	rig.Finish();
	PSM_CHECK(rig.Out()[0] == V(1 + 2999 % 250));
	PSM_CHECK(table->GetStats().keys == 9 && table->GetStats().flagged == 9);
}

// At most `budget` new keys in a tick; a commit inside a lookup is survived.
PSM_TEST(budget_and_commit) {
	Rig rig;
	if (!rig.Init()) return;
	auto* table = NewTable(256, 4);
	for (uint32_t i = 0; i < 10; i++) Tsharp(Guest(i * 32), 100 + i);
	g_commit_at = g_made + 3; // an upload that commits in the middle of the keys
	for (uint32_t n = 0; n < 4; n++) {
		rig.Dispatch(*table, Use(10), 0, 0, 10);
		rig.Finish();
	}
	for (uint32_t i = 0; i < 10; i++) PSM_CHECK(rig.Out()[i] == V(100 + i));
}

// A full image array gives away the slots no key names any more, but not while the GPU may read them.
PSM_TEST(slots_are_reused) {
	Rig rig;
	if (!rig.Init()) return;
	auto* table = NewTable(256, 256, true, 0, 16); // 13 slots for textures
	for (uint32_t n = 0; n < 60; n++) {
		Tsharp(Guest(0), 1 + n);
		Tsharp(Guest(32), 200);
		rig.Dispatch(*table, Use(2), 0, 0, 2);
		rig.Finish();
		PSM_CHECK(rig.Out()[0] == V(1 + n) && rig.Out()[1] == V(200));
	}
	PSM_CHECK(table->GetStats().full == 0);
	for (uint32_t n = 0; n < 20; n++) { // more textures in flight than slots: null, never another one
		Tsharp(Guest(0), 100 + n);
		rig.Dispatch(*table, Use(2), n * 2, 0, 2);
	}
	rig.Finish();
	uint32_t right = 0;
	for (uint32_t n = 0; n < 20; n++) {
		right += rig.Out()[n * 2] == V(100 + n) ? 1 : 0;
		PSM_CHECK(rig.Out()[n * 2] == V(100 + n) || rig.Out()[n * 2] == V(0));
		PSM_CHECK(rig.Out()[n * 2 + 1] == V(200));
	}
	PSM_CHECK(right >= 10 && right < 20 && table->GetStats().full != 0);
	rig.Dispatch(*table, Use(2), 0, 0, 2);
	rig.Finish();
	PSM_CHECK(rig.Out()[0] == V(119));
}

PSM_TEST(runtime_images) {
	Rig rig;
	if (!rig.Init()) return;
	auto* table = NewTable(256);
	rig.images[0].runtime = true;
	IR::BindlessHeapUse use;
	use.runtime = true;
	uint32_t t[2][8];
	Tsharp(t[0], 33), Tsharp(t[1], 34);
	rig.Dispatch(*table, use, 0, 0, 1, 2, t[0]);
	rig.Finish();
	PSM_CHECK(rig.Out()[0] == V(0)); // requested
	for (uint32_t n = 0; n < 3; n++) {
		rig.Dispatch(*table, use, 0, 0, 1, 2, t[0]);
		rig.Dispatch(*table, use, 1, 0, 1, 2, t[1]);
		rig.Finish();
		PSM_CHECK(rig.Out()[0] == V(33));
		PSM_CHECK(rig.Out()[1] == V(n == 0 ? 0 : 34));
	}
	PSM_CHECK(table->GetStats().requests == 2);
	// A newer texture of the same T#.
	g_generation = 5;
	rig.Dispatch(*table, use, 0, 0, 1, 2, t[0]);
	rig.Finish();
	PSM_CHECK(rig.Out()[0] == V(38));
}

// Keys nothing samples any more are forgotten (no more texture lookups), and come back when sampled.
PSM_TEST(idle_keys) {
	for (const bool runtime: {false, true}) {
		Rig rig;
		if (!rig.Init()) return;
		auto*               table = NewTable(0, 256, true, 8);
		IR::BindlessHeapUse use   = Use(1000);
		use.runtime               = runtime;
		uint32_t t[2][8];
		for (uint32_t i = 0; i < 2; i++) Tsharp(t[i], 120 + i), Tsharp(Guest(i * 32), 120 + i);
		const auto sample = [&](uint32_t key, uint32_t ticks) {
			for (uint32_t n = 0; n < ticks; n++) {
				rig.Dispatch(*table, use, key, key, 1, runtime ? 2 : 0, t[key]);
				rig.Finish();
			}
		};
		sample(0, 3), sample(1, 3);
		PSM_CHECK(rig.Out()[0] == V(120) && rig.Out()[1] == V(121) && table->GetStats().keys == 2);
		sample(1, 40);
		PSM_CHECK(rig.Out()[1] == V(121));
		PSM_CHECK(table->GetStats().keys == 1 && table->GetStats().idle == 1);
		sample(0, 1);
		PSM_CHECK(rig.Out()[0] == V(0)); // asked for again
		sample(0, 2);
		PSM_CHECK(rig.Out()[0] == V(120) && table->GetStats().keys == 2);
		sample(1, 1);
		PSM_CHECK(rig.Out()[1] == V(121));
	}
}

// The same T#, another texture object (the surface was rewritten): looked up in every tick.
PSM_TEST(texture_replaced) {
	Rig rig;
	if (!rig.Init()) return;
	auto* table = NewTable(256);
	for (uint32_t i = 0; i < 2; i++) Tsharp(Guest(i * 32), 40 + i);
	rig.Dispatch(*table, Use(2), 0, 0, 2);
	rig.Finish();
	g_generation = 7;
	rig.Dispatch(*table, Use(2), 0, 0, 2);
	rig.Finish();
	PSM_CHECK(rig.Out()[0] == V(47) && rig.Out()[1] == V(48));
}

// A 3D image instruction: a 3D T#, and a 2D one (KYTY_BINDLESS_3D_AS_ARRAY).
PSM_TEST(volumes) {
	for (const bool as_array: {true, false}) {
		Rig rig;
		if (!rig.Init()) return;
		auto* table = NewTable(256, 256, as_array);
		rig.images[0].dimension = Dim::Dim3D;
		Tsharp(Guest(0), 61, Prospero::ImageType::kColor3D);
		Tsharp(Guest(32), 62);
		rig.Dispatch(*table, Use(2), 0, 0, 3, 1);
		rig.Finish();
		PSM_CHECK(rig.Out()[0] == V(61));
		PSM_CHECK(rig.Out()[1] == V(as_array ? 62 : 0));
		PSM_CHECK(rig.Out()[2] == V(0));
	}
}

// Two heaps of different views over one table, and a table of records with a pointer to the T#.
PSM_TEST(views_and_records) {
	Rig rig;
	if (!rig.Init()) return;
	auto* table = NewTable(256);
	Tsharp(Guest(0), 70), Tsharp(Guest(32), 71);
	rig.Dispatch(*table, Use(2), 0, 0, 2);
	rig.images[0].dimension = Dim::Dim2DArray;
	rig.Dispatch(*table, Use(2), 4, 0, 2, 3);
	rig.images[0].dimension = Dim::Dim2D;
	IR::BindlessHeapUse use = Use(0);
	use.base         = GuestBase + 0x1000;
	use.stride       = 64;
	use.size         = 64 * 3;
	use.table_offset = 16;
	use.record_pointer = 8;
	for (uint32_t i = 0; i < 2; i++) { // record 2: a null pointer
		const uint64_t at = 0x4000 + i * 0x100;
		Guest(0x1000 + i * 64)[2] = static_cast<uint32_t>(GuestBase + at);
		Tsharp(Guest(at + 16), 80 + i);
	}
	rig.Dispatch(*table, use, 8, 0, 4);
	rig.Finish();
	PSM_CHECK(rig.Out()[0] == V(70) && rig.Out()[1] == V(71));
	PSM_CHECK(rig.Out()[4] == V(70) && rig.Out()[5] == V(71));
	PSM_CHECK(rig.Out()[8] == V(80) && rig.Out()[9] == V(81) && rig.Out()[10] == V(0) && rig.Out()[11] == V(0));
	// The record is filled later.
	Guest(0x1000 + 2 * 64)[2] = static_cast<uint32_t>(GuestBase + 0x4000);
	rig.Dispatch(*table, use, 8, 0, 4);
	rig.Finish();
	PSM_CHECK(rig.Out()[10] == V(80));
}

// Textures the GPU writes are reported (for NoteSampled); a heap that cannot be placed reads null.
PSM_TEST(targets_and_full) {
	Rig rig;
	if (!rig.Init()) return;
	auto* table = NewTable(0);
	Tsharp(Guest(0), 90);
	Guest(0)[7] = 77;
	rig.Dispatch(*table, Use(1), 0, 0, 1);
	rig.Finish();
	rig.Dispatch(*table, Use(1), 0, 0, 1);
	rig.Finish();
	PSM_CHECK(rig.Out()[0] == V(90) && rig.targets.size() == 1);
	auto big = Use(0);
	big.size = uint64_t {32} << 18u; // more keys than the translation table has words left
	big.base = GuestBase + 32;
	rig.Dispatch(*table, big, 4, 0, 2);
	rig.Finish();
	PSM_CHECK(rig.Out()[4] == V(0) && table->GetStats().full == 1);
}

PSM_TEST_MAIN()
