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
#include <chrono>
#include <string>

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
// psm_dump.mm is not linked: no dumped frame (NPS5_PSM_BINDLESS_LOG's texture pictures stay off).
bool DumpBusy() {
	return false;
}
void QueueTextureDump(id<MTLTexture>, const char*) {}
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
// publish_in_flight: as psm_memory, a new texture joins the set at once but the set is committed later.
bool     g_lazy_residency = false, g_set_dirty = false, g_resident_first = false, g_publish_batch = true;
bool     g_copy_first = false; // NPS5_PSM_BINDLESS_RESIDENT_FIRST=3
// publish_in_flight heavy: the new textures are 1024x1024 (a reader that samples them a lot faults; one texel is absorbed).
bool     g_big = false;
// NPS5_PSM_BINDLESS_KEEP: the table's option, and the stand-ins of BIND_PLAN's generations.
int      g_keep = 0;
uint64_t g_plan_global = 1, g_surface_gen = 1;
uint32_t g_touches = 0;
uint32_t g_set_commits = 0;
// NPS5_PSM_BINDLESS_SAME_TICK: the table's option, and the stand-in of Memory::Version (a test bumps it with a write).
int      g_same_tick = 0;
uint64_t g_version   = 1;

id<MTLTexture> NewTexture(ViewUse::Dim dim, uint8_t value) {
	auto* d        = [MTLTextureDescriptor new];
	d.textureType  = dim == ViewUse::Dim::D3 ? MTLTextureType3D : dim == ViewUse::Dim::D2 ? MTLTextureType2D : MTLTextureType2DArray;
	d.pixelFormat  = MTLPixelFormatRGBA8Unorm;
	d.width        = d.height = g_lazy_residency && g_big ? 1024 : 1;
	// publish_in_flight: a private texture nothing has touched, as psm_texture makes them (a shared one the CPU wrote
	// is readable before its set is committed: no fault to show).
	d.storageMode  = g_lazy_residency ? MTLStorageModePrivate : MTLStorageModeShared;
	d.usage        = MTLTextureUsageShaderRead | (g_lazy_residency ? MTLTextureUsageRenderTarget : 0);
	auto texture   = [PsmTest::Device() newTextureWithDescriptor:d];
	if (!g_lazy_residency) {
		const uint8_t px[4] = {value, 0, 0, 255};
		[texture replaceRegion:dim == ViewUse::Dim::D3 ? MTLRegionMake3D(0, 0, 0, 1, 1, 1) : MTLRegionMake2D(0, 0, 1, 1)
		           mipmapLevel:0 slice:0 withBytes:px bytesPerRow:4 bytesPerImage:4];
	}
	[g_residency addAllocation:texture];
	if (g_lazy_residency) {
		g_set_dirty = true;
	} else {
		[g_residency commit];
	}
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
		        ref.surface            = &made;
		        ref.version            = made.generation + 1u;
		        ref.stable = ref.plannable = !ref.target;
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
	    .resident = [](id<MTLAllocation> a) { [g_residency addAllocation:a]; [g_residency commit]; },
	    .residency_dirty  = [] { return g_set_dirty; },
	    .commit_residency = [] {
		    [g_residency commit];
		    g_set_dirty = false;
		    g_set_commits++;
	    },
	    .plan_global = [] { return g_plan_global; },
	    .surface_gen = [](const void*) { return g_surface_gen; },
	    .touch =
	        [](void* surface) {
		        g_touches++;
		        const auto& made = *static_cast<Made*>(surface); // (a replaced texture: a new serial)
		        return made.generation == g_generation ? uint64_t {made.generation + 1u} : uint64_t {0};
	        },
	    .version = [](uint64_t, uint64_t) { return g_version; },
	    .bytes =
	        [](uint64_t address, uint64_t size) -> const void* {
		        if (address < GuestBase || address + size > GuestBase + g_guest.size()) return nullptr;
		        return g_guest.data() + (address - GuestBase);
	        }};
	BindlessTable::Options options;
	options.resident_first    = g_resident_first;
	options.publish_batch     = g_publish_batch;
	options.copy_first        = g_copy_first;
	options.keep              = g_keep;
	options.same_tick         = g_same_tick;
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
	std::vector<uint32_t>          last_srt; // of the last Dispatch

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
		g_lazy_residency = g_set_dirty = g_resident_first = g_big = g_copy_first = false;
		g_publish_batch  = true;
		g_set_commits = 0;
		g_same_tick = 0, g_version = 1;
		g_keep = 0, g_plan_global = 1, g_surface_gen = 1, g_touches = 0;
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
		last_srt = srt;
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

// NPS5_PSM_BINDLESS_KEEP=1: the same T#s in new ticks keep their words without a lookup while the rule holds (a touch
// each); a replaced texture, a moved generation, a GPU target and a changed T# are looked up. The shader reads the
// right texture every time.
PSM_TEST(keep_same_tsharps) {
	Rig rig;
	if (!rig.Init()) return;
	g_keep      = 1;
	auto* table = NewTable(256);
	for (uint32_t i = 0; i < 3; i++) Tsharp(Guest(i * 32), 40 + i);
	Guest(2 * 32)[7] = 77; // key 2: a GPU target, never kept
	rig.Dispatch(*table, Use(3), 0, 0, 3);
	rig.Finish();
	const auto first = table->GetStats().lookups;
	PSM_CHECK(first == 3);
	for (int tick = 0; tick < 4; tick++) { // four new ticks, nothing changed
		rig.Dispatch(*table, Use(3), 0, 0, 3);
		rig.Finish();
		PSM_CHECK(rig.Out()[0] == V(40) && rig.Out()[1] == V(41) && rig.Out()[2] == V(42));
	}
	auto s = table->GetStats();
	PSM_CHECK(s.kept == 8);               // keys 0 and 1, four ticks
	PSM_CHECK(s.lookups == first + 4);     // only the target
	PSM_CHECK(g_touches == 8);
	g_generation = 7; // every texture replaced: the touch says another serial
	rig.Dispatch(*table, Use(3), 0, 0, 3);
	rig.Finish();
	PSM_CHECK(rig.Out()[0] == V(47) && rig.Out()[1] == V(48) && rig.Out()[2] == V(49));
	PSM_CHECK(table->GetStats().kept == 8);
	g_surface_gen = 2; // a moved generation
	rig.Dispatch(*table, Use(3), 0, 0, 3);
	rig.Finish();
	PSM_CHECK(table->GetStats().kept == 8);
	rig.Dispatch(*table, Use(3), 0, 0, 3); // held again (recorded with the new generation)
	rig.Finish();
	PSM_CHECK(table->GetStats().kept == 10);
	g_plan_global = 0; // no plan may be used now (strict, unmaps pending)
	rig.Dispatch(*table, Use(3), 0, 0, 3);
	rig.Finish();
	PSM_CHECK(table->GetStats().kept == 10);
	g_plan_global = 5;
	Tsharp(Guest(0), 50); // a changed T#
	rig.Dispatch(*table, Use(3), 0, 0, 3);
	rig.Finish();
	PSM_CHECK(rig.Out()[0] == V(57) && rig.Out()[1] == V(48));
	PSM_CHECK(table->GetStats().keep_wrong == 0);
}

// =2: looked up all the same and compared, 0 wrong; =0 (the default) keeps nothing.
PSM_TEST(keep_shadow_and_off) {
	for (const int mode: {2, 0}) {
		Rig rig;
		if (!rig.Init()) return;
		g_keep      = mode;
		auto* table = NewTable(256);
		for (uint32_t i = 0; i < 2; i++) Tsharp(Guest(i * 32), 40 + i);
		for (int tick = 0; tick < 3; tick++) {
			rig.Dispatch(*table, Use(2), 0, 0, 2);
			rig.Finish();
			PSM_CHECK(rig.Out()[0] == V(40) && rig.Out()[1] == V(41));
		}
		const auto s = table->GetStats();
		PSM_CHECK(s.kept == 0 && s.keep_wrong == 0);
		PSM_CHECK(s.keep_checked == (mode == 2 ? 4u : 0u));
		PSM_CHECK(s.lookups == 6);
		PSM_CHECK(g_touches == (mode == 2 ? 4u : 0u));
	}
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

// A key that was pending when a tick was recorded gets its texture while that tick still waits behind other work: the
// tick reads the new word. The texture is new: in the residency set, but the set is committed with the next command
// buffer (as psm_memory does). Left alone that is a GPU address fault (the labels=auto fault, wolvperf13; completion
// labels record with an idle GPU); with resident_first the set is committed before the word is written: once per
// Prepare (mode 1, the default) or once per word (mode 2).
//
// The reader of tick 1 is the bindless kernel (it raises the keys' flags) and then a heavy kernel that reads the key's
// texture through the same translation word and image array 8 x 1M x 16 times (wolvperf13's p2.mm): a single texel is
// absorbed by the GPU, this many reads of a texture that was never resident are a page fault.
struct PublishResult {
	bool                 ran = false, held = false;
	NSError*             error = nil;
	BindlessTable::Stats stats;
	uint32_t             set_commits = 0;
	uint32_t             region_before = 0, region_after = 0, old_word = 0; // running: the key's region and old word
};
// running (wolvcp2): the reader is not waiting behind other work but already running when tick 2 names the keys: its own
// first kernel (the busy one) has finished, the heavy reads follow in the same command buffer. A residency commit does
// not reach it (Wolverine wcprun_b3: the first keys of the level's heap named while tick 47745 ran, fault in its next
// pass); mode 3 writes the words into a copy of the region and the running reader keeps the pending word.
static PublishResult PublishInFlight(int mode, uint32_t keys, bool running = false) {
	PublishResult r;
	Rig           rig;
	if (!rig.Init()) return r;
	g_resident_first = mode != 0;
	g_publish_batch  = mode == 1 || mode == 3;
	g_copy_first     = mode == 3;
	auto*      table = NewTable(0);
	const auto use   = Use(64);
	for (uint32_t i = 0; i < 64; i++) Tsharp(Guest(i * 32), 1 + i);
	static id<MTLComputePipelineState> busy = nil, heavy = nil;
	if (busy == nil) {
		NSError*       error   = nil;
		id<MTLLibrary> library = [PsmTest::Device()
		    newLibraryWithSource:
		        @"#include <metal_stdlib>\nusing namespace metal;\n"
		        @"kernel void busy(device float* out [[buffer(0)]], uint t [[thread_position_in_grid]]) {\n"
		        @"  float s = 0; for (uint i = 0; i < 3000; i++) s += sin(float(i + t)); out[t & 1023] = s; }\n"
		        @"struct T { texture2d<float> t; };\n"
		        @"kernel void heavy(device float* out [[buffer(0)]], constant uint* p [[buffer(1)]],\n"
		        @"                  device const T* images [[buffer(6)]], device const uint* xl [[buffer(10)]],\n"
		        @"                  uint t [[thread_position_in_grid]]) {\n"
		        @"  const uint w = xl[p[0]]; const uint slot = w == 0xffffffffu ? 0u : (w & 0x3fffffffu);\n"
		        @"  const uint wd = images[slot].t.get_width(), ht = images[slot].t.get_height(); float s = 0;\n"
		        @"  for (uint i = 0; i < 16; i++) s += images[slot].t.read(uint2((t + i * 7) % wd, ((t >> 10) + i) % ht)).x;\n"
		        @"  out[t & 4095] = s; }\n"
		                 options:nil
		                   error:&error];
		if (library == nil) std::printf("%s\n", error.localizedDescription.UTF8String);
		busy  = [PsmTest::Device() newComputePipelineStateWithFunction:[library newFunctionWithName:@"busy"] error:&error];
		heavy = [PsmTest::Device() newComputePipelineStateWithFunction:[library newFunctionWithName:@"heavy"] error:&error];
		PSM_CHECK(busy != nil && heavy != nil);
		if (busy == nil || heavy == nil) return r;
	}
	// Tick 1, first buffer: the keys are pending (the null texture); the GPU raises their flags.
	rig.Dispatch(*table, use, 0, 7, keys);
	[rig.encoder endEncoding];
	[rig.cb commit];
	[rig.cb waitUntilCompleted];
	PSM_CHECK(rig.cb.error == nil && rig.Out()[0] == V(0));
	rig.cb = nil, rig.encoder = nil;
	// Work that keeps the queue busy for a while. It writes the buffer the reader binds (tracked): Metal runs the reader
	// after it, not beside it. (running: the same work is the reader's own first encoder.)
	auto*      marker = static_cast<volatile uint32_t*>(rig.Out()) + (1000000u / 4u);
	*marker           = 0;
	id<MTLCommandBuffer> hold = [rig.queue commandBuffer];
	if (!running) {
		id<MTLComputeCommandEncoder> e = [hold computeCommandEncoder];
		[e setComputePipelineState:busy];
		[e setBuffer:rig.data offset:524288 atIndex:0];
		for (int k = 0; k < 6; k++) [e dispatchThreads:MTLSizeMake(1 << 22, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
		[e endEncoding];
	}
	[hold commit];
	// Still tick 1 (its flags were polled already: the keys stay pending): the reader, committed behind the busy work.
	auto* desc         = [MTLCommandBufferDescriptor new];
	desc.errorOptions  = MTLCommandBufferErrorOptionEncoderExecutionStatus;
	rig.cb             = [rig.queue commandBufferWithDescriptor:desc];
	if (running) {
		id<MTLComputeCommandEncoder> e = [rig.cb computeCommandEncoder];
		[e setComputePipelineState:busy];
		[e setBuffer:rig.data offset:524288 atIndex:0];
		for (int k = 0; k < 3; k++) [e dispatchThreads:MTLSizeMake(1 << 22, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
		[e endEncoding];
		id<MTLBlitCommandEncoder> b = [rig.cb blitCommandEncoder]; // the marker: the busy part is done, the reads follow
		[b fillBuffer:rig.data range:NSMakeRange(1000000u, 4) value:1];
		[b endEncoding];
	}
	rig.encoder        = [rig.cb computeCommandEncoder];
	[rig.encoder setComputePipelineState:rig.pipeline];
	rig.Dispatch(*table, use, 0, 7, keys);
	PSM_CHECK(table->GetStats().keys == 0);
	const uint32_t word = rig.last_srt[use.mapping_offset] + 7u; // the key's translation word
	r.region_before     = rig.last_srt[use.mapping_offset];
	[rig.encoder setComputePipelineState:heavy];
	[rig.encoder setBuffer:rig.data offset:524288 atIndex:0];
	[rig.encoder setBytes:&word length:4 atIndex:1];
	for (int k = 0; k < (running ? 24 : 8); k++) {
		[rig.encoder dispatchThreads:MTLSizeMake(1 << 20, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
		if (running) { // (running: busy work between the reads, so reads follow the naming)
			[rig.encoder setComputePipelineState:busy];
			[rig.encoder dispatchThreads:MTLSizeMake(1 << 21, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
			[rig.encoder setComputePipelineState:heavy];
		}
	}
	id<MTLCommandBuffer> reader = rig.cb;
	[rig.encoder endEncoding];
	[reader commit];
	rig.cb = nil, rig.encoder = nil;
	if (running) { // until the reader runs (its busy part ended), at most 2 s
		const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
		while (*marker == 0 && std::chrono::steady_clock::now() < until) {
		}
		if (*marker == 0) std::printf("publish_running: the reader did not start within 2 s\n");
	}
	// Tick 2 is recorded with tick 1 in flight: the flags are taken, the textures are made (not resident yet) and named.
	g_lazy_residency = true;
	g_big            = true;
	g_set_commits    = 0;
	g_tick           = 2;
	rig.Dispatch(*table, use, 1, 7, keys);
	r.held        = running ? *marker != 0 && reader.status != MTLCommandBufferStatusCompleted
	                        : hold.status != MTLCommandBufferStatusCompleted && reader.status != MTLCommandBufferStatusCompleted;
	r.stats       = table->GetStats();
	r.region_after = rig.last_srt[use.mapping_offset];
	r.old_word     = static_cast<const uint32_t*>(table->TranslationForTests())[r.region_before + 7u];
	r.set_commits = g_set_commits;
	// The GPU gets to the reader while tick 2 is still being recorded: before tick 2's own residency commit.
	if (!running) [hold waitUntilCompleted];
	[reader waitUntilCompleted];
	if (g_set_dirty) { // the commit of tick 2 (psm_device Commit: Memory::CommitResidency)
		[g_residency commit];
		g_set_dirty = false;
	}
	[rig.encoder endEncoding];
	[rig.cb commit];
	[rig.cb waitUntilCompleted];
	r.error = reader.error;
	r.ran   = true;
	rig.cb = nil, rig.encoder = nil;
	g_lazy_residency = g_big = g_copy_first = false;
	return r;
}

// The default: the four new textures of one Prepare are made resident with one commit, then named; the reader is fine.
PSM_TEST(publish_in_flight_resident_first) {
	const auto r = PublishInFlight(1, 4);
	if (!r.ran) return;
	PSM_CHECK(r.stats.keys == 4 && r.stats.publish_commits == 1 && r.stats.publish_batched == 4 && r.stats.publish_hazards == 0);
	PSM_CHECK(r.set_commits == 1);
	PSM_CHECK(r.error == nil);
	if (r.error != nil) std::printf("%s\n", r.error.localizedDescription.UTF8String);
	if (!r.held) std::printf("publish_in_flight: the reader had run before the keys were named (no in-flight read this time)\n");
}

// Mode 2 (wolvperf13's first version): one commit per word; fine too.
PSM_TEST(publish_in_flight_per_word) {
	const auto r = PublishInFlight(2, 4);
	if (!r.ran) return;
	PSM_CHECK(r.stats.keys == 4 && r.stats.publish_commits == 4 && r.stats.publish_batched == 0 && r.stats.publish_hazards == 0);
	PSM_CHECK(r.set_commits == 4);
	PSM_CHECK(r.error == nil);
	if (r.error != nil) std::printf("%s\n", r.error.localizedDescription.UTF8String);
}

// Off (NPS5_PSM_BINDLESS_RESIDENT_FIRST=0): the publications are counted and left; the reader of the in-flight tick
// samples a texture that was never resident: the GPU faults (the repro of the title's fault).
PSM_TEST(publish_in_flight_off_faults) {
	const auto r = PublishInFlight(0, 4);
	if (!r.ran) return;
	PSM_CHECK(r.stats.keys == 4 && r.stats.publish_hazards == 4 && r.stats.publish_commits == 0);
	PSM_CHECK(r.set_commits == 0);
	std::printf("publish_in_flight off: reader %s%s\n", r.error != nil ? r.error.localizedDescription.UTF8String : "completed",
	            r.held ? "" : " (it had run before the keys were named)");
	if (r.held) PSM_CHECK(r.error != nil);
}

// wolvcp2: the reader is already running when the keys are named. Mode 3: the words go into a copy of the region (one
// copy, the commit once); the running reader keeps reading the pending word of the old region and completes.
PSM_TEST(publish_running_copy_first) {
	const auto r = PublishInFlight(3, 4, true);
	if (!r.ran) return;
	PSM_CHECK(r.stats.keys == 4 && r.stats.publish_commits == 1 && r.stats.publish_batched == 4 && r.stats.publish_copies == 1);
	PSM_CHECK(r.region_after != r.region_before && r.old_word == IR::BindlessPending);
	PSM_CHECK(r.error == nil);
	if (r.error != nil) std::printf("%s\n", r.error.localizedDescription.UTF8String);
	if (!r.held) std::printf("publish_running: the reader had finished before the keys were named (no running read this time)\n");
}

// The same with mode 1 (in place after one commit): the running reader may see the new word under its old residency.
// Reported, not required: whether it faults depends on how far the reader got (the repro of wcprun_b3).
PSM_TEST(publish_running_resident_first) {
	const auto r = PublishInFlight(1, 4, true);
	if (!r.ran) return;
	PSM_CHECK(r.stats.keys == 4 && r.stats.publish_commits == 1 && r.stats.publish_copies == 0);
	PSM_CHECK(r.region_after == r.region_before && r.old_word != IR::BindlessPending); // in place
	std::printf("publish_running mode 1: reader %s%s\n", r.error != nil ? r.error.localizedDescription.UTF8String : "completed",
	            r.held ? "" : " (it had finished before the keys were named)");
}

// Mode 3 with nothing running (the waiting-reader case of mode 1): still one commit, words in a copy, no fault.
PSM_TEST(publish_in_flight_copy_first) {
	const auto r = PublishInFlight(3, 4);
	if (!r.ran) return;
	PSM_CHECK(r.stats.keys == 4 && r.stats.publish_commits == 1 && r.stats.publish_copies == 1 && r.stats.publish_hazards == 0);
	PSM_CHECK(r.error == nil);
}

PSM_TEST(bindless_null_log_word_and_reasons) {
	PSM_CHECK(BindlessNullLogOn("1"));
	PSM_CHECK(!BindlessNullLogOn(nullptr));
	PSM_CHECK(!BindlessNullLogOn(""));
	PSM_CHECK(!BindlessNullLogOn("0"));
	PSM_CHECK(!BindlessNullLogOn("11"));
	PSM_CHECK(std::string(BindlessNullReasonName(BindlessNullReason::NullDescriptor)) == "null-descriptor");
	PSM_CHECK(std::string(BindlessNullReasonName(BindlessNullReason::OneD)) == "1d-heap");
	PSM_CHECK(std::string(BindlessNullReasonName(BindlessNullReason::Numeric)) == "numeric-class");
	PSM_CHECK(std::string(BindlessNullReasonName(BindlessNullReason::Type)) == "image-type");
	PSM_CHECK(std::string(BindlessNullReasonName(BindlessNullReason::NoTexture)) == "no-texture");
}

PSM_TEST(bindless_log_word_and_swizzle_letters) {
	PSM_CHECK(BindlessLogOn("1"));
	PSM_CHECK(!BindlessLogOn(nullptr));
	PSM_CHECK(!BindlessLogOn("0"));
	PSM_CHECK(!BindlessLogOn("2"));
	PSM_CHECK(SwizzleLetter(MTLTextureSwizzleZero) == '0');
	PSM_CHECK(SwizzleLetter(MTLTextureSwizzleOne) == '1');
	PSM_CHECK(SwizzleLetter(MTLTextureSwizzleRed) == 'r');
	PSM_CHECK(SwizzleLetter(MTLTextureSwizzleGreen) == 'g');
	PSM_CHECK(SwizzleLetter(MTLTextureSwizzleBlue) == 'b');
	PSM_CHECK(SwizzleLetter(MTLTextureSwizzleAlpha) == 'a');
	PSM_CHECK(SwizzleLetter(9) == '?');
}

// NPS5_PSM_BINDLESS_SAME_TICK: T#s that change between two dispatches of one tick (the span's version moves with each
// write) are seen as without the word; dispatches of a tick with nothing written leave the heap's update out.
PSM_TEST(same_tick_sees_writes_and_skips_the_rest) {
	Rig rig;
	if (!rig.Init()) return;
	g_same_tick = 1;
	auto* table = NewTable(256);
	for (uint32_t i = 0; i < 4; i++) Tsharp(Guest(i * 32), 20 + i);
	for (uint32_t n = 0; n < 6; n++) {
		Tsharp(Guest(1 * 32), 50 + n);
		if (n == 3) Tsharp(Guest(2 * 32), 0);
		if (n == 5) Tsharp(Guest(2 * 32), 90);
		g_version++; // (the watch saw the store)
		rig.Dispatch(*table, Use(4), n * 4, 0, 4);
		rig.Dispatch(*table, Use(4), 32 + n * 4, 0, 4); // nothing written: left out
	}
	rig.Finish();
	for (uint32_t n = 0; n < 6; n++) {
		for (uint32_t at: {n * 4, 32 + n * 4}) {
			PSM_CHECK(rig.Out()[at + 0] == V(20));
			PSM_CHECK(rig.Out()[at + 1] == V(50 + n));
			PSM_CHECK(rig.Out()[at + 2] == V(n < 3 ? 22 : n < 5 ? 0 : 90));
			PSM_CHECK(rig.Out()[at + 3] == V(23));
		}
	}
	const auto s = table->GetStats();
	PSM_CHECK(s.versions == 5 && s.updates == 12 && s.same_tick_skips == 6);
}

// The skip is real (a store the version does not show stays unseen in that tick) and ends with the tick.
PSM_TEST(same_tick_skip_ends_with_the_tick) {
	Rig rig;
	if (!rig.Init()) return;
	g_same_tick = 1;
	auto* table = NewTable(256);
	for (uint32_t i = 0; i < 4; i++) Tsharp(Guest(i * 32), 20 + i);
	rig.Dispatch(*table, Use(4), 0, 0, 4);
	Tsharp(Guest(1 * 32), 70); // no version change
	rig.Dispatch(*table, Use(4), 4, 0, 4);
	rig.Finish();
	PSM_CHECK(rig.Out()[1] == V(21) && rig.Out()[5] == V(21));
	PSM_CHECK(table->GetStats().same_tick_skips == 1);
	rig.Dispatch(*table, Use(4), 8, 0, 4); // a new tick: read again
	rig.Finish();
	PSM_CHECK(rig.Out()[9] == V(70));
	// Without the word the same sequence reads the store at once.
	Rig off;
	if (!off.Init()) return;
	auto* plain = NewTable(256);
	for (uint32_t i = 0; i < 4; i++) Tsharp(Guest(i * 32), 20 + i);
	off.Dispatch(*plain, Use(4), 0, 0, 4);
	Tsharp(Guest(1 * 32), 70);
	off.Dispatch(*plain, Use(4), 4, 0, 4);
	off.Finish();
	PSM_CHECK(off.Out()[5] == V(70) && plain->GetStats().same_tick_skips == 0);
}

// A heap with keys still pending (budget) is not left out; nor is one whose key set changed.
PSM_TEST(same_tick_pending_keys_are_not_skipped) {
	Rig rig;
	if (!rig.Init()) return;
	g_same_tick = 1;
	auto* table = NewTable(256, 2); // two first lookups a tick
	for (uint32_t i = 0; i < 4; i++) Tsharp(Guest(i * 32), 20 + i);
	rig.Dispatch(*table, Use(4), 0, 0, 4);
	rig.Dispatch(*table, Use(4), 4, 0, 4);
	rig.Finish();
	PSM_CHECK(table->GetStats().same_tick_skips == 0);
	rig.Dispatch(*table, Use(4), 8, 0, 4); // the last two resolved now
	rig.Dispatch(*table, Use(4), 12, 0, 4); // all resolved: left out
	rig.Finish();
	for (uint32_t i = 0; i < 4; i++) PSM_CHECK(rig.Out()[12 + i] == V(20 + i));
	PSM_CHECK(table->GetStats().same_tick_skips == 1);
}

// The targets of a heap come from its kept list, the same as the walk over its keys, also when a key's target changes.
PSM_TEST(same_tick_targets_list) {
	for (int on: {0, 1, 2}) {
		Rig rig;
		if (!rig.Init()) return;
		g_same_tick = on;
		auto* table = NewTable(256);
		for (uint32_t i = 0; i < 4; i++) Tsharp(Guest(i * 32), 30 + i);
		Guest(2 * 32)[7] = 77;
		rig.Dispatch(*table, Use(4), 0, 0, 4);
		rig.Finish();
		rig.Dispatch(*table, Use(4), 0, 0, 4);
		PSM_CHECK(rig.targets.size() == 1);
		rig.Dispatch(*table, Use(4), 0, 0, 4); // (skipped when on: the same list)
		PSM_CHECK(rig.targets.size() == 1);
		rig.Finish();
		Guest(2 * 32)[7] = 0; // no target any more
		Guest(3 * 32)[7] = 77; // a new one
		g_version++;
		rig.Dispatch(*table, Use(4), 0, 0, 4);
		rig.Finish();
		PSM_CHECK(rig.targets.size() == 1);
		const auto want = g_textures[{33u, static_cast<uint32_t>(ViewUse::Dim::D2)}].texture;
		PSM_CHECK(rig.targets.size() == 1 && rig.targets[0] == want);
	}
}

// =2: the bytes themselves decide. A store the version does not show is seen at once, and so is a store back to the old
// words; unchanged bytes leave the update out, the same skips as =1 where the version is right.
PSM_TEST(same_tick_bytes_mode) {
	Rig rig;
	if (!rig.Init()) return;
	g_same_tick = 2;
	auto* table = NewTable(256);
	for (uint32_t i = 0; i < 4; i++) Tsharp(Guest(i * 32), 20 + i);
	rig.Dispatch(*table, Use(4), 0, 0, 4);
	rig.Dispatch(*table, Use(4), 4, 0, 4); // unchanged: left out
	Tsharp(Guest(1 * 32), 70);             // no version change: seen all the same
	rig.Dispatch(*table, Use(4), 8, 0, 4);
	Tsharp(Guest(1 * 32), 21);             // back to the old words
	rig.Dispatch(*table, Use(4), 12, 0, 4);
	rig.Dispatch(*table, Use(4), 16, 0, 4); // unchanged: left out
	rig.Finish();
	PSM_CHECK(rig.Out()[1] == V(21) && rig.Out()[5] == V(21) && rig.Out()[9] == V(70) && rig.Out()[13] == V(21) &&
	          rig.Out()[17] == V(21));
	for (uint32_t d = 0; d < 5; d++) {
		PSM_CHECK(rig.Out()[d * 4] == V(20) && rig.Out()[d * 4 + 2] == V(22) && rig.Out()[d * 4 + 3] == V(23));
	}
	PSM_CHECK(table->GetStats().same_tick_skips == 2 && table->GetStats().updates == 5);
	// The same sequence as tsharp_changes_between_dispatches, with no version help: the same words as without the word.
	Rig two;
	if (!two.Init()) return;
	g_same_tick = 2;
	auto* t2 = NewTable(256);
	for (uint32_t i = 0; i < 4; i++) Tsharp(Guest(i * 32), 20 + i);
	for (uint32_t n = 0; n < 6; n++) {
		Tsharp(Guest(1 * 32), 50 + n);
		if (n == 3) Tsharp(Guest(2 * 32), 0);
		if (n == 5) Tsharp(Guest(2 * 32), 90);
		two.Dispatch(*t2, Use(4), n * 4, 0, 4);
		two.Dispatch(*t2, Use(4), 32 + n * 4, 0, 4);
	}
	two.Finish();
	for (uint32_t n = 0; n < 6; n++) {
		for (uint32_t at: {n * 4, 32 + n * 4}) {
			PSM_CHECK(two.Out()[at + 1] == V(50 + n));
			PSM_CHECK(two.Out()[at + 2] == V(n < 3 ? 22 : n < 5 ? 0 : 90));
		}
	}
	PSM_CHECK(t2->GetStats().versions == 5 && t2->GetStats().same_tick_skips == 6);
}

PSM_TEST(same_tick_word) {
	using namespace Libs::Graphics::Psm::BindlessSameTick;
	PSM_CHECK(Enabled("1") && Enabled("2") && !Enabled(nullptr) && !Enabled("0") && !Enabled("3"));
	PSM_CHECK(ParseMode("2") == 2 && ParseMode("1") == 1 && ParseMode("x") == 0);
}

PSM_TEST_MAIN()
