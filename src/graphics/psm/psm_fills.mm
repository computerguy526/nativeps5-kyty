// psm: the title profile's stand-in fills (psm_fills.h).

#include "graphics/psm/psm_fills.h"

#include "graphics/host_gpu/renderer/metaReadState.h"
#include "graphics/psm/psm.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_gistandin.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_sync.h"
#include "graphics/psm/psm_target.h"
#include "graphics/shader/shaderBindings.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace Libs::Graphics::Psm::Fills {

namespace {

namespace IR   = ShaderRecompiler::IR;
namespace Meta = MetaReadState;

Stats g_stats; // recording thread

bool IsSet(const char* name) {
	const char* text = std::getenv(name);
	return text != nullptr && text[0] != '\0';
}

// "[psm] KYTY_CS_INPUT_FILL: 7 entries kept of 7 items": a typo in a profile row must not pass
// unseen.
template <typename Parse>
void Report(const char* name, size_t cap, Parse&& parse) {
	if (IsSet(name)) {
		const auto report = Meta::ReportList(std::getenv(name), cap, parse);
		PSM_LOG("%s", Meta::FormatListReport(name, report, cap).c_str());
	}
}

std::vector<Meta::InputZeroEntry>& Zeros() {
	static std::vector<Meta::InputZeroEntry> list = [] {
		Report("KYTY_CS_INPUT_ZERO", 8, Meta::ParseInputZero);
		return Meta::ParseInputZero(std::getenv("KYTY_CS_INPUT_ZERO"));
	}();
	return list;
}

std::vector<Meta::InputFillEntry>& InputFills() {
	static std::vector<Meta::InputFillEntry> list = [] {
		Report("KYTY_CS_INPUT_FILL", 16, Meta::ParseInputFill);
		return Meta::ParseInputFill(std::getenv("KYTY_CS_INPUT_FILL"));
	}();
	return list;
}

// KYTY_PS_INPUT_STANDIN: the item syntax of KYTY_CS_INPUT_FILL, up to 32 items.
std::vector<Meta::InputFillEntry>& StandIns() {
	static std::vector<Meta::InputFillEntry> list = [] {
		Report("KYTY_PS_INPUT_STANDIN", 32, Meta::ParseInputFill);
		std::vector<Meta::InputFillEntry> out;
		const char*                       text = std::getenv("KYTY_PS_INPUT_STANDIN");
		std::string_view                  rest(text != nullptr ? text : "");
		while (!rest.empty() && out.size() < 32) {
			const auto comma = rest.find(',');
			const auto one   = Meta::ParseInputFill(std::string(rest.substr(0, comma)).c_str());
			out.insert(out.end(), one.begin(), one.end());
			rest = comma == std::string_view::npos ? std::string_view {} : rest.substr(comma + 1u);
		}
		return out;
	}();
	return list;
}

// KYTY_PS_INPUT_STANDIN_ONLY: 0 = every listed binding; a text that is no hex address = none.
uint64_t StandInOnly() {
	static const uint64_t only = [] {
		const char* text = std::getenv("KYTY_PS_INPUT_STANDIN_ONLY");
		if (text == nullptr || text[0] == '\0') {
			return uint64_t {0};
		}
		uint64_t value = 0;
		if (!Meta::ParseHex(text, 16, value) || value == 0) {
			PSM_LOG("KYTY_PS_INPUT_STANDIN_ONLY=%s is no hex address: nothing is replaced", text);
			return UINT64_MAX;
		}
		return value;
	}();
	return only;
}

const Meta::UnlessWrittenSetup& UnlessWritten() {
	static const auto setup =
	    Meta::ParseUnlessWritten(std::getenv("KYTY_CS_INPUT_FILL_UNLESS_WRITTEN"),
	                             std::getenv("KYTY_CS_INPUT_FILL_UNLESS_WRITTEN_BY"));
	return setup;
}

Meta::CsWriteMarks& Writes() {
	static Meta::CsWriteMarks marks;
	return marks;
}

uint64_t Frame() {
	return GetCounters().presents.load(std::memory_order_relaxed);
}

ShaderTextureResource Texture(const IR::DescriptorValue& value) {
	ShaderTextureResource t {};
	std::memcpy(t.fields, value.dwords.data(),
	            std::min<size_t>(sizeof(t.fields), value.dword_count * sizeof(uint32_t)));
	return t;
}

// Whether a program the game runs itself wrote the image lately: its result stays.
template <typename Entry>
bool Yields(Entry& entry, const char* what, uint64_t address, uint64_t frame) {
	const auto& setup = UnlessWritten();
	if (!setup.Enabled()) {
		return false;
	}
	static const uint32_t hold =
	    Meta::ParseHoldFrames(std::getenv("KYTY_CS_INPUT_FILL_UNLESS_WRITTEN_HOLD"));
	const auto writer = Meta::FillYieldsTo(setup, Writes(), false, entry.hash, address, frame);
	const bool yield  = Meta::FillHoldYield(writer, frame, hold, entry.last_yield);
	if (yield != entry.yielding && entry.flips++ < 64u) {
		PSM_LOG("%s cs %016" PRIx64 " t%u 0x%" PRIx64 " %s%016" PRIx64 " frame %" PRIu64, what,
		        entry.hash, entry.slot, address, yield ? "yields to cs " : "acts again ", writer,
		        frame);
	}
	entry.yielding = yield;
	g_stats.yields += yield ? 1 : 0;
	return yield;
}

// A texture of one value, at least width x height: the source of the fills' copies. A copy needs
// no usage the destination does not have already (a ShaderWrite would turn its compression off) and
// works for every format.
id<MTLTexture> Tile(MTLPixelFormat format, NSUInteger width, NSUInteger height,
                    const uint32_t words[4]) {
	struct Entry {
		MTLPixelFormat format = MTLPixelFormatInvalid;
		uint32_t       words[4] {};
		id<MTLTexture> texture = nil;
	};
	static std::vector<Entry> tiles;
	Entry*                    entry = nullptr;
	for (auto& t: tiles) {
		if (t.format == format && std::equal(words, words + 4, t.words)) {
			entry = &t;
		}
	}
	if (entry == nullptr) {
		if (tiles.size() >= 32) {
			Unsupported("input fill: more than 32 formats and values");
			return nil;
		}
		entry         = &tiles.emplace_back();
		entry->format = format;
		std::copy_n(words, 4, entry->words);
	}
	if (entry->texture != nil && entry->texture.width >= width && entry->texture.height >= height) {
		return entry->texture;
	}
	if (entry->texture != nil) {
		width  = std::max(width, entry->texture.width);
		height = std::max(height, entry->texture.height);
		Sync::DeferOperation([old = entry->texture]() mutable { old = nil; });
	}
	auto* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
	                                                             width:width
	                                                            height:height
	                                                         mipmapped:NO];
	d.storageMode        = MTLStorageModePrivate;
	d.usage              = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
	entry->texture       = [Device() newTextureWithDescriptor:d];
	entry->texture.label = @"psm input fill";
	if (entry->texture == nil || !ClearToWords(entry->texture, words)) {
		entry->texture = nil;
		Unsupported("input fill: a format that cannot be cleared");
	}
	return entry->texture;
}

// Clears layers (a volume: depth slices) of the image to the words, every level.
bool ClearImage(id<MTLTexture> image, const Meta::InputFillEntry& entry, Meta::InputFillSpan& span) {
	const bool volume = image.textureType == MTLTextureType3D;
	const auto total  = static_cast<uint32_t>(volume ? image.depth : image.arrayLength);
	span              = Meta::InputFillLayers(entry, total);
	if (span.count == 0) {
		return false;
	}
	NoteSampled(image); // a fast clear that is still pending comes first
	auto tile = Tile(image.pixelFormat, image.width, image.height, entry.words);
	if (tile == nil) {
		return false;
	}
	auto blit = BlitEncoder();
	for (NSUInteger level = 0; level < image.mipmapLevelCount; level++) {
		const auto size  = MTLSizeMake(std::max<NSUInteger>(image.width >> level, 1),
		                               std::max<NSUInteger>(image.height >> level, 1), 1);
		const auto shift = volume ? level : 0;
		const auto end   = std::max<NSUInteger>(total >> shift, 1);
		const auto from  = std::min<NSUInteger>(span.base >> shift, end - 1);
		const auto to    = std::clamp<NSUInteger>((span.base + span.count) >> shift, from + 1, end);
		for (NSUInteger slice = from; slice < to; slice++) {
			[blit copyFromTexture:tile
			          sourceSlice:0
			          sourceLevel:0
			         sourceOrigin:MTLOriginMake(0, 0, 0)
			           sourceSize:size
			            toTexture:image
			     destinationSlice:volume ? 0 : slice
			     destinationLevel:level
			    destinationOrigin:MTLOriginMake(0, 0, volume ? slice : 0)];
		}
	}
	return true;
}

void FillInput(const IR::CompiledShaderInfo& info, const IR::ResourceSnapshot& resources,
               const Meta::InputFillEntry& entry, uint64_t address, uint64_t& count,
               const char* what) {
	const auto&         resource = info.info.images[entry.slot];
	const auto          image    = AcquireForFill(resources.images[entry.slot].dwords.data(),
	                                              ViewUseOf(resource));
	Meta::InputFillSpan span;
	const bool          filled = image != nil && ClearImage(image, entry, span);
	(filled ? g_stats.fills : g_stats.refused)++;
	if (count++ % 4096u == 0) {
		PSM_LOG("%s cs %016" PRIx64 " t%u 0x%" PRIx64 " pf %lu %lux%lu layers %u+%u words %08x %08x "
		        "%08x %08x %s frame %" PRIu64 " #%" PRIu64,
		        what, entry.hash, entry.slot, address,
		        static_cast<unsigned long>(image.pixelFormat),
		        static_cast<unsigned long>(image.width), static_cast<unsigned long>(image.height),
		        span.base, span.count, entry.words[0], entry.words[1], entry.words[2],
		        entry.words[3], filled ? "filled" : "refused", Frame(), count);
	}
}

} // namespace

bool DispatchActive() {
	static const bool active =
	    !Zeros().empty() || !InputFills().empty() || UnlessWritten().Enabled();
	return active;
}

bool PrefillActive() {
	static const bool active = [] {
		const auto& list = Meta::PrefillRequest();
		if (list.Active() || list.rejected != 0) {
			PSM_LOG("KYTY_CS_PREFILL: %zu bindings, %u items rejected", list.entries.size(),
			        list.rejected);
		}
		return list.Active();
	}();
	return active;
}

bool StandInActive() {
	static const bool active = !StandIns().empty();
	return active;
}

void BeforeDispatch(const IR::CompiledShaderInfo& info, const IR::ResourceSnapshot& resources,
                    bool indirect) {
	const auto hash   = info.shader_hash;
	const auto images = info.info.images.size();
	const auto bound  = resources.images.size();
	const auto frame  = Frame();
	const auto written = [&](uint32_t slot) { return slot < images && info.info.images[slot].written; };
	if (!indirect) {
		for (auto& zero: Zeros()) {
			if (!Meta::InputZeroApplies(zero, hash, images, bound, written(zero.slot))) {
				continue;
			}
			const auto t = Texture(resources.images[zero.slot]);
			if (t.IsNull() || Yields(zero, "input-zero", t.Base40(), frame)) {
				continue;
			}
			Meta::InputFillEntry entry;
			entry.hash = zero.hash;
			entry.slot = zero.slot;
			FillInput(info, resources, entry, t.Base40(), zero.count, "input-zero");
		}
	}
	static const auto standin = GiStandin::Parse(std::getenv("KYTY_GI_STANDIN"), std::getenv("KYTY_GI_STANDIN_TARGETS"),
	                                             std::getenv("KYTY_GI_STANDIN_NOSIGNAL"),
	                                             std::getenv("KYTY_GI_STANDIN_NOSIGNAL_CS"));
	bool bare = false; // a level without a light probe
	if (standin.On()) {
		static GiStandin::Level level;
		static bool             was = false;
		uint64_t                texels = UINT64_MAX;
		if (hash == standin.source && standin.slot < bound) {
			const auto t = Texture(resources.images[standin.slot]);
			texels       = t.IsNull() ? 1 : (t.Width5() + uint64_t {1}) * (t.Height5() + uint64_t {1});
		}
		level.Note(standin, hash, frame, texels);
		bare = level.WithoutProbe(standin, frame);
		if (bare != was) {
			was = bare;
			PSM_LOG("gi stand-in: %s (frame %" PRIu64 ")",
			        bare ? "a level without a light probe, its own fill" : "the fill of the other levels", frame);
		}
	}
	for (auto& fill: InputFills()) {
		if (!Meta::InputFillApplies(fill, hash, images, bound, written(fill.slot), false)) {
			continue;
		}
		const auto t = Texture(resources.images[fill.slot]);
		if (t.IsNull() || Yields(fill, "input-fill", t.Base40(), frame)) {
			continue;
		}
		if (bare && standin.IsTarget(hash, fill.slot)) {
			auto own                              = fill;
			std::tie(own.words[0], own.words[1]) = GiStandin::Words(standin);
			FillInput(info, resources, own, t.Base40(), fill.count, "input-fill");
			continue;
		}
		FillInput(info, resources, fill, t.Base40(), fill.count, "input-fill");
	}
	if (UnlessWritten().Enabled()) {
		for (size_t i = 0; i < images && i < bound; i++) {
			if (info.info.images[i].written) {
				Meta::NoteCsWrite(UnlessWritten(), Writes(), frame, hash,
				                  Texture(resources.images[i]).Base40());
			}
		}
	}
}

uint64_t Prefill(const IR::CompiledShaderInfo& info, uint32_t index, uint64_t bytes) {
	struct Scratch {
		uint32_t      word   = 0;
		id<MTLBuffer> buffer = nil;
	};
	static std::vector<Scratch> scratches;
	for (const auto& entry: Meta::PrefillRequest().entries) {
		if (entry.hash != info.shader_hash || entry.buffer != index) {
			continue;
		}
		const auto& buffer = info.info.buffers[index];
		if (Meta::PrefillDecision(buffer.read, buffer.written || buffer.atomic, bytes, entry.size) !=
		    Meta::PrefillSkip::None) {
			continue;
		}
		Scratch* scratch = nullptr;
		for (auto& s: scratches) {
			if (s.word == entry.word) {
				scratch = &s;
			}
		}
		if (scratch == nullptr) {
			scratch       = &scratches.emplace_back();
			scratch->word = entry.word;
		}
		if (scratch->buffer == nil || scratch->buffer.length < bytes) {
			const auto size   = Meta::ScratchBytes(bytes);
			auto       fresh  = [Device() newBufferWithLength:size options:MTLResourceStorageModeShared];
			if (fresh == nil) {
				Unsupported("prefill buffer allocation");
				return 0;
			}
			std::fill_n(static_cast<uint32_t*>(fresh.contents), size / sizeof(uint32_t), entry.word);
			fresh.label = @"psm prefill";
			if (scratch->buffer != nil) {
				Memory::RemoveResident(scratch->buffer); // held until the tick that uses it completed
			}
			scratch->buffer = fresh;
			Memory::AddResident(fresh);
			PSM_LOG("prefill cs %016" PRIx64 " b%u: 0x%" PRIx64 " bytes of %08x", entry.hash, index,
			        bytes, entry.word);
		}
		g_stats.prefills++;
		return scratch->buffer.gpuAddress;
	}
	return 0;
}

bool StandIn(const IR::CompiledShaderInfo& info, uint32_t slot, const uint32_t* words,
             const ViewUse& use, TextureRef& out) {
	if (info.stage != ShaderType::Pixel) {
		return false;
	}
	for (auto& entry: StandIns()) {
		if (entry.hash != info.shader_hash || entry.slot != slot || !entry.gate.empty() ||
		    info.info.images[slot].written) {
			continue;
		}
		ShaderTextureResource t {};
		std::memcpy(t.fields, words, use.r128 ? 16 : 32);
		if (StandInOnly() != 0 && t.Base40() != StandInOnly()) {
			return false;
		}
		const bool fits =
		    t.Type() != Prospero::ImageType::kCube &&
		    info.info.images[slot].mip_mode != IR::ImageMipMode::Dynamic;
		const auto ref = fits ? StandInTexture(words, use, entry.words) : TextureRef {};
		if (entry.count++ % 65536u == 0) {
			PSM_LOG("ps-input-standin ps %016" PRIx64 " t%u 0x%" PRIx64
			        " words %08x %08x %08x %08x%s frame %" PRIu64 " #%" PRIu64,
			        entry.hash, slot, t.Base40(), entry.words[0], entry.words[1], entry.words[2],
			        entry.words[3], ref.texture == nil ? " refused" : "", Frame(), entry.count);
		}
		if (ref.texture == nil) {
			return false;
		}
		g_stats.standins++;
		out = ref;
		return true;
	}
	return false;
}

Stats GetStats() noexcept {
	return g_stats;
}

} // namespace Libs::Graphics::Psm::Fills
