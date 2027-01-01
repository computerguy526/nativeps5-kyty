// SPDX-License-Identifier: GPL-2.0-only
#include "graphics/psm/psm_dispcap.h"

#include "graphics/psm/psm.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_dispcap_format.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_sync.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>

namespace Libs::Graphics::Psm::DispCap {

bool g_noting = false;

namespace {
void FlipNow();
} // namespace

namespace {

enum class State : uint8_t { Off, Idle, Capturing };

struct Kernel {
	uint64_t hash = 0;
	uint32_t want = 4, seen = 0, taken = 0, expected = 0; // this frame: dispatches seen / taken; the last frame's count
};

struct Noted { // one binding element as resolved
	BindEntry                    entry;
	__strong id<MTLTexture>      texture = nil;
	__strong id<MTLBuffer>       buffer  = nil;
	std::vector<uint8_t>         block;
};

struct Cap {
	std::string                    dir;
	std::vector<Kernel>            kernels;
	std::set<uint64_t>             bindlog, at;
	uint64_t                       when      = 0;
	bool                           when_done = false;
	bool                           spread    = false;
	uint64_t                       max_bytes = 2048ull << 20;
	// the captured frame
	Writer                         w;
	bool                           open = false;
	uint64_t                       present = 0, page_bytes = 0;
	uint32_t                       seq = 0, captured = 0, logged = 0, frame_index = 0, index = 0;
	bool                           capped = false;
	std::set<uint64_t>             modules;
	std::unordered_map<uint64_t, uint64_t> digests; // page -> digest of its newest record
	// the dispatch being captured
	uint32_t                       cur_kind = 0, cur_first = 0;
	std::vector<Noted>             notes;
	std::vector<uint64_t>          pages; // the pages of the dispatch (PRE and POST)
	uint64_t                       pre_bytes = 0;
	DispatchInfo                   info;
	Want                           want = Want::No;
	uint32_t                       counts_after[3] = {};
	bool                           in_dispatch = false, flip_deferred = false; // a flip inside our waits: after Post
	std::recursive_mutex           lock;
};

std::atomic<uint8_t> g_state {static_cast<uint8_t>(State::Off)};
std::once_flag       g_once;

Cap& C() {
	static Cap c;
	return c;
}

void Init() {
	const char* dir = std::getenv("NPS5_PSM_DISPCAP");
	if (dir == nullptr || *dir == 0) return;
	Cap& c = C();
	c.dir  = dir;
	std::error_code ec;
	std::filesystem::create_directories(c.dir, ec);
	for (const auto& [h, n]: ParseKernels(std::getenv("NPS5_PSM_DISPCAP_KERNELS"), 4)) c.kernels.push_back({h, n});
	for (const auto& [h, n]: ParseKernels(std::getenv("NPS5_PSM_DISPCAP_BINDLOG"), 1)) c.bindlog.insert(h);
	if (const char* v = std::getenv("NPS5_PSM_DISPCAP_WHEN")) c.when = std::strtoull(v, nullptr, 16);
	c.at = ParsePresents(std::getenv("NPS5_PSM_DISPCAP_AT"));
	if (const char* v = std::getenv("NPS5_PSM_DISPCAP_PICK")) c.spread = std::strcmp(v, "spread") == 0;
	if (const char* v = std::getenv("NPS5_PSM_DISPCAP_MAXMB")) c.max_bytes = static_cast<uint64_t>(std::max(16, std::atoi(v))) << 20;
	if (c.when != 0 && std::none_of(c.kernels.begin(), c.kernels.end(), [&](const Kernel& k) { return k.hash == c.when; })) {
		c.kernels.push_back({c.when, 4});
	}
	g_state.store(static_cast<uint8_t>(State::Idle));
	std::fprintf(stderr, "[psm] dispcap: enabled, dir %s, %zu kernels, bindlog %zu, when %016" PRIx64 ", at %zu presents, pick %s, max %llu MiB\n",
	             dir, c.kernels.size(), c.bindlog.size(), c.when, c.at.size(), c.spread ? "spread" : "first",
	             static_cast<unsigned long long>(c.max_bytes >> 20));
}

State Get() {
	std::call_once(g_once, Init);
	return static_cast<State>(g_state.load(std::memory_order_relaxed));
}

uint64_t Present() {
	return GetCounters().presents.load(std::memory_order_relaxed);
}

bool OpenFile(Cap& c) {
	if (c.open) return true;
	char name[64];
	std::snprintf(name, sizeof name, "/dispcap_%llu.dispcap", static_cast<unsigned long long>(c.present));
	if (!c.w.Open(c.dir + name)) {
		std::fprintf(stderr, "[psm] dispcap: cannot write %s%s\n", c.dir.c_str(), name);
		return false;
	}
	c.open = true;
	return true;
}

void CloseFile(Cap& c) {
	if (!c.open) return;
	c.w.Close();
	c.open = false;
	std::fprintf(stderr, "[psm] dispcap captured p%llu: %u dispatches, %u records, %.1f MiB pages%s\n",
	             static_cast<unsigned long long>(c.present), c.captured, c.seq, static_cast<double>(c.page_bytes) / (1 << 20),
	             c.capped ? " (CAP REACHED: pages left out)" : "");
	c.modules.clear();
	c.digests.clear();
	c.seq = c.captured = 0;
	c.page_bytes       = 0;
	c.capped           = false;
}

void EndFrame(Cap& c) {
	CloseFile(c);
	c.frame_index = 0;
	for (auto& k: c.kernels) {
		k.expected = k.seen;
		k.seen = k.taken = 0;
	}
}

// --- pages ---

void AddRange(std::vector<uint64_t>& pages, uint64_t guest, uint64_t bytes) {
	if (bytes == 0) return;
	for (uint64_t p = guest & ~uint64_t {PageBytes - 1}; p < guest + bytes; p += PageBytes) pages.push_back(p);
}

// Writes the pages of the current dispatch that changed since the file's last record of them; `post`: the POST phase.
// A page the host never touched reads as zeroes; Memory::Read would fill (and count) it, and a ray kernel's binding
// (the whole BDA page table) names gigabytes of such pages (K3 wp15k3c4: the 17408 MiB guard). It is recorded as a zero
// page without reading it unless NPS5_PSM_DISPCAP_ALLPAGES=1.
bool ReadAllPages() {
	static const bool all = [] {
		const char* v = std::getenv("NPS5_PSM_DISPCAP_ALLPAGES");
		return v != nullptr && v[0] == '1';
	}();
	return all;
}

void WritePages(Cap& c, Phase phase, uint64_t& bytes) {
	std::vector<uint8_t> page(PageBytes);
	uint32_t             missing = 0, untouched = 0;
	for (const uint64_t p: c.pages) {
		if (!ReadAllPages() && !Memory::MayHoldData(p, PageBytes)) {
			untouched++;
			std::fill(page.begin(), page.end(), uint8_t {0});
		} else if (!Memory::Read(p, page.data(), PageBytes)) {
			missing++; // (unmapped part: zeros)
		}
		const uint64_t d  = PageDigest(page.data());
		auto           it = c.digests.find(p);
		if (it != c.digests.end() && it->second == d) continue;
		if (phase == Phase::Pre && it == c.digests.end() && c.page_bytes >= c.max_bytes) {
			c.capped = true;
			continue;
		}
		c.w.Page(c.seq, phase, p, page.data());
		c.digests[p] = d;
		c.page_bytes += PageBytes;
		bytes += PageBytes;
	}
	if (missing != 0) c.w.Note(c.seq, std::to_string(missing) + " pages partly unmapped (" + (phase == Phase::Pre ? "pre" : "post") + "): zeros");
	if (untouched != 0) {
		c.w.Note(c.seq, std::to_string(untouched) + " pages never touched (" + (phase == Phase::Pre ? "pre" : "post") + "): zeros, not read");
		std::fprintf(stderr, "[psm] dispcap: %u of %zu pages never touched (%s): recorded as zeros, not read\n", untouched,
		             c.pages.size(), phase == Phase::Pre ? "pre" : "post");
	}
}

// --- images ---

uint32_t Slices(id<MTLTexture> t) {
	const uint32_t faces = t.textureType == MTLTextureTypeCube || t.textureType == MTLTextureTypeCubeArray ? 6u : 1u;
	return static_cast<uint32_t>(std::max<NSUInteger>(t.arrayLength, 1)) * faces;
}

bool Readable(id<MTLTexture> t) {
	return t != nil && t.sampleCount == 1 && t.textureType != MTLTextureTypeTextureBuffer &&
	       RowBytes(static_cast<uint32_t>(t.pixelFormat), 1) != 0;
}

// The bytes of every level and slice, read back through shared staging buffers encoded now; filled once the GPU is waited for.
struct Readback {
	uint32_t                  bind = 0;
	__strong id<MTLTexture>   texture = nil;
	__strong id<MTLBuffer>    staging = nil;
};

bool EncodeReadback(id<MTLTexture> t, Readback& r) {
	const auto fmt    = static_cast<uint32_t>(t.pixelFormat);
	const auto levels = static_cast<uint32_t>(t.mipmapLevelCount);
	const auto slices = Slices(t);
	uint64_t   total  = 0;
	for (uint32_t m = 0; m < levels; m++) {
		const uint32_t w = std::max<uint32_t>(static_cast<uint32_t>(t.width) >> m, 1), h = std::max<uint32_t>(static_cast<uint32_t>(t.height) >> m, 1),
		               d = std::max<uint32_t>(static_cast<uint32_t>(t.depth) >> m, 1);
		total += uint64_t {RowBytes(fmt, w)} * Rows(fmt, h) * d * slices;
	}
	if (total == 0 || total > (1ull << 31)) return false;
	r.staging = [Device() newBufferWithLength:total options:MTLResourceStorageModeShared];
	if (r.staging == nil) return false;
	r.texture = t;
	id<MTLBlitCommandEncoder> blit = BlitEncoder();
	uint64_t                  at   = 0;
	for (uint32_t m = 0; m < levels; m++) {
		const uint32_t w = std::max<uint32_t>(static_cast<uint32_t>(t.width) >> m, 1), h = std::max<uint32_t>(static_cast<uint32_t>(t.height) >> m, 1),
		               d = std::max<uint32_t>(static_cast<uint32_t>(t.depth) >> m, 1);
		const uint64_t row = RowBytes(fmt, w), image = row * Rows(fmt, h);
		for (uint32_t s = 0; s < slices; s++) {
			[blit copyFromTexture:t sourceSlice:s sourceLevel:m sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, d)
			             toBuffer:r.staging destinationOffset:at destinationBytesPerRow:row destinationBytesPerImage:image];
			at += image * d;
		}
	}
	return true;
}

void WriteImage(Cap& c, const Readback& r, Phase phase, uint64_t& bytes) {
	id<MTLTexture> t = r.texture;
	ImageRec       i;
	i.seq    = c.seq;
	i.phase  = phase;
	i.bind   = r.bind;
	i.type   = static_cast<uint32_t>(t.textureType);
	i.format = static_cast<uint32_t>(t.pixelFormat);
	i.w = static_cast<uint32_t>(t.width), i.h = static_cast<uint32_t>(t.height), i.d = static_cast<uint32_t>(t.depth);
	i.mips   = static_cast<uint32_t>(t.mipmapLevelCount);
	i.slices = Slices(t);
	i.usage  = static_cast<uint32_t>(t.usage);
	// (the view's swizzle is in the BIND entry's aux[15])
	const auto* p = static_cast<const uint8_t*>(r.staging.contents);
	i.data.assign(p, p + r.staging.length);
	bytes += i.data.size();
	c.w.Image(i);
}

uint32_t SwizzleBits(id<MTLTexture> t) {
	const auto s = t.swizzle;
	return uint32_t {s.red} | uint32_t {s.green} << 8u | uint32_t {s.blue} << 16u | uint32_t {s.alpha} << 24u;
}

void Log(Cap& c, const char* what, uint64_t pre, uint64_t post) {
	std::fprintf(stderr, "[psm] dispcap %u cs %016" PRIx64 " p%llu groups %ux%ux%u %s pre %llu post %llu\n", c.seq, c.info.hash,
	             static_cast<unsigned long long>(c.present), c.info.groups[0], c.info.groups[1], c.info.groups[2], what,
	             static_cast<unsigned long long>(pre), static_cast<unsigned long long>(post));
}

} // namespace

bool Enabled() noexcept {
	return Get() != State::Off;
}

bool WantsRayAlias() noexcept {
	static const bool alias = [] {
		Cap& c = C();
		return c.when == RayKernels || std::any_of(c.kernels.begin(), c.kernels.end(), [](const Kernel& k) { return k.hash == RayKernels; });
	}();
	return alias;
}

uint64_t RayMinGroups() noexcept {
	static const uint64_t n = [] {
		const char* v = std::getenv("NPS5_PSM_DISPCAP_RT_MINGROUPS");
		return v != nullptr ? std::strtoull(v, nullptr, 10) : 0ull;
	}();
	return n;
}

Want Wants(uint64_t hash) noexcept {
	static const bool on = Enabled();
	if (!on) [[likely]] return Want::No;
	Cap&            c = C();
	std::lock_guard guard(c.lock);
	c.index         = c.frame_index++;
	Kernel*         k = nullptr;
	for (auto& x: c.kernels) {
		if (x.hash == hash) k = &x;
	}
	const bool logged = c.bindlog.contains(hash);
	if (k == nullptr && !logged) return Want::No;
	const uint32_t index = k != nullptr ? k->seen++ : 0;
	auto           state = static_cast<State>(g_state.load(std::memory_order_relaxed));
	if (state == State::Idle && c.when == hash && !c.when_done) { // WHEN: this frame, from this dispatch on
		c.when_done = true;
		c.present   = Present();
		g_state.store(static_cast<uint8_t>(State::Capturing));
		state = State::Capturing;
		std::fprintf(stderr, "[psm] dispcap: armed by cs %016" PRIx64 " at present %llu\n", hash, static_cast<unsigned long long>(c.present));
	}
	if (state != State::Capturing) return Want::No;
	if (k != nullptr && k->taken < k->want && (!c.spread || SpreadPick(index, k->want, k->expected) || (c.when == hash && k->taken == 0))) {
		k->taken++;
		return Want::Full;
	}
	return logged ? Want::BindOnly : Want::No;
}

void BeginNotes() {
	Cap& c = C();
	c.notes.clear();
	c.cur_kind = c.cur_first = 0;
	g_noting   = true;
}

void EndNotes() {
	g_noting = false;
}

void NoteBinding(uint32_t kind, uint32_t first_slot) {
	Cap& c      = C();
	c.cur_kind  = kind;
	c.cur_first = first_slot;
}

namespace {
Noted& Add(uint32_t slot, BindWhat what) {
	Cap& c = C();
	// A resolve that ran again (a commit in the middle) notes the slot again: the last one counts.
	for (auto& n: c.notes) {
		if (n.entry.kind == c.cur_kind && n.entry.element == slot - c.cur_first) {
			n = {};
			n.entry.kind    = c.cur_kind;
			n.entry.element = slot - c.cur_first;
			n.entry.what    = what;
			return n;
		}
	}
	c.notes.emplace_back();
	Noted& n        = c.notes.back();
	n.entry.kind    = c.cur_kind;
	n.entry.element = slot - c.cur_first;
	n.entry.what    = what;
	return n;
}
} // namespace

void NoteBuffer(uint32_t slot, uint64_t guest, uint64_t bytes, bool written, const uint32_t vsharp[4]) {
	Noted& n      = Add(slot, BindWhat::Buffer);
	n.entry.guest = guest;
	n.entry.bytes = bytes;
	n.entry.flags = written ? BindWritten : 0;
	std::memcpy(n.entry.aux, vsharp, 16);
}

void NoteNull(uint32_t slot) {
	Add(slot, BindWhat::Null);
}

void NoteUpload(uint32_t slot, std::span<const uint32_t> words) {
	Noted& n = Add(slot, words.empty() ? BindWhat::Null : BindWhat::Upload);
	n.entry.bytes = words.size_bytes();
	n.block.assign(reinterpret_cast<const uint8_t*>(words.data()), reinterpret_cast<const uint8_t*>(words.data()) + words.size_bytes());
}

void NoteLds(uint32_t slot, uint64_t bytes) {
	Add(slot, BindWhat::Lds).entry.bytes = bytes;
}

void NotePlain(uint32_t slot, id<MTLBuffer> buffer) {
	BindWhat what = BindWhat::Plain;
	if (buffer == Memory::BdaPageTable()) what = BindWhat::Table;
	else if (buffer == Memory::BdaFaultBuffer()) what = BindWhat::Fault;
	else if (buffer == Sync::GdsBuffer()) what = BindWhat::Gds;
	Noted& n      = Add(slot, what);
	n.entry.bytes = buffer.length;
	n.buffer      = buffer;
}

void NoteImage(uint32_t slot, id<MTLTexture> view, bool written, const uint32_t tsharp[8]) {
	Noted& n      = Add(slot, BindWhat::Image);
	n.entry.flags = written ? BindWritten : 0;
	std::memcpy(n.entry.aux, tsharp, 32);
	n.texture = view;
	if (view != nil) n.entry.aux[15] = SwizzleBits(view);
}

void NoteSampler(uint32_t slot, MTLSamplerDescriptor* d) {
	Noted&        n = Add(slot, BindWhat::Sampler);
	SamplerFields f;
	f.min = static_cast<uint32_t>(d.minFilter), f.mag = static_cast<uint32_t>(d.magFilter), f.mip = static_cast<uint32_t>(d.mipFilter);
	f.s = static_cast<uint32_t>(d.sAddressMode), f.t = static_cast<uint32_t>(d.tAddressMode), f.r = static_cast<uint32_t>(d.rAddressMode);
	f.aniso = static_cast<uint32_t>(d.maxAnisotropy), f.normalized = d.normalizedCoordinates ? 1u : 0u;
	f.compare = static_cast<uint32_t>(d.compareFunction), f.border = static_cast<uint32_t>(d.borderColor);
	if (@available(macOS 26.0, *)) {
		f.reduction = static_cast<uint32_t>(d.reductionMode);
		f.lod_bias  = d.lodBias;
	}
	f.lod_min = d.lodMinClamp, f.lod_max = d.lodMaxClamp;
	f.ToAux(n.entry.aux);
}

void Pre(const DispatchInfo& info, Want want) {
	Cap&            c = C();
	std::lock_guard guard(c.lock);
	if (want == Want::No || !OpenFile(c)) return;
	c.in_dispatch = want == Want::Full;
	c.seq++;
	c.info = info;
	c.want = want;
	if (want == Want::Full && info.spirv != nullptr && !c.modules.contains(info.hash)) {
		c.modules.insert(info.hash);
		ModuleRec m;
		m.hash = info.hash, m.key = info.key, m.spirv_digest = info.spirv_digest, m.flags = info.flags;
		std::copy_n(info.workgroup, 3, m.workgroup);
		m.spirv = *info.spirv;
		c.w.Module(m);
	}
	DispatchRec d;
	d.seq = c.seq, d.hash = info.hash, d.present = c.present, d.index = c.index;
	std::copy_n(info.groups, 3, d.groups);
	std::copy_n(info.threads, 3, d.threads);
	d.indirect = info.indirect ? 1 : 0, d.lds_dwords = info.lds_dwords;
	std::copy_n(info.budget, 4, d.budget);
	d.push = info.push;
	c.w.Dispatch(d);
	BindRec b;
	b.seq = c.seq;
	for (const auto& n: c.notes) b.entries.push_back(n.entry);
	c.w.Bind(b);
	if (want != Want::Full) return;

	// PRE: images by blits, then the GPU idle: guest memory on the CPU.
	EndEncoders();
	std::vector<Readback> backs;
	uint32_t              skipped = 0;
	for (uint32_t i = 0; i < c.notes.size(); i++) {
		const auto& n = c.notes[i];
		if (n.entry.what != BindWhat::Image || n.texture == nil) continue;
		Readback r;
		r.bind = i;
		if (Readable(n.texture) && EncodeReadback(n.texture, r)) backs.push_back(r);
		else skipped++;
	}
	EndEncoders();
	Sync::WaitIdle();
	uint64_t pre = 0;
	for (const auto& r: backs) WriteImage(c, r, Phase::Pre, pre);
	if (skipped != 0) c.w.Note(c.seq, std::to_string(skipped) + " images not read back (format, multisample or texture buffer)");
	c.pages.clear();
	bool table = false;
	for (uint32_t i = 0; i < c.notes.size(); i++) {
		const auto& n = c.notes[i];
		if (n.entry.what == BindWhat::Buffer) AddRange(c.pages, n.entry.guest, n.entry.bytes);
		if (n.entry.what == BindWhat::Upload) {
			c.w.Block({c.seq, Phase::Pre, i, n.block});
			pre += n.block.size();
		}
		if ((n.entry.what == BindWhat::Gds || n.entry.what == BindWhat::Plain) && n.buffer != nil && n.buffer.storageMode == MTLStorageModeShared) {
			const auto* p = static_cast<const uint8_t*>(n.buffer.contents);
			c.w.Block({c.seq, Phase::Pre, i, std::vector<uint8_t>(p, p + std::min<NSUInteger>(n.buffer.length, 16u << 20))});
		}
		table |= n.entry.what == BindWhat::Table;
	}
	if (table || info.uses_bda) { // every page a guest pointer may reach
		id<MTLBuffer> t = Memory::BdaPageTable();
		TableRec      tr;
		tr.seq = c.seq;
		if (t != nil) {
			const auto* e = static_cast<const uint64_t*>(t.contents);
			for (uint64_t i = 0; i < (1ull << 26); i++) {
				if (e[i] == 0) continue;
				tr.entries.emplace_back(i << 14, e[i] & (PageBytes - 1));
				c.pages.push_back(i << 14);
			}
		}
		c.w.Table(tr);
	}
	std::sort(c.pages.begin(), c.pages.end());
	c.pages.erase(std::unique(c.pages.begin(), c.pages.end()), c.pages.end());
	WritePages(c, Phase::Pre, pre);
	c.pre_bytes = pre;
}

void Post(const uint32_t* gpu_counts) {
	Cap&            c = C();
	std::lock_guard guard(c.lock);
	struct End {
		Cap& c;
		~End() {
			c.in_dispatch = false;
			if (c.flip_deferred) {
				c.flip_deferred = false;
				FlipNow();
			}
		}
	} end {c};
	if (c.want != Want::Full || !c.open) {
		c.want = Want::No;
		return;
	}
	c.want = Want::No;
	if (gpu_counts != nullptr) {
		[CommandBuffer() addCompletedHandler:^(id<MTLCommandBuffer>) { std::memcpy(C().counts_after, gpu_counts, 12); }];
	}
	EndEncoders();
	Sync::WaitIdle();
	uint64_t post = 0;
	WritePages(c, Phase::Post, post);
	std::vector<Readback> backs;
	for (uint32_t i = 0; i < c.notes.size(); i++) {
		const auto& n = c.notes[i];
		if (n.entry.what != BindWhat::Image || (n.entry.flags & BindWritten) == 0 || !Readable(n.texture)) continue;
		Readback r;
		r.bind = i;
		if (EncodeReadback(n.texture, r)) backs.push_back(r);
	}
	if (!backs.empty()) {
		EndEncoders();
		Sync::WaitIdle();
		for (const auto& r: backs) WriteImage(c, r, Phase::Post, post);
	}
	for (uint32_t i = 0; i < c.notes.size(); i++) {
		const auto& n = c.notes[i];
		if (n.entry.what == BindWhat::Gds && n.buffer != nil && n.buffer.storageMode == MTLStorageModeShared) {
			const auto* p = static_cast<const uint8_t*>(n.buffer.contents);
			c.w.Block({c.seq, Phase::Post, i, std::vector<uint8_t>(p, p + std::min<NSUInteger>(n.buffer.length, 16u << 20))});
		}
	}
	if (gpu_counts != nullptr) {
		char text[96];
		std::snprintf(text, sizeof text, "gpu counts %ux%ux%u", c.counts_after[0], c.counts_after[1], c.counts_after[2]);
		c.w.Note(c.seq, text);
		std::copy_n(c.counts_after, 3, c.info.groups);
	}
	c.captured++;
	Log(c, gpu_counts != nullptr ? "gpu-indirect" : "direct", c.pre_bytes, post);
	c.notes.clear();
}

namespace {
void FlipNow() {
	const auto s = static_cast<State>(g_state.load());
	Cap& c = C();
	if (s == State::Capturing) {
		EndFrame(c);
		g_state.store(static_cast<uint8_t>(State::Idle));
	} else {
		for (auto& k: c.kernels) {
			k.expected = k.seen;
			k.seen = k.taken = 0;
		}
		c.frame_index = 0;
	}
	std::error_code ec;
	const auto      arm = std::filesystem::path(c.dir) / "ARM";
	const bool      by_file = std::filesystem::exists(arm, ec);
	if (by_file) std::filesystem::remove(arm, ec);
	if (by_file || c.at.contains(Present())) {
		c.present = Present();
		g_state.store(static_cast<uint8_t>(State::Capturing));
		std::fprintf(stderr, "[psm] dispcap: capturing the frame after present %llu\n", static_cast<unsigned long long>(c.present));
	}
}
} // namespace

void Abandon() {
	Cap&            c = C();
	std::lock_guard guard(c.lock);
	if (c.want == Want::Full && c.open) c.w.Note(c.seq, "dispatch not encoded (its stage did not resolve again): no POST");
	c.want        = Want::No;
	c.in_dispatch = false;
	c.notes.clear();
	if (c.flip_deferred) {
		c.flip_deferred = false;
		FlipNow();
	}
}

void OnFlip() noexcept {
	if (Get() == State::Off) return;
	Cap&                  c = C();
	std::lock_guard       guard(c.lock);
	if (c.in_dispatch) { // (a flip that ran inside our own WaitIdle: the dispatch ends first)
		c.flip_deferred = true;
		return;
	}
	FlipNow();
}

} // namespace Libs::Graphics::Psm::DispCap
