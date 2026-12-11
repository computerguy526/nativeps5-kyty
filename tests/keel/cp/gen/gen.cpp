// SPDX-License-Identifier: GPL-2.0-only
// Owner: part shadow. Random valid PM4 stream generator. See gen.h. Pure C++ (no Kyty header): every constant below was read from
// graphics/guest_gpu/pm4.h and command_processor/pm4Handlers.cpp (the cmd_id forms and range checks of each handler), and is
// checked by Validate(), an independent walker.
#include "gen.h"

#include <cstdio>
#include <cstring>

namespace Keel::Cp::gen {
namespace {

// ---- deterministic PRNG (xoshiro256**; no <random> distributions: the same on every host) --------------------------------------
struct Rng {
	uint64_t s[4];
	static uint64_t Split(uint64_t& x) {
		uint64_t z = (x += 0x9e3779b97f4a7c15ull);
		z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
		z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
		return z ^ (z >> 31);
	}
	explicit Rng(uint64_t seed) { uint64_t x = seed; for (auto& v : s) v = Split(x); }
	static uint64_t Rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
	uint64_t Next() {
		const uint64_t r = Rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
		s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = Rotl(s[3], 45);
		return r;
	}
	uint32_t U32() { return static_cast<uint32_t>(Next() >> 32); }
	uint32_t Below(uint32_t n) { return n == 0 ? 0 : static_cast<uint32_t>((Next() >> 32) % n); }
	uint32_t Range(uint32_t lo, uint32_t hi) { return lo + Below(hi - lo + 1); } // inclusive
	bool     Chance(uint32_t percent) { return Below(100) < percent; }
};

// ---- constants (pm4.h / handlers) --------------------------------------------------------------------------------------------
constexpr uint32_t kCxNum = 0x400, kShNum = 0x300, kUcNum = 0x4000;
constexpr uint32_t kCxNop = 0xDB, kShNop = 0x280, kUcNop = 0xA2;
constexpr uint32_t kRootRegionDwords = 24576; // root buffer region; data area follows

enum : uint32_t {
	IT_NOP = 0x10, IT_SET_BASE = 0x11, IT_CLEAR_STATE = 0x12, IT_INDEX_BUFFER_SIZE = 0x13, IT_DISPATCH_DIRECT = 0x15,
	IT_DISPATCH_INDIRECT = 0x16, IT_SET_PREDICATION = 0x20, IT_COND_EXEC = 0x22, IT_DRAW_INDIRECT = 0x24,
	IT_DRAW_INDEX_INDIRECT = 0x25, IT_INDEX_BASE = 0x26, IT_DRAW_INDEX_2 = 0x27, IT_INDEX_TYPE = 0x2A,
	IT_DRAW_INDIRECT_MULTI = 0x2C, IT_DRAW_INDEX_AUTO = 0x2D, IT_NUM_INSTANCES = 0x2F, IT_DRAW_INDEX_OFFSET_2 = 0x35,
	IT_WRITE_DATA = 0x37, IT_MEM_SEMAPHORE = 0x39, IT_DRAW_INDEX_INDIRECT_MULTI = 0x38, IT_DRAW_INDEX_MULTI_INST = 0x3A,
	IT_WAIT_REG_MEM = 0x3C, IT_INDIRECT_BUFFER = 0x3F, IT_COPY_DATA = 0x40, IT_PFP_SYNC_ME = 0x42, IT_EVENT_WRITE = 0x46,
	IT_EVENT_WRITE_EOP = 0x47, IT_EVENT_WRITE_EOS = 0x48, IT_RELEASE_MEM = 0x49, IT_DMA_DATA = 0x50, IT_ACQUIRE_MEM = 0x58,
	IT_SET_SH_REG_INDIRECT = 0x63, IT_SET_UCONFIG_REG_INDIRECT = 0x64, IT_SET_CONTEXT_REG = 0x69, IT_SET_SH_REG = 0x76,
	IT_SET_UCONFIG_REG = 0x79, IT_SET_UCONFIG_REG_INDEX = 0x7A, IT_WRITE_CONST_RAM = 0x81, IT_DUMP_CONST_RAM = 0x83,
	IT_INCREMENT_CE_COUNTER = 0x84, IT_INCREMENT_DE_COUNTER = 0x85, IT_GET_LOD_STATS = 0x8E, IT_WAIT_REG_MEM_64 = 0x93,
	IT_SET_CONTEXT_REG_INDIRECT = 0x9F,
	R_DISPATCH_RESET = 0x09, R_WAIT_FLIP_DONE = 0x06, R_PUSH_MARKER = 0x0B, R_POP_MARKER = 0x0C, R_ACQUIRE_MEM = 0x14,
	R_FLIP = 0x17, R_RELEASE_MEM = 0x18, R_CONTEXT_STATE = 0x1A,
};

// KYTY_PM4(len, op, r): len = total dwords including the header.
constexpr uint32_t Hdr(uint32_t len, uint32_t op, uint32_t r = 0) {
	return 0xC0000000u | (((len - 2u) & 0x3fffu) << 16u) | ((op & 0xffu) << 8u) | ((r & 0x3fu) << 2u);
}

// ---- register catalog -------------------------------------------------------------------------------------------------------
// A run: registers [first, first + count) are all handled; multi = a write may span several of them (the handlers of the run accept
// any count) else every write is exactly one register (the handler demands cmd_id 0xC0016900 and the like). mask: value & mask.
struct Run { uint32_t first, count; bool multi; uint32_t mask; };
constexpr uint32_t kAny = 0xffffffffu;

constexpr Run kCx[] = {
	{0x0, 1, false, kAny},   {0x2, 1, false, kAny},   {0x3, 2, true, kAny},     {0x7, 1, false, kAny},   {0x8, 2, true, kAny},
	{0xA, 1, false, kAny},   {0xB, 1, false, kAny},   {0xC, 2, true, kAny},     {0x10, 1, false, kAny},  {0x11, 1, false, kAny},
	{0x80, 1, false, kAny},  {0x81, 2, true, kAny},   {0x8D, 1, false, kAny},   {0x8E, 1, false, kAny},  {0x90, 2, true, kAny},
	{0x94, 32, true, kAny},  {0xB4, 32, true, kAny},  {0x105, 4, true, kAny},   {0x10B, 1, false, kAny},  {0x10C, 2, true, kAny},
	{0x10F, 96, true, kAny}, {0x191, 32, true, kAny}, {0x1B1, 1, false, kAny},  {0x1B3, 2, true, kAny},   {0x1B6, 1, false, kAny},
	{0x1B8, 1, false, kAny}, {0x1C3, 3, true, kAny},  {0x1E0, 1, false, kAny},  {0x1E1, 1, false, kAny},  {0x1E2, 1, false, kAny},
	{0x1E3, 1, false, kAny}, {0x1E4, 1, false, kAny}, {0x1E5, 1, false, kAny},  {0x1E6, 1, false, kAny},  {0x1E7, 1, false, kAny},
	{0x200, 1, false, kAny}, {0x201, 1, false, kAny}, {0x202, 1, false, kAny},  {0x203, 1, false, kAny},  {0x204, 1, false, kAny},
	{0x205, 1, false, kAny}, {0x206, 1, false, kAny}, {0x207, 1, false, kAny},  {0x282, 1, false, kAny},  {0x292, 1, false, kAny},
	{0x2A1, 1, false, kAny}, {0x2A3, 1, false, kAny}, {0x2CE, 1, false, kAny},  {0x2D5, 1, false, kAny},  {0x2DB, 1, false, kAny},
	{0x2DC, 1, false, kAny}, {0x2DE, 6, true, kAny},  {0x2F5, 2, true, kAny},   {0x2F8, 1, false, kAny},  {0x2F9, 1, false, kAny},
	{0x2FA, 4, true, kAny},  {0x30E, 2, true, kAny},
	// colour targets 0..7 (15 registers apart): base, view, info, attrib, cmask, fmask, clear words, dcc base
	{0x318, 1, false, kAny}, {0x31B, 1, false, kAny}, {0x31C, 1, false, kAny}, {0x31D, 1, false, kAny}, {0x31F, 1, false, kAny},
	{0x321, 1, false, kAny}, {0x323, 1, false, kAny}, {0x324, 1, false, kAny}, {0x325, 1, false, kAny},
};
constexpr uint32_t kCxSlotStride = 15; // the 9 colour runs above (the last 9 entries) repeat for slots 0..7

constexpr Run kSh[] = {
	{0x2, 2, true, kAny},     {0x7, 1, false, kAny},    {0x8, 4, true, kAny},     {0xC, 32, true, kAny},    {0x32, 4, true, 0x7f},
	{0x82, 2, true, kAny},    {0x87, 1, false, kAny},   {0x8C, 32, true, kAny},   {0xB2, 4, true, 0x7f},    {0x102, 2, true, kAny},
	{0x107, 1, false, kAny},  {0x10C, 32, true, kAny},  {0x132, 4, true, 0x7f},   {0x204, 6, true, kAny},    {0x20C, 2, true, kAny},
	{0x212, 2, true, kAny},   {0x224, 4, true, 0x7f},   {0x228, 1, false, kAny},  {0x240, 16, true, kAny},
};
constexpr Run kUc[] = {
	{0x242, 1, false, kAny}, {0x243, 1, false, 0x1}, {0x248, 1, false, kAny}, {0x24A, 1, false, kAny},
	{0x24B, 1, false, kAny}, {0x258, 1, false, kAny}, {0x25B, 1, false, kAny}, {0x262, 1, false, kAny},
};

enum class Space { Cx, Sh, Uc };

bool RunCovers(const Run& r, uint32_t first, uint32_t n) {
	return first >= r.first && first + n <= r.first + r.count && (n == 1 || r.multi);
}
// Is the write [first, first + n) one the handlers accept?
bool RegHandled(Space sp, uint32_t first, uint32_t n) {
	if (sp == Space::Cx) {
		for (const Run& r : kCx) if (RunCovers(r, first, n)) return true;
		// colour slots 1..7: the nine single-register runs at the tail of kCx shifted by slot * 15
		const uint32_t tail = sizeof(kCx) / sizeof(kCx[0]) - 9;
		for (uint32_t i = tail; i < sizeof(kCx) / sizeof(kCx[0]); i++)
			for (uint32_t slot = 1; slot < 8; slot++)
				if (n == 1 && first == kCx[i].first + slot * kCxSlotStride) return true;
		return false;
	}
	const Run* tab = sp == Space::Sh ? kSh : kUc;
	const size_t cnt = sp == Space::Sh ? sizeof(kSh) / sizeof(kSh[0]) : sizeof(kUc) / sizeof(kUc[0]);
	for (size_t i = 0; i < cnt; i++) if (RunCovers(tab[i], first, n)) return true;
	return false;
}

struct RegPick { uint32_t first, n; uint32_t mask; };
RegPick PickReg(Rng& rng, Space sp) {
	const Run* tab; size_t cnt; bool is_cx = sp == Space::Cx;
	if (is_cx) { tab = kCx; cnt = sizeof(kCx) / sizeof(kCx[0]); }
	else if (sp == Space::Sh) { tab = kSh; cnt = sizeof(kSh) / sizeof(kSh[0]); }
	else { tab = kUc; cnt = sizeof(kUc) / sizeof(kUc[0]); }
	const Run& r = tab[rng.Below(static_cast<uint32_t>(cnt))];
	RegPick p{r.first, 1, r.mask};
	if (is_cx && r.first >= 0x318 && r.first <= 0x325 && r.count == 1) p.first += rng.Below(8) * kCxSlotStride;
	if (r.multi && r.count > 1) {
		const uint32_t maxn = r.count < 8 ? r.count : 8;
		p.n     = rng.Range(1, maxn);
		p.first = r.first + rng.Below(r.count - p.n + 1);
	}
	return p;
}

// ---- generator state ---------------------------------------------------------------------------------------------------------
using Words = std::vector<uint32_t>;

struct Gen {
	const Options& o;
	Rng            rng;
	Stream&        st;
	uint32_t       data_cursor = kRootRegionDwords; // bump allocator in the data area
	uint32_t       push_depth  = 0;                 // R_CONTEXT_STATE pushes outstanding (root level, unguarded)
	Gen(const Options& opt, Stream& s) : o(opt), rng(opt.seed * 0x9e3779b97f4a7c15ull + 0x1234567ull), st(s) {}

	uint64_t Addr(uint32_t off) const { return o.arena_base + 4ull * off; }
	// Allocate n dwords (aligned to 4 dwords = 16 bytes) in the data area; returns the dword offset or 0 when full.
	uint32_t Alloc(uint32_t n) {
		const uint32_t at = (data_cursor + 3u) & ~3u;
		if (at + n > kArenaDwords) return 0;
		data_cursor = at + n;
		return at;
	}
	static void Lo(Words& w, uint64_t a) { w.push_back(static_cast<uint32_t>(a)); }
	static void Hi(Words& w, uint64_t a) { w.push_back(static_cast<uint32_t>(a >> 32)); }

	void Add(Words& buf, uint32_t buffer_index, uint32_t buffer_offset, Words&& pk, uint32_t fam, bool predicated) {
		if (predicated) pk[0] |= 1u;
		PacketRec rec;
		rec.buffer = buffer_index; rec.offset = buffer_offset + static_cast<uint32_t>(buf.size()); rec.dwords = static_cast<uint32_t>(pk.size());
		rec.header = pk[0]; rec.family = fam;
		st.packets.push_back(rec);
		for (uint32_t f = 0; f < kNumFamilies; f++) if (fam == (1u << f)) st.family_count[f]++;
		if ((pk[0] >> 30) == 3u && pk.size() > 1) st.opcode_count[(pk[0] >> 8) & 0xff]++;
		buf.insert(buf.end(), pk.begin(), pk.end());
	}

	// ---- single packets ---------------------------------------------------------------------------------------------------
	Words RegWrite() {
		const uint32_t which = rng.Below(10);
		Space sp = which < 6 ? Space::Cx : which < 9 ? Space::Sh : Space::Uc;
		const RegPick p = PickReg(rng, sp);
		Words w;
		uint32_t op = sp == Space::Cx ? IT_SET_CONTEXT_REG : sp == Space::Sh ? IT_SET_SH_REG : IT_SET_UCONFIG_REG;
		if (sp == Space::Uc && p.first == 0x242 && rng.Chance(50)) op = IT_SET_UCONFIG_REG_INDEX; // 0xC0017A00 form
		w.push_back(Hdr(2 + p.n, op));
		w.push_back(p.first);
		for (uint32_t i = 0; i < p.n; i++) w.push_back(rng.U32() & p.mask);
		return w;
	}
	// A pair list in the arena; returns the packet (nullptr words when the arena is full).
	Words RegIndirect(Space sp) {
		const uint32_t npairs = rng.Range(1, 12);
		const uint32_t at = Alloc(2 * npairs);
		if (at == 0) return {};
		for (uint32_t i = 0; i < npairs; i++) {
			const uint32_t kind = rng.Below(20);
			uint32_t off, val = rng.U32();
			if (kind == 0) { off = 0xffffffffu; }                                        // sentinel pair, skipped
			else if (kind == 1) off = sp == Space::Cx ? kCxNop : sp == Space::Sh ? kShNop : kUcNop; // fake / NOP register, skipped
			else { const RegPick p = PickReg(rng, sp); off = p.first + rng.Below(p.n); val &= p.mask; }
			st.arena[at + 2 * i] = off; st.arena[at + 2 * i + 1] = val;
		}
		Words w;
		const uint32_t op = sp == Space::Cx ? IT_SET_CONTEXT_REG_INDIRECT : sp == Space::Sh ? IT_SET_SH_REG_INDIRECT : IT_SET_UCONFIG_REG_INDIRECT;
		w.push_back(Hdr(5, op));
		Lo(w, Addr(at)); Hi(w, Addr(at)); w.push_back(0); w.push_back(npairs);
		return w;
	}
	Words DrawIndex() {
		Words w; const uint32_t kind = rng.Below(10);
		const uint32_t idx = Alloc(64);
		const uint64_t a = Addr(idx ? idx : 4);
		if (kind < 4) { const uint32_t mx = rng.Range(3, 100000), cnt = rng.Below(mx + 1);
			w = {Hdr(6, IT_DRAW_INDEX_2), mx, static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32), cnt, rng.Chance(30) ? 0x20u : 0u}; }
		else if (kind < 6) { const uint32_t mx = rng.Range(3, 100000), cnt = rng.Below(mx + 1);
			w = {Hdr(5, IT_DRAW_INDEX_OFFSET_2), mx, rng.U32() & 0xffffu, cnt, rng.Chance(30) ? 0x20u : 0u}; }
		else if (kind < 9) w = {Hdr(3, IT_DRAW_INDEX_AUTO), rng.Range(1, 100000), (rng.Chance(30) ? 0x2u : 0u) | (rng.Chance(30) ? 0x20u : 0u)};
		else { const uint32_t mx = rng.Range(3, 100000), cnt = rng.Below(mx + 1);
			w = {Hdr(9, IT_DRAW_INDEX_MULTI_INST), rng.Below(8), 0, 0, mx, static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32), cnt,
			     (rng.Chance(30) ? 0x20u : 0u) | (rng.Chance(30) ? 0x80u : 0u)}; }
		return w;
	}
	// Returns one or more packets (a run of equal indirect draws is several packets); out gets them concatenated.
	void DrawIndirect(Words& out, uint32_t& n_packets) {
		const bool indexed = rng.Chance(50), multi = rng.Chance(35);
		const uint32_t loc1 = rng.Below(0x10000), loc2 = rng.Below(0x10000);
		n_packets = 1;
		if (!multi) {
			const uint32_t hdr = Hdr(5, indexed ? IT_DRAW_INDEX_INDIRECT : IT_DRAW_INDIRECT);
			const uint32_t rec = indexed ? 20u : 16u, initiator = indexed ? (rng.Chance(50) ? 0x20u : 0u) : 2u;
			const uint32_t run = rng.Chance(25) ? rng.Range(2, 6) : 1;
			uint32_t off = rng.Below(64) * 4;
			for (uint32_t i = 0; i < run; i++, off += rec) out.insert(out.end(), {hdr, off, loc1, loc2, initiator});
			n_packets = run;
		} else {
			const uint32_t flags = (rng.Chance(30) ? 1u << 30 : 0u) | (rng.Chance(30) ? 1u << 31 : 0u) | (indexed && rng.Chance(30) ? 1u << 28 : 0u) |
			                       (rng.Chance(30) ? rng.Below(32) : 0u);
			const uint32_t cnt = Alloc(4);
			const uint64_t ca = Addr(cnt ? cnt : 4);
			out.insert(out.end(), {Hdr(10, indexed ? IT_DRAW_INDEX_INDIRECT_MULTI : IT_DRAW_INDIRECT_MULTI), rng.Below(64) * 4, loc1, loc2, flags,
			                       rng.Range(1, 32), static_cast<uint32_t>(ca), static_cast<uint32_t>(ca >> 32), indexed ? 20u : 16u,
			                       indexed ? (rng.Chance(50) ? 0x20u : 0u) : 2u});
		}
	}
	Words Dispatch() {
		if (rng.Chance(60)) return {Hdr(5, IT_DISPATCH_DIRECT), rng.Range(1, 256), rng.Range(1, 64), rng.Range(1, 16), rng.Chance(50) ? 1u : 0u};
		if (rng.Chance(50)) return {Hdr(3, IT_DISPATCH_INDIRECT), rng.Below(64) * 4, rng.Chance(50) ? 1u : 0u}; // 0xC0011600 form: len 3
		const uint32_t at = Alloc(4); const uint64_t a = Addr(at ? at : 4);
		return {Hdr(4, IT_DISPATCH_INDIRECT), static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32), rng.Chance(50) ? 1u : 0u};
	}
	Words Bases() {
		const uint32_t k = rng.Below(10);
		const uint32_t at = Alloc(16); const uint64_t a = Addr(at ? at : 4);
		switch (k) {
			case 0: case 1: return {Hdr(2, IT_INDEX_TYPE), rng.Below(3)}; // 0..2: Kyty EXITs on index type 3 at the next offset draw
			case 2: case 3: return {Hdr(3, IT_INDEX_BASE), static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32)};
			case 4: return {Hdr(2, IT_INDEX_BUFFER_SIZE), rng.Range(1, 100000)};
			case 5: case 6: { Words w = {Hdr(4, IT_SET_BASE) | (rng.Chance(50) ? 2u : 0u), 1u, static_cast<uint32_t>(a) & ~7u, static_cast<uint32_t>(a >> 32) & 0xffffu};
				return w; }
			default: return {Hdr(2, IT_NUM_INSTANCES), rng.Below(5)};
		}
	}
	Words Context() {
		// Kyty: Push / PushClear EXIT when a push is outstanding, Pop EXITs when none is, R_DISPATCH_RESET (Reset()) clears the push
		// state, CLEAR_STATE does not touch it. So: depth is 0 or 1; Push/PushClear only at 0, Pop only at 1. Never predicated.
		const uint32_t k = rng.Below(10);
		if (k < 2) return {Hdr(2, IT_CLEAR_STATE), rng.Below(16)};
		if (k < 4) { push_depth = 0; return {Hdr(2, IT_NOP, R_DISPATCH_RESET), 0}; }
		uint32_t op;
		if (push_depth == 0) { static const uint32_t at0[] = {0, 1, 3}; op = at0[rng.Below(3)]; }
		else { op = rng.Chance(50) ? 0u : 2u; }
		if (op == 1 || op == 3) push_depth = 1; else if (op == 2) push_depth = 0;
		if (rng.Chance(50)) return {Hdr(3, IT_NOP, R_CONTEXT_STATE), op, 0};
		return {Hdr(5, IT_NOP, R_CONTEXT_STATE), op, 0, 0, 0};
	}
	Words Mem() {
		const uint32_t k = rng.Below(10);
		const uint32_t at = Alloc(16); const uint64_t a = Addr(at ? at : 4), b = Addr(at ? at + 8 : 4);
		if (k < 4) { // WRITE_DATA: dw_num = len - 2 >= 3: control, addr lo, addr hi, 1..8 data
			const uint32_t nd = rng.Range(1, 8);
			Words w = {Hdr(nd + 4, IT_WRITE_DATA)}; // len = nd + 4: header, control, addr lo, addr hi, nd data (the handler takes dw_num - 2 = nd data dwords)
			w.push_back((rng.U32() & 0xfffff0ffu) | 0x100u); // control: DST_SEL (bits 11:8) = 1 (memory), never the trace-register form
			w.push_back(static_cast<uint32_t>(a) & ~3u); w.push_back(static_cast<uint32_t>(a >> 32));
			for (uint32_t i = 0; i < nd; i++) w.push_back(rng.U32());
			return w;
		}
		if (k < 6) { // DMA_DATA, len 7
			uint32_t c1 = rng.U32(), c2 = rng.U32() & 0x03ffffffu;
			c2 |= (rng.Below(4) << 30);
			if (c1 == 0x60000000u) c1 = 0x40000000u;
			return {Hdr(7, IT_DMA_DATA), c1, static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32), static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32), c2};
		}
		if (k < 8) { // COPY_DATA, len 6
			const uint32_t form = rng.Below(4);
			uint32_t control;
			if (form == 0) control = 4u | (1u << 30) | (1u << 8);          // reference clock -> memory (src_sel 9, dst_sel 2), 4 bytes
			else if (form == 1) control = 9u | (2u << 8) | (rng.Chance(50) ? 1u << 16 : 0u); // src_sel 18 (clock), dst_sel 4
			else {                                                          // memory / register source: src_sel 2, 4, 6, 3, 5, 7
				static const uint32_t src_low[] = {1, 2, 3}; const uint32_t sl = src_low[rng.Below(3)];
				control = sl | (rng.Chance(30) ? 1u << 30 : 0u) | ((1 + rng.Below(3)) << 8) | (rng.Chance(30) ? 1u << 16 : 0u);
				if (rng.Chance(50)) control |= 1u << 20;
			}
			Words w = {Hdr(6, IT_COPY_DATA), control, static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32), static_cast<uint32_t>(a) & ~7u, static_cast<uint32_t>(a >> 32)};
			return w;
		}
		if (k < 9) { // ACQUIRE_MEM: 7-dword, 8-dword, and the custom NOP form
			const uint32_t f = rng.Below(3);
			Words w;
			if (f == 0) w.push_back(Hdr(7, IT_ACQUIRE_MEM)); else if (f == 1) w.push_back(Hdr(8, IT_ACQUIRE_MEM)); else w.push_back(Hdr(8, IT_NOP, R_ACQUIRE_MEM));
			const uint32_t n = static_cast<uint32_t>(w[0] >> 16 & 0x3fff) + 1; for (uint32_t i = 0; i < n; i++) w.push_back(rng.U32());
			return w;
		}
		// MEM_SEMAPHORE: len 4, control: (6 signal | 7 wait) << 29 | optional bits 0x00110000
		return {Hdr(4, IT_MEM_SEMAPHORE), static_cast<uint32_t>(a) & ~7u, static_cast<uint32_t>(a >> 32) & 0x3ffffu, ((6u + rng.Below(2)) << 29) | (rng.Chance(50) ? 0x00110000u & rng.U32() : 0u)};
	}
	Words Eop() {
		const uint32_t k = rng.Below(10);
		const uint32_t at = Alloc(8); const uint64_t a = Addr(at ? at : 4);
		const uint32_t lo = static_cast<uint32_t>(a) & ~7u, hi = static_cast<uint32_t>(a >> 32) & 0xffffu;
		if (k < 4) { // EVENT_WRITE_EOP 0xC0044700 (len 6)
			const uint32_t b0 = (rng.U32() & 0x7ffff03fu) | (rng.Below(4) << 25 & 0x06000000u);
			const uint32_t b2 = hi | ((rng.Below(8) & 4u) << 24) | (rng.Below(8) << 29) | (rng.Chance(50) ? 1u << 16 : 0u) | ((rng.Below(5)) << 24 & 0x07000000u);
			return {Hdr(6, IT_EVENT_WRITE_EOP), b0 & ~0x80000000u, lo, b2 & ~0x08000000u, rng.U32(), rng.U32()};
		}
		if (k < 6) { // EVENT_WRITE_EOS 0xC0034802 (len 5, header bit 1 set)
			return {Hdr(5, IT_EVENT_WRITE_EOS) | 2u, rng.U32() & 0x7ffff03fu, lo, hi | (rng.Below(8) << 29) | (rng.Below(5) << 24), rng.U32()};
		}
		// RELEASE_MEM, native 0xC0064900 (len 8) and R_RELEASE_MEM 0xC0061060: body of 7 words
		const uint32_t data_sel_ok[] = {0, 1, 2, 3, 5};
		const uint32_t ds = data_sel_ok[rng.Below(5)], isel = rng.Below(5), rdst = rng.Below(2);
		Words w = {rng.Chance(50) ? Hdr(8, IT_RELEASE_MEM) : Hdr(8, IT_NOP, R_RELEASE_MEM)};
		w.push_back(rng.U32() & 0x0ffff0ffu);                                   // event type / index / GCR
		w.push_back((ds << 29) | (isel << 24) | (rdst << 16));
		w.push_back(lo); w.push_back(static_cast<uint32_t>(a >> 32));           // address (nonzero for data_sel != 0)
		w.push_back(rng.U32()); w.push_back(rng.U32());                          // value
		w.push_back(rng.U32() & 0x07ffffffu);                                   // interrupt context id
		return w;
	}
	Words Event() {
		if (rng.Chance(15)) { const uint32_t at = Alloc(4); const uint64_t a = Addr(at ? at : 4);
			return {Hdr(4, IT_EVENT_WRITE), 0x39u | (rng.Below(8) << 8), static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32)}; }
		uint32_t t = rng.Below(0x40); if (t == 0x39) t = 0x38;
		return {Hdr(2, IT_EVENT_WRITE), t | (rng.Below(8) << 8)};
	}
	Words Wait() {
		const uint32_t k = rng.Below(10);
		if (k < 6) { // WAIT_REG_MEM 32 (len 7) / 64 (len 9), always passing
			const bool w64 = rng.Chance(30);
			const uint32_t at = Alloc(4); const uint32_t off = at ? at : 4;
			const uint64_t a = Addr(off);
			uint64_t mem = st.arena[off]; if (w64) mem |= static_cast<uint64_t>(st.arena[off + 1]) << 32;
			uint64_t mask = w64 ? (static_cast<uint64_t>(rng.U32()) << 32 | rng.U32()) : rng.U32();
			if (!w64) mask &= 0xffffffffull;
			const uint64_t v = mem & mask;
			static const uint32_t pass_fn[] = {0, 3, 5, 2}; // always, ==, >=, <= with ref = value
			const uint32_t fn = pass_fn[rng.Below(4)];
			const uint32_t ctrl = 0x10u | fn | (rng.Chance(30) ? 0x100u : 0u);
			Words w = {w64 ? Hdr(9, IT_WAIT_REG_MEM_64) : Hdr(7, IT_WAIT_REG_MEM), ctrl, static_cast<uint32_t>(a) & ~(w64 ? 7u : 3u), static_cast<uint32_t>(a >> 32) & 0x3ffffu};
			w.push_back(static_cast<uint32_t>(v)); if (w64) w.push_back(static_cast<uint32_t>(v >> 32));
			w.push_back(static_cast<uint32_t>(mask)); if (w64) w.push_back(static_cast<uint32_t>(mask >> 32));
			w.push_back(rng.Below(0x100));
			return w;
		}
		if (k < 8) return {Hdr(7, IT_NOP, R_WAIT_FLIP_DONE), 1, rng.Below(3), 0, 0, 0, 0};
		return {Hdr(2, IT_PFP_SYNC_ME), 0};
	}
	Words Flip() {
		const uint32_t k = rng.Below(10);
		const uint32_t at = Alloc(4); const uint64_t a = Addr(at ? at : 4);
		if (k < 5) return {Hdr(6, IT_NOP, R_FLIP), 1, rng.Below(3), rng.Below(2), rng.U32(), rng.U32() & 0xffffu};
		if (k < 7) return {Hdr(3, IT_NOP), 0x68750777u, 0};
		if (k < 9) return {Hdr(5, IT_NOP), 0x68750778u, static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32), rng.U32()};
		return {Hdr(7, IT_NOP), 0x68750781u, static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32), rng.U32(), rng.Below(64), rng.Below(64)};
	}
	Words Const() {
		const uint32_t k = rng.Below(10);
		if (k < 4) { const uint32_t n = rng.Range(1, 16); Words w = {Hdr(n + 3, IT_WRITE_CONST_RAM), rng.Below(0x2000) * 4}; for (uint32_t i = 0; i <= n; i++) w.push_back(rng.U32());
			w[0] = Hdr(2 + n, IT_WRITE_CONST_RAM); w.resize(2 + n); return w; }
		if (k < 7) { const uint32_t at = Alloc(64); const uint64_t a = Addr(at ? at : 4);
			return {Hdr(5, IT_DUMP_CONST_RAM), rng.Below(0x2000) * 4, rng.Range(1, 64), static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32)}; }
		if (k < 9) return {Hdr(2, IT_INCREMENT_CE_COUNTER), 1};
		return {Hdr(2, IT_INCREMENT_DE_COUNTER), 0};
	}
	Words Stats() { const uint32_t at = Alloc(64); const uint64_t a = Addr(at ? at : 4);
		return {Hdr(5, IT_GET_LOD_STATS), rng.Range(64, 4096), static_cast<uint32_t>(a) & 0xffffffc0u, static_cast<uint32_t>(a >> 32), rng.U32()}; }
	Words Misc() {
		const uint32_t k = rng.Below(10);
		if (k == 0) return {0x80000000u};
		if (k == 1) return {0xffff1000u};
		const uint32_t n = rng.Range(1, 6);
		Words w;
		if (k < 6) { w.push_back(Hdr(n + 1, IT_NOP)); for (uint32_t i = 0; i < n; i++) w.push_back(rng.U32() & 0x0000ffffu | (rng.Below(2) ? 0x1000000u : 0u)); }
		else if (k < 8) { w.push_back(Hdr(n + 1, IT_NOP, R_PUSH_MARKER)); for (uint32_t i = 0; i < n; i++) w.push_back(0x41414141u + (rng.U32() & 0x01010101u)); }
		else if (k < 9) { w.push_back(Hdr(n + 1, IT_NOP, R_POP_MARKER)); for (uint32_t i = 0; i < n; i++) w.push_back(0); }
		else { w.push_back(Hdr(3, IT_NOP)); w.push_back(0x68750004u); w.push_back(0); } // user-data marker (vsharp) NOP
		return w;
	}

	// Simple packet for nested / guarded content: registers, draws, dispatches, writes, markers.
	Words Simple(uint32_t& fam) {
		const uint32_t k = rng.Below(10);
		if (k < 4) { fam = kFamRegs; return RegWrite(); }
		if (k < 6) { fam = kFamDraw; return DrawIndex(); }
		if (k < 7) { fam = kFamDispatch; Words d = Dispatch(); return d; }
		if (k < 8) { fam = kFamMem; Words w = Mem(); return w; }
		if (k < 9) { fam = kFamEvent; return Event(); }
		fam = kFamMisc; return Misc();
	}

	// A leaf buffer of simple packets, placed in the data area. Returns false when the arena is full.
	bool LeafBuffer(uint32_t& off_out, uint32_t& dwords_out) {
		Words b; const uint32_t bi = static_cast<uint32_t>(st.buffers.size());
		st.buffers.push_back({});
		Words local;
		const uint32_t n = rng.Range(1, 12);
		// the position of the buffer is only known after placement: build into a staging area first, add the records afterwards
		struct Rec { Words w; uint32_t fam; }; std::vector<Rec> recs;
		uint32_t total = 0;
		for (uint32_t i = 0; i < n; i++) { uint32_t fam = 0; Words w = Simple(fam); total += static_cast<uint32_t>(w.size()); recs.push_back({std::move(w), fam}); }
		const uint32_t at = Alloc(total);
		if (at == 0) { st.buffers.pop_back(); return false; }
		st.buffers[bi] = {at, total, false};
		for (auto& r : recs) Add(b, bi, at, std::move(r.w), r.fam, false);
		std::memcpy(&st.arena[at], b.data(), b.size() * 4);
		off_out = at; dwords_out = total;
		return true;
	}

	// Flow packets for the root buffer. Returns the packet(s) concatenated; `terminal` set when the packet ends the buffer (chain / branch).
	bool Flow(Words& out, uint32_t& n_pk, bool& terminal, uint32_t& fam_out) {
		terminal = false; n_pk = 1; fam_out = kFamFlow;
		const uint32_t k = rng.Below(10);
		if (k < 4) { // call (control bit 20 clear)
			uint32_t off, dw; if (!LeafBuffer(off, dw)) return false;
			out = {Hdr(4, IT_INDIRECT_BUFFER), static_cast<uint32_t>(Addr(off)), static_cast<uint32_t>(Addr(off) >> 32), dw};
			return true;
		}
		if (k < 5) { out = {Hdr(4, IT_INDIRECT_BUFFER), 0, 0, 0}; // empty call (size 0: a no-op; the address is not read)
			return true; }
		if (k < 7) { // COND_EXEC guarding a run of simple packets
			const uint32_t at = Alloc(4); if (at == 0) return false;
			const uint32_t n = rng.Range(1, 4);
			Words guarded; uint32_t cnt = 0;
			// guarded packets are recorded by the caller; we return them concatenated after the header and fix up the count
			Words w = {Hdr(5, IT_COND_EXEC), static_cast<uint32_t>(Addr(at)) & ~3u, static_cast<uint32_t>(Addr(at) >> 32), 0, 0};
			for (uint32_t i = 0; i < n; i++) { uint32_t fam = 0; Words s = Simple(fam); for (auto v : s) guarded.push_back(v); cnt += static_cast<uint32_t>(s.size()); }
			w[4] = cnt; w.insert(w.end(), guarded.begin(), guarded.end());
			out = std::move(w); n_pk = 1 + n; fam_out = kFamFlow; // recorded as one flow packet followed by n simple ones (see AddFlow)
			return true;
		}
		if (k < 8) { // SET_PREDICATION (len 4): flags, addr lo, addr hi
			const uint32_t at = Alloc(4); if (at == 0) return false;
			const uint32_t flags = (rng.Chance(50) ? 1u << 16 : 3u << 16) | (rng.Chance(50) ? 0x100u : 0u) | (rng.Chance(30) ? 0x1000u : 0u);
			out = {Hdr(4, IT_SET_PREDICATION), flags, static_cast<uint32_t>(Addr(at)) & ~0xfu, static_cast<uint32_t>(Addr(at) >> 32) & 0xffffu};
			return true;
		}
		if (k < 9) { // chain: replaces the current buffer; terminal
			uint32_t off, dw; if (!LeafBuffer(off, dw)) return false;
			out = {Hdr(4, IT_INDIRECT_BUFFER), static_cast<uint32_t>(Addr(off)), static_cast<uint32_t>(Addr(off) >> 32), dw | (1u << 20)};
			terminal = true; return true;
		}
		{ // conditional branch (14 dwords), always chains: terminal
			uint32_t to, td, eo, ed; if (!LeafBuffer(to, td)) return false; if (!LeafBuffer(eo, ed)) return false;
			const uint32_t at = Alloc(4); if (at == 0) return false;
			const uint32_t mode = rng.Range(1, 2), fn = rng.Below(7);
			out = {Hdr(14, IT_INDIRECT_BUFFER), mode | (fn << 8), static_cast<uint32_t>(Addr(at)) & ~7u, static_cast<uint32_t>(Addr(at) >> 32), rng.U32(), rng.U32(), rng.U32(), rng.U32(),
			       static_cast<uint32_t>(Addr(to)), static_cast<uint32_t>(Addr(to) >> 32), td, static_cast<uint32_t>(Addr(eo)), static_cast<uint32_t>(Addr(eo) >> 32), ed};
			terminal = true; return true;
		}
	}

	uint32_t Weight(uint32_t f) const {
		static const uint32_t kDefaultWeights[kNumFamilies] = {
		    // regs, regind, ctx, bases, draw, drawind, disp, mem, eop, event, wait, flow, flip, const, stats, misc
		    30, 4, 3, 5, 18, 5, 6, 6, 5, 3, 3, 5, 1, 2, 1, 4};
		if (!(o.families & (1u << f))) return 0;
		if (f == 11 && !o.allow_flow) return 0;
		return o.weights[f] != 0 ? o.weights[f] : kDefaultWeights[f];
	}
	uint32_t PickFamily() {
		uint32_t tot = 0; for (uint32_t f = 0; f < kNumFamilies; f++) tot += Weight(f);
		if (tot == 0) return 0;
		uint32_t r = rng.Below(tot);
		for (uint32_t f = 0; f < kNumFamilies; f++) { const uint32_t w = Weight(f); if (r < w) return f; r -= w; }
		return 0;
	}

	void Run() {
		Words root;
		const uint32_t target = rng.Range(o.packets_min, o.packets_max);
		uint32_t made = 0;
		bool terminated = false;
		st.buffers.push_back({0, 0, true});
		// recorded packet descriptors for guarded COND_EXEC runs are re-derived by Validate; we record the header packet only here
		while (made < target && root.size() + 64 < kRootRegionDwords && !terminated) {
			const uint32_t f = PickFamily();
			uint32_t fam = 1u << f; Words pk; bool pred = false;
			bool allow_pred = o.predicated && rng.Chance(8);
			switch (f) {
				case 0: pk = RegWrite(); pred = allow_pred; break;
				case 1: { const uint32_t w = rng.Below(3); pk = RegIndirect(w == 0 ? Space::Cx : w == 1 ? Space::Sh : Space::Uc); pred = allow_pred; break; }
				case 2: pk = Context(); break;
				case 3: pk = Bases(); break;
				case 4: pk = DrawIndex(); pred = allow_pred; break;
				case 5: { Words multi; uint32_t n; DrawIndirect(multi, n);
					// a run of n equal packets is n packets back to back; record each
					uint32_t at = 0;
					while (at < multi.size()) { const uint32_t len = ((multi[at] >> 16) & 0x3fff) + 2; Words one(multi.begin() + at, multi.begin() + at + len); Add(root, 0, 0, std::move(one), fam, false); at += len; made++; }
					continue; }
				case 6: pk = Dispatch(); pred = allow_pred; break;
				case 7: pk = Mem(); pred = allow_pred; break;
				case 8: pk = Eop(); pred = allow_pred; break;
				case 9: pk = Event(); pred = allow_pred; break;
				case 10: pk = Wait(); break;
				case 11: { Words fw; uint32_t n; bool term; uint32_t fm;
					if (!Flow(fw, n, term, fm)) continue;
					if (n == 1) { Add(root, 0, 0, std::move(fw), fam, false); made++; terminated = term; continue; }
					// COND_EXEC + its guarded packets: the header packet then the guarded simple packets
					const uint32_t len = ((fw[0] >> 16) & 0x3fff) + 2;
					Words head(fw.begin(), fw.begin() + len); Add(root, 0, 0, std::move(head), fam, false); made++;
					uint32_t at = len;
					while (at < fw.size()) { const uint32_t l2 = (fw[at] >> 30) == 3u && (fw[at] & 0x3fffff00u) != 0x3fff1000u ? ((fw[at] >> 16) & 0x3fff) + 2 : 1; Words one(fw.begin() + at, fw.begin() + at + l2);
						const uint32_t fm2 = FamOf(one); Add(root, 0, 0, std::move(one), fm2, false); at += l2; made++; }
					// at least one packet after the guarded region (the handler requires remaining words beyond it)
					{ Words tail = {Hdr(2, IT_NOP), 0}; Add(root, 0, 0, std::move(tail), kFamMisc, false); made++; }
					continue; }
				case 12: pk = Flip(); break;
				case 13: pk = Const(); break;
				case 14: pk = Stats(); pred = allow_pred; break;
				default: pk = Misc(); break;
			}
			if (pk.empty()) continue; // arena full: skip this draw of the dice
			Add(root, 0, 0, std::move(pk), fam, pred);
			made++;
		}
		// The context stack is balanced by the end of the root (Pop never underflows by construction).
		std::memcpy(&st.arena[0], root.data(), root.size() * 4);
		st.root_dwords = static_cast<uint32_t>(root.size());
		st.buffers[0].dwords = st.root_dwords;
	}

	static uint32_t FamOf(const Words& w) {
		const uint32_t op = (w[0] >> 8) & 0xff;
		switch (op) {
			case IT_SET_CONTEXT_REG: case IT_SET_SH_REG: case IT_SET_UCONFIG_REG: case IT_SET_UCONFIG_REG_INDEX: return kFamRegs;
			case IT_DRAW_INDEX_2: case IT_DRAW_INDEX_OFFSET_2: case IT_DRAW_INDEX_AUTO: case IT_DRAW_INDEX_MULTI_INST: return kFamDraw;
			case IT_DISPATCH_DIRECT: case IT_DISPATCH_INDIRECT: return kFamDispatch;
			case IT_WRITE_DATA: case IT_DMA_DATA: case IT_COPY_DATA: case IT_ACQUIRE_MEM: case IT_MEM_SEMAPHORE: return kFamMem;
			case IT_EVENT_WRITE: return kFamEvent;
			default: return kFamMisc;
		}
	}
};

} // namespace

Stream Generate(const Options& o) {
	Stream st;
	st.seed = o.seed; st.arena_base = o.arena_base;
	st.arena.assign(kArenaDwords, 0);
	Gen g(o, st);
	// data area: deterministic noise (wait words, index data, register values read by the CP)
	Rng noise(o.seed ^ 0xa5a5a5a5deadbeefull);
	for (uint32_t i = kRootRegionDwords; i < kArenaDwords; i++) st.arena[i] = noise.U32();
	g.Run();
	return st;
}

// ---- validator --------------------------------------------------------------------------------------------------------------
namespace {
std::string Fail(const char* what, uint32_t buffer, uint32_t off, uint32_t header) {
	char b[160]; std::snprintf(b, sizeof b, "buffer %u dword %u header 0x%08x: %s", buffer, off, header, what); return b;
}
} // namespace

std::string Validate(const Stream& s) {
	if (s.arena.size() != kArenaDwords || s.buffers.empty() || s.buffers[0].offset != 0 || !s.buffers[0].root) return "malformed stream";
	auto in_arena = [&](uint64_t a, uint64_t bytes) { return a >= s.arena_base && a + bytes <= s.arena_base + 4ull * kArenaDwords; };
	auto at32 = [&](uint32_t i) { return s.arena[i]; };
	uint32_t ctx_depth = 0; // R_CONTEXT_STATE push depth along the root buffer
	for (uint32_t bi = 0; bi < s.buffers.size(); bi++) {
		const BufferRec& b = s.buffers[bi];
		if (b.offset + b.dwords > kArenaDwords) return Fail("buffer outside the arena", bi, 0, 0);
		uint32_t i = 0;
		while (i < b.dwords) {
			const uint32_t base = b.offset + i, h = at32(base), rem = b.dwords - i;
			if (h == 0x80000000u || (h & 0x3fffff00u) == 0x3fff1000u) { i += 1; continue; }
			if ((h >> 30) != 3u) return Fail("not a type-3 packet", bi, i, h);
			const uint32_t len = ((h >> 16) & 0x3fffu) + 2u, op = (h >> 8) & 0xffu, r = (h >> 2) & 0x3fu;
			const uint32_t cmd = h & ~1u; // the handler sees the header without the predicate bit
			if (len < 2 || len > rem) return Fail("packet longer than its buffer", bi, i, h);
			const uint32_t* p = &s.arena[base + 1]; // body
			auto need = [&](bool ok, const char* why) { return ok ? std::string() : Fail(why, bi, i, h); };
			std::string e;
			switch (op) {
				case IT_NOP:
					if (r == 0) { /* any body */ }
					else if (r == R_DISPATCH_RESET) { e = need(cmd == 0xC0001024u, "dispatch reset form"); if (bi == 0) ctx_depth = 0; }
					else if (r == R_WAIT_FLIP_DONE) e = need(cmd == 0xC0051018u, "wait flip done form");
					else if (r == R_PUSH_MARKER || r == R_POP_MARKER) {}
					else if (r == R_ACQUIRE_MEM) e = need(cmd == 0xC0061050u, "acquire mem NOP form");
					else if (r == R_FLIP) e = need(cmd == 0xC004105Cu, "flip form");
					else if (r == R_RELEASE_MEM) e = need(cmd == 0xC0061060u, "release mem NOP form");
					else if (r == R_CONTEXT_STATE) {
						e = need((len == 3 || len == 5) && p[0] <= 3, "context state form");
						if (e.empty()) e = need((h & 1u) == 0, "predicated context state packet");
						if (e.empty()) e = need(bi == 0, "context state packet outside the root buffer");
						if (e.empty()) {
							if (p[0] == 1 || p[0] == 3) { e = need(ctx_depth == 0, "context push with a push outstanding"); ctx_depth = 1; }
							else if (p[0] == 2) { e = need(ctx_depth == 1, "context pop without a push"); ctx_depth = 0; }
						}
					}
					else e = Fail("custom NOP id without a handler", bi, i, h);
					if (r == 0 && (p[0] & 0xffff0000u) == 0x68750000u) {
						const uint32_t tag = p[0];
						if (tag == 0x68750778u) e = need(len >= 5, "flip+label marker too short");
						else if (tag == 0x68750781u) e = need(len >= 7, "flip+interrupt marker too short");
					}
					break;
				case IT_SET_BASE: e = need(len == 4 && (p[0] & 0xf) == 1 && ((cmd >> 1) & 3) <= 1, "set base form"); break;
				case IT_CLEAR_STATE: e = need(cmd == 0xC0001200u && (p[0] & ~0xfu) == 0, "clear state form"); break;
				case IT_INDEX_BUFFER_SIZE: e = need(cmd == 0xC0001300u, "index buffer size form"); break;
				case IT_INDEX_BASE: e = need(cmd == 0xC0012600u, "index base form"); break;
				case IT_INDEX_TYPE: e = need(cmd == 0xC0002A00u && p[0] <= 2, "index type form"); break;
				case IT_NUM_INSTANCES: e = need(cmd == 0xC0002F00u, "num instances form"); break;
				case IT_DISPATCH_DIRECT: e = need(len == 5, "dispatch direct length"); break;
				case IT_DISPATCH_INDIRECT: e = need(cmd == 0xC0011600u || cmd == 0xC0021600u, "dispatch indirect form"); break;
				case IT_SET_PREDICATION: e = need(len >= 4 && (p[0] & ~0x00071100u) == 0 && p[2] <= 0xffffu, "set predication form"); break;
				case IT_COND_EXEC: {
					e = need(len == 5 && (p[0] & 3u) == 0 && p[2] == 0 && (p[0] | p[1]) != 0, "cond exec form");
					if (e.empty()) { const uint32_t cnt = p[3] & 0x3fff; e = need(len + cnt + 1 <= rem, "cond exec guarded region leaves no packet behind it"); }
					break; }
				case IT_DRAW_INDIRECT: case IT_DRAW_INDEX_INDIRECT: e = need(len == 5, "indirect draw length"); break;
				case IT_DRAW_INDIRECT_MULTI: case IT_DRAW_INDEX_INDIRECT_MULTI: e = need(len == 10, "indirect multi draw length"); break;
				case IT_DRAW_INDEX_2: e = need(len == 6 && p[3] <= p[0] && (p[4] & ~0x20u) == 0, "draw index form"); break;
				case IT_DRAW_INDEX_OFFSET_2: e = need(len == 5 && p[2] <= p[0] && (p[3] & ~0x20u) == 0, "draw index offset form"); break;
				case IT_DRAW_INDEX_AUTO: e = need(len == 3 && (p[1] & ~0x22u) == 0, "draw index auto form"); break;
				case IT_DRAW_INDEX_MULTI_INST: e = need(len == 9 && p[6] <= p[3] && (p[7] & ~0xa0u) == 0, "multi inst form"); break;
				case IT_WRITE_DATA: e = need(len >= 5 && !(((p[0] >> 8) & 0xf) == 0 && (p[0] >> 30) == 0), "write data form"); break;
				case IT_MEM_SEMAPHORE: e = need(len == 4 && (p[2] & ~0xe0110000u) == 0 && (p[2] >> 29) >= 6, "mem semaphore form"); break;
				case IT_WAIT_REG_MEM: e = need(len == 7 && (p[0] & 0x10) != 0, "wait reg mem 32 form"); break;
				case IT_WAIT_REG_MEM_64: e = need(len == 9 && (p[0] & 0x10) != 0, "wait reg mem 64 form"); break;
				case IT_INDIRECT_BUFFER:
					if (len == 14) { e = need((p[0] & 3) == 1 || (p[0] & 3) == 2, "branch mode"); if (e.empty()) e = need(((p[0] >> 8) & 7) <= 6, "branch function");
						if (e.empty()) e = need((p[9] & 0xfffff) != 0, "branch then size"); }
					else if (len == 4) { const uint32_t n = p[2] & 0xfffff; if (n != 0) { const uint64_t a = p[0] | static_cast<uint64_t>(p[1]) << 32; e = need(in_arena(a, 4ull * n), "indirect buffer outside the arena"); } }
					else e = Fail("indirect buffer length", bi, i, h);
					break;
				case IT_COPY_DATA: e = need(cmd == Hdr(6, IT_COPY_DATA), "copy data form"); break;
				case IT_PFP_SYNC_ME: e = need(cmd == 0xC0004200u, "pfp sync me form"); break;
				case IT_EVENT_WRITE: e = need(len >= 2 && ((p[0] & 0x3f) != 0x39 || len == 4), "event write form"); break;
				case IT_EVENT_WRITE_EOP: e = need(cmd == 0xC0044700u, "eop form"); break;
				case IT_EVENT_WRITE_EOS: e = need(cmd == 0xC0034802u, "eos form"); break;
				case IT_RELEASE_MEM: e = need(cmd == 0xC0064900u, "release mem form"); break;
				case IT_DMA_DATA: e = need(len == 7, "dma data length"); break;
				case IT_ACQUIRE_MEM: e = need(cmd == 0xC0055800u || cmd == 0xC0065800u, "acquire mem form"); break;
				case IT_SET_SH_REG_INDIRECT: case IT_SET_UCONFIG_REG_INDIRECT: case IT_SET_CONTEXT_REG_INDIRECT: {
					e = need(len == 5, "register list packet length"); if (!e.empty()) break;
					const uint32_t n = p[3] & 0x3fff; const uint64_t a = (p[0] & ~3ull) | static_cast<uint64_t>(p[1]) << 32;
					if (n == 0) break;
					if (!in_arena(a, 8ull * n)) { e = Fail("register list outside the arena", bi, i, h); break; }
					const Space sp = op == IT_SET_CONTEXT_REG_INDIRECT ? Space::Cx : op == IT_SET_SH_REG_INDIRECT ? Space::Sh : Space::Uc;
					const uint32_t nop = sp == Space::Cx ? kCxNop : sp == Space::Sh ? kShNop : kUcNop;
					const uint32_t* list = &s.arena[(a - s.arena_base) / 4];
					for (uint32_t k = 0; k < n && e.empty(); k++) {
						const uint32_t off = list[2 * k];
						if (off == 0xffffffffu || off == nop) continue;
						if (!RegHandled(sp, off, 1)) e = Fail("register list names an unhandled register", bi, i, h);
					}
					break; }
				case IT_SET_CONTEXT_REG: case IT_SET_SH_REG: case IT_SET_UCONFIG_REG: case IT_SET_UCONFIG_REG_INDEX: {
					e = need(len >= 3, "register write length"); if (!e.empty()) break;
					const Space sp = op == IT_SET_CONTEXT_REG ? Space::Cx : op == IT_SET_SH_REG ? Space::Sh : Space::Uc;
					if (sp == Space::Uc && p[0] == 0x242) { e = need(cmd == 0xC0017900u || cmd == 0xC0017A00u, "primitive type form"); if (!e.empty()) break; }
					else if (op == IT_SET_UCONFIG_REG_INDEX) { e = Fail("indexed uconfig write of another register", bi, i, h); break; }
					if (!RegHandled(sp, p[0], len - 2)) e = Fail("register write outside the handled set", bi, i, h);
					break; }
				case IT_WRITE_CONST_RAM: e = need(len >= 3 && (p[0] & 3) == 0 && p[0] <= 0xbffc && len - 2 < 0x3000, "write const ram form"); break;
				case IT_DUMP_CONST_RAM: e = need(cmd == 0xC0038300u && p[1] < 0x3000 && p[0] <= 0xbffc && (p[0] & 3) == 0, "dump const ram form"); break;
				case IT_INCREMENT_CE_COUNTER: e = need(cmd == 0xC0008400u && p[0] == 1, "increment ce form"); break;
				case IT_INCREMENT_DE_COUNTER: e = need(cmd == 0xC0008500u && p[0] == 0, "increment de form"); break;
				case IT_GET_LOD_STATS: e = need(cmd == 0xC0038E00u, "lod stats form"); break;
				default: e = Fail("opcode without a Kyty handler", bi, i, h); break;
			}
			if (!e.empty()) return e;
			i += len;
		}
	}
	return {};
}

std::string Summary(const Stream& s) {
	static const char* const names[kNumFamilies] = {"regs", "regind", "ctx", "bases", "draw", "drawind", "disp", "mem", "eop", "event", "wait", "flow", "flip", "const", "stats", "misc"};
	char b[512]; int n = std::snprintf(b, sizeof b, "seed %llu root %u dw, %zu packets, %zu buffers:", static_cast<unsigned long long>(s.seed), s.root_dwords, s.packets.size(), s.buffers.size());
	for (uint32_t f = 0; f < kNumFamilies && n > 0 && n < 480; f++) n += std::snprintf(b + n, sizeof b - n, " %s=%u", names[f], s.family_count[f]);
	return b;
}

} // namespace Keel::Cp::gen
