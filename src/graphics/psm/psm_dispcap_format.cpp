// SPDX-License-Identifier: GPL-2.0-only
#include "graphics/psm/psm_dispcap_format.h"

#include <compression.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>

namespace Libs::Graphics::Psm::DispCap {

namespace {

struct Out {
	std::vector<uint8_t> v;
	void U32(uint32_t x) { Raw(&x, 4); }
	void U64(uint64_t x) { Raw(&x, 8); }
	void Raw(const void* p, size_t n) {
		const auto* b = static_cast<const uint8_t*>(p);
		v.insert(v.end(), b, b + n);
	}
	// LZFSE when it pays: u32 comp_len (== raw: stored raw), data. raw_len is written by the caller.
	void Packed(const uint8_t* p, size_t n) {
		std::vector<uint8_t> comp(n + 4096);
		const size_t         c = n == 0 ? 0 : compression_encode_buffer(comp.data(), comp.size(), p, n, nullptr, COMPRESSION_LZFSE);
		if (c == 0 || c >= n) {
			U32(static_cast<uint32_t>(n));
			Raw(p, n);
		} else {
			U32(static_cast<uint32_t>(c));
			Raw(comp.data(), c);
		}
	}
};

struct In {
	const uint8_t* p;
	size_t         n, at = 0;
	bool           bad = false;
	bool           Has(size_t k) {
		if (at + k > n) {
			bad = true;
			return false;
		}
		return true;
	}
	uint32_t U32() {
		uint32_t x = 0;
		if (Has(4)) {
			std::memcpy(&x, p + at, 4);
			at += 4;
		}
		return x;
	}
	uint64_t U64() {
		uint64_t x = 0;
		if (Has(8)) {
			std::memcpy(&x, p + at, 8);
			at += 8;
		}
		return x;
	}
	const uint8_t* Take(size_t k) {
		if (!Has(k)) return nullptr;
		const uint8_t* r = p + at;
		at += k;
		return r;
	}
	// The counterpart of Out::Packed.
	bool Unpack(size_t raw, std::vector<uint8_t>& out) {
		const uint32_t c = U32();
		const uint8_t* d = Take(c);
		if (d == nullptr) return false;
		out.resize(raw);
		if (c == raw) {
			if (raw != 0) std::memcpy(out.data(), d, raw);
			return true;
		}
		if (compression_decode_buffer(out.data(), raw, d, c, nullptr, COMPRESSION_LZFSE) != raw) {
			bad = true;
			return false;
		}
		return true;
	}
};

bool AllZero(const uint8_t* b, size_t n) {
	for (size_t i = 0; i < n; i += 8) {
		uint64_t w;
		std::memcpy(&w, b + i, 8);
		if (w != 0) return false;
	}
	return true;
}

uint32_t FloatBits(float f) {
	uint32_t u;
	std::memcpy(&u, &f, 4);
	return u;
}
float BitsFloat(uint32_t u) {
	float f;
	std::memcpy(&f, &u, 4);
	return f;
}

} // namespace

void SamplerFields::ToAux(uint32_t aux[16]) const {
	const uint32_t v[16] = {min, mag, mip, s, t, r, aniso, normalized, compare, border, reduction, FloatBits(lod_min), FloatBits(lod_max), FloatBits(lod_bias), 0, 0};
	std::memcpy(aux, v, sizeof(v));
}

void SamplerFields::FromAux(const uint32_t aux[16]) {
	min = aux[0], mag = aux[1], mip = aux[2], s = aux[3], t = aux[4], r = aux[5], aniso = aux[6], normalized = aux[7];
	compare = aux[8], border = aux[9], reduction = aux[10];
	lod_min = BitsFloat(aux[11]), lod_max = BitsFloat(aux[12]), lod_bias = BitsFloat(aux[13]);
}

const ModuleRec* Capture::Module(uint64_t hash) const {
	for (const auto& m: modules) {
		if (m.hash == hash) return &m;
	}
	return nullptr;
}

const BindRec* Capture::Bind(uint32_t seq) const {
	for (const auto& b: binds) {
		if (b.seq == seq) return &b;
	}
	return nullptr;
}

const TableRec* Capture::Table(uint32_t seq) const {
	for (const auto& t: tables) {
		if (t.seq == seq) return &t;
	}
	return nullptr;
}

void Capture::PageState(uint32_t seq, bool post, std::vector<std::pair<uint64_t, size_t>>& out) const {
	std::map<uint64_t, size_t> at;
	for (size_t i = 0; i < pages.size(); i++) { // records are in file order: later ones replace earlier ones
		const auto& p = pages[i];
		if (p.seq < seq || (p.seq == seq && (p.phase == Phase::Pre || post))) at[p.guest] = i;
	}
	out.assign(at.begin(), at.end());
}

const ImageRec* Capture::FindImage(uint32_t seq, uint32_t bind, Phase phase) const {
	for (const auto& i: images) {
		if (i.seq == seq && i.bind == bind && i.phase == phase) return &i;
	}
	return nullptr;
}

const BlockRec* Capture::FindBlock(uint32_t seq, uint32_t bind, Phase phase) const {
	for (const auto& b: blocks) {
		if (b.seq == seq && b.bind == bind && b.phase == phase) return &b;
	}
	return nullptr;
}

bool Writer::Open(const std::string& path) {
	Close();
	f_ = std::fopen(path.c_str(), "wb");
	if (f_ == nullptr) return false;
	Out h;
	h.Raw("DISPCAP1", 8);
	h.U32(1);
	h.U32(PageBytes);
	bytes_ = h.v.size();
	return std::fwrite(h.v.data(), 1, h.v.size(), static_cast<FILE*>(f_)) == h.v.size();
}

bool Writer::Record(Kind kind, const std::vector<uint8_t>& payload) {
	if (f_ == nullptr) return false;
	Out h;
	h.U32(static_cast<uint32_t>(kind));
	h.U32(0);
	h.U64(payload.size());
	auto*      f  = static_cast<FILE*>(f_);
	const bool ok = std::fwrite(h.v.data(), 1, h.v.size(), f) == h.v.size() &&
	                (payload.empty() || std::fwrite(payload.data(), 1, payload.size(), f) == payload.size());
	bytes_ += h.v.size() + payload.size();
	return ok;
}

bool Writer::Module(const ModuleRec& m) {
	Out o;
	o.U64(m.hash);
	o.U64(m.key);
	o.U64(m.spirv_digest);
	o.U32(m.flags);
	for (uint32_t w: m.workgroup) o.U32(w);
	o.U32(static_cast<uint32_t>(m.spirv.size()));
	o.Raw(m.spirv.data(), m.spirv.size() * 4);
	return Record(Kind::Module, o.v);
}

bool Writer::Dispatch(const DispatchRec& d) {
	Out o;
	o.U32(d.seq);
	o.U64(d.hash);
	o.U64(d.present);
	o.U32(d.index);
	for (uint32_t g: d.groups) o.U32(g);
	for (uint32_t t: d.threads) o.U32(t);
	o.U32(d.indirect);
	o.U32(d.lds_dwords);
	for (uint32_t b: d.budget) o.U32(b);
	o.U32(static_cast<uint32_t>(d.push.size()));
	o.Raw(d.push.data(), d.push.size() * 4);
	return Record(Kind::Dispatch, o.v);
}

bool Writer::Bind(const BindRec& b) {
	Out o;
	o.U32(b.seq);
	o.U32(static_cast<uint32_t>(b.entries.size()));
	for (const auto& e: b.entries) {
		o.U32(e.kind);
		o.U32(e.element);
		o.U32(static_cast<uint32_t>(e.what));
		o.U32(e.flags);
		o.U64(e.guest);
		o.U64(e.bytes);
		o.Raw(e.aux, sizeof(e.aux));
	}
	return Record(Kind::Bind, o.v);
}

bool Writer::Page(uint32_t seq, Phase phase, uint64_t guest, const uint8_t* bytes) {
	Out o;
	o.U32(seq);
	o.U32(static_cast<uint32_t>(phase));
	o.U64(guest);
	if (AllZero(bytes, PageBytes)) {
		o.U32(0);
		o.U32(PageBytes);
		return Record(Kind::Page, o.v);
	}
	Out body;
	body.Packed(bytes, PageBytes);
	uint32_t comp;
	std::memcpy(&comp, body.v.data(), 4);
	o.U32(comp);
	o.U32(PageBytes);
	o.Raw(body.v.data() + 4, body.v.size() - 4);
	return Record(Kind::Page, o.v);
}

bool Writer::Image(const ImageRec& i) {
	Out o;
	o.U32(i.seq);
	o.U32(static_cast<uint32_t>(i.phase));
	for (uint32_t v: {i.bind, i.type, i.format, i.w, i.h, i.d, i.mips, i.slices, i.usage, 0u}) o.U32(v);
	o.U64(i.data.size());
	o.Packed(i.data.data(), i.data.size());
	return Record(Kind::Image, o.v);
}

bool Writer::Block(const BlockRec& b) {
	Out o;
	o.U32(b.seq);
	o.U32(static_cast<uint32_t>(b.phase));
	o.U32(b.bind);
	o.U32(static_cast<uint32_t>(b.data.size()));
	o.Raw(b.data.data(), b.data.size());
	return Record(Kind::Block, o.v);
}

bool Writer::Table(const TableRec& t) {
	Out o;
	o.U32(t.seq);
	o.U32(static_cast<uint32_t>(t.entries.size()));
	for (const auto& [g, e]: t.entries) {
		o.U64(g);
		o.U64(e);
	}
	return Record(Kind::Table, o.v);
}

bool Writer::Note(uint32_t seq, const std::string& text) {
	Out o;
	o.U32(seq);
	o.Raw(text.data(), text.size());
	return Record(Kind::Note, o.v);
}

bool Writer::Close() {
	if (f_ == nullptr) return true;
	const bool ok = std::fclose(static_cast<FILE*>(f_)) == 0;
	f_            = nullptr;
	return ok;
}

bool Read(const std::string& path, Capture& out, std::string& error, bool* partial) {
	out = {};
	if (partial != nullptr) *partial = false;
	FILE* f = std::fopen(path.c_str(), "rb");
	if (f == nullptr) {
		error = "cannot open " + path;
		return false;
	}
	uint8_t hdr[16];
	if (std::fread(hdr, 1, 16, f) != 16 || std::memcmp(hdr, "DISPCAP1", 8) != 0) {
		std::fclose(f);
		error = "not a DISPCAP1 file";
		return false;
	}
	uint32_t version, page;
	std::memcpy(&version, hdr + 8, 4);
	std::memcpy(&page, hdr + 12, 4);
	if (version != 1 || page != PageBytes) {
		std::fclose(f);
		error = "unsupported version or page size";
		return false;
	}
	for (;;) {
		uint8_t      rh[16];
		const size_t got = std::fread(rh, 1, 16, f);
		if (got == 0) break;
		uint32_t kind;
		uint64_t len;
		std::memcpy(&kind, rh, 4);
		std::memcpy(&len, rh + 8, 8);
		if (got != 16 || len > (1ull << 33)) {
			if (partial) *partial = true;
			break;
		}
		std::vector<uint8_t> payload(len);
		if (len != 0 && std::fread(payload.data(), 1, len, f) != len) {
			if (partial) *partial = true;
			break;
		}
		In in {payload.data(), payload.size()};
		switch (static_cast<Kind>(kind)) {
			case Kind::Module: {
				ModuleRec m;
				m.hash         = in.U64();
				m.key          = in.U64();
				m.spirv_digest = in.U64();
				m.flags        = in.U32();
				for (auto& w: m.workgroup) w = in.U32();
				const uint32_t n = in.U32();
				if (const uint8_t* s = in.Take(size_t {n} * 4)) {
					m.spirv.resize(n);
					std::memcpy(m.spirv.data(), s, size_t {n} * 4);
				}
				if (!in.bad) out.modules.push_back(std::move(m));
				break;
			}
			case Kind::Dispatch: {
				DispatchRec d;
				d.seq     = in.U32();
				d.hash    = in.U64();
				d.present = in.U64();
				d.index   = in.U32();
				for (auto& g: d.groups) g = in.U32();
				for (auto& t: d.threads) t = in.U32();
				d.indirect   = in.U32();
				d.lds_dwords = in.U32();
				for (auto& b: d.budget) b = in.U32();
				const uint32_t np = in.U32();
				if (const uint8_t* s = in.Take(size_t {np} * 4)) {
					d.push.resize(np);
					std::memcpy(d.push.data(), s, size_t {np} * 4);
				}
				if (!in.bad) out.dispatches.push_back(std::move(d));
				break;
			}
			case Kind::Bind: {
				BindRec b;
				b.seq            = in.U32();
				const uint32_t n = in.U32();
				for (uint32_t i = 0; i < n && !in.bad; i++) {
					BindEntry e;
					e.kind    = in.U32();
					e.element = in.U32();
					e.what    = static_cast<BindWhat>(in.U32());
					e.flags   = in.U32();
					e.guest   = in.U64();
					e.bytes   = in.U64();
					if (const uint8_t* s = in.Take(sizeof(e.aux))) std::memcpy(e.aux, s, sizeof(e.aux));
					b.entries.push_back(e);
				}
				if (!in.bad) out.binds.push_back(std::move(b));
				break;
			}
			case Kind::Page: {
				PageRec p;
				p.seq                 = in.U32();
				p.phase               = static_cast<Phase>(in.U32());
				p.guest               = in.U64();
				const uint32_t comp   = in.U32();
				const uint32_t raw    = in.U32();
				if (raw != PageBytes) {
					in.bad = true;
					break;
				}
				if (comp == 0) {
					p.zero = true;
				} else if (const uint8_t* d = in.Take(comp)) {
					p.data.resize(PageBytes);
					if (comp == PageBytes) {
						std::memcpy(p.data.data(), d, PageBytes);
					} else if (compression_decode_buffer(p.data.data(), PageBytes, d, comp, nullptr, COMPRESSION_LZFSE) != PageBytes) {
						in.bad = true;
					}
				}
				if (!in.bad) out.pages.push_back(std::move(p));
				break;
			}
			case Kind::Image: {
				ImageRec i;
				i.seq   = in.U32();
				i.phase = static_cast<Phase>(in.U32());
				for (uint32_t* v: {&i.bind, &i.type, &i.format, &i.w, &i.h, &i.d, &i.mips, &i.slices, &i.usage}) *v = in.U32();
				(void)in.U32();
				const uint64_t raw = in.U64();
				if (raw > (1ull << 32)) {
					in.bad = true;
					break;
				}
				in.Unpack(raw, i.data);
				if (!in.bad) out.images.push_back(std::move(i));
				break;
			}
			case Kind::Block: {
				BlockRec b;
				b.seq            = in.U32();
				b.phase          = static_cast<Phase>(in.U32());
				b.bind           = in.U32();
				const uint32_t n = in.U32();
				if (const uint8_t* s = in.Take(n)) b.data.assign(s, s + n);
				if (!in.bad) out.blocks.push_back(std::move(b));
				break;
			}
			case Kind::Table: {
				TableRec t;
				t.seq            = in.U32();
				const uint32_t n = in.U32();
				t.entries.reserve(n);
				for (uint32_t i = 0; i < n && !in.bad; i++) {
					const uint64_t g = in.U64();
					const uint64_t e = in.U64();
					t.entries.emplace_back(g, e);
				}
				if (!in.bad) out.tables.push_back(std::move(t));
				break;
			}
			case Kind::Note: {
				NoteRec n;
				n.seq = in.U32();
				n.text.assign(reinterpret_cast<const char*>(payload.data()) + in.at, payload.size() - std::min(payload.size(), in.at));
				if (!in.bad) out.notes.push_back(std::move(n));
				break;
			}
			default: break; // a newer record kind: skipped
		}
		if (in.bad) {
			std::fclose(f);
			error = "corrupt record of kind " + std::to_string(kind);
			return false;
		}
	}
	std::fclose(f);
	return true;
}

std::vector<std::pair<uint64_t, uint32_t>> ParseKernels(const char* text, uint32_t fallback) {
	std::vector<std::pair<uint64_t, uint32_t>> out;
	if (text == nullptr) return out;
	const char* p = text;
	while (*p != 0) {
		while (*p == ',' || *p == ' ') p++;
		if (*p == 0) break;
		char*          end  = nullptr;
		const uint64_t hash = std::strtoull(p, &end, 16);
		bool           ok   = end != p && end - p <= 16;
		uint32_t       n    = fallback;
		p                   = end;
		if (*p == ':') {
			const long v = std::strtol(p + 1, &end, 10);
			ok &= end != p + 1 && v > 0;
			n = v > 0 ? static_cast<uint32_t>(v) : n;
			p = end;
		}
		if (*p != 0 && *p != ',') { // garbage: skip the item
			ok = false;
			while (*p != 0 && *p != ',') p++;
		}
		if (ok && hash != 0) out.emplace_back(hash, n);
	}
	return out;
}

std::set<uint64_t> ParsePresents(const char* text) {
	std::set<uint64_t> out;
	if (text == nullptr) return out;
	for (const char* p = text; *p != 0;) {
		char*                    end = nullptr;
		const unsigned long long v   = std::strtoull(p, &end, 10);
		if (end == p) {
			p++;
			continue;
		}
		out.insert(v);
		p = end;
	}
	return out;
}

bool SpreadPick(uint32_t k, uint32_t want, uint32_t expected) {
	if (want == 0) return false;
	if (expected <= want) return k < want;
	// sample i is the dispatch floor(i * expected / want), i < want
	const uint64_t i = (uint64_t {k} * want + expected - 1) / expected; // the first sample at or after k
	return i < want && i * expected / want == k;
}

uint64_t PageDigest(const uint8_t* bytes) {
	uint64_t h = 0xcbf29ce484222325ull;
	for (size_t i = 0; i < PageBytes; i += 8) {
		uint64_t w;
		std::memcpy(&w, bytes + i, 8);
		h = (h ^ w) * 0x100000001b3ull;
		h ^= h >> 29;
	}
	return h;
}

namespace {
// Bytes per texel (or per 4x4 block, negative = block-compressed) of the MTLPixelFormat values (Metal headers' numbers, so
// the format code needs no Metal).
int TexelOf(uint32_t f) {
	switch (f) {
		case 1: case 10: case 11: case 12: case 13: case 14: return 1;                 // A8, R8 family
		case 20: case 22: case 23: case 24: case 25: case 30: case 31: case 32: case 33: case 34:
		case 40: case 41: case 42: case 43: return 2;                                    // R16, RG8, B5G6R5...
		case 53: case 54: case 55: case 60: case 62: case 63: case 64: case 65: case 70: case 71: case 72: case 73: case 74:
		case 80: case 81: case 90: case 91: case 92: case 93: case 94: return 4;          // R32, RG16, RGBA8, BGRA8, RGB10A2, RG11B10F, RGB9E5
		case 103: case 104: case 105: case 110: case 112: case 113: case 114: case 115: return 8; // RG32, RGBA16
		case 123: case 124: case 125: return 16;                                           // RGBA32
		case 252: return 4;                                                                // Depth32Float
		case 250: return 2;                                                                // Depth16Unorm
		case 552: case 553: return 8;                                                      // BGRA10_XR
		case 554: case 555: return 4;                                                      // BGR10_XR
		case 130: case 131: return -8;                                                     // BC1
		case 132: case 133: case 134: case 135: return -16;                                // BC2, BC3
		case 140: case 141: return -8;                                                     // BC4
		case 142: case 143: case 150: case 151: case 152: case 153: return -16;            // BC5, BC6H, BC7
		default: return 0;
	}
}
} // namespace

uint32_t RowBytes(uint32_t format, uint32_t w) {
	const int t = TexelOf(format);
	if (t > 0) return static_cast<uint32_t>(t) * w;
	if (t < 0) return static_cast<uint32_t>(-t) * ((w + 3) / 4);
	return 0;
}

uint32_t Rows(uint32_t format, uint32_t h) {
	return TexelOf(format) < 0 ? (h + 3) / 4 : h;
}

} // namespace Libs::Graphics::Psm::DispCap
