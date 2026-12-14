// SPDX-License-Identifier: GPL-2.0-only
#include "graphics/psm/psm_ptrcap_format.h"

#include <compression.h>

#include <cstdio>
#include <cstring>

namespace Libs::Graphics::Psm::PtrCap {

namespace {

struct Out {
	std::vector<uint8_t> v;
	void U32(uint32_t x) { Raw(&x, 4); }
	void U64(uint64_t x) { Raw(&x, 8); }
	void Raw(const void* p, size_t n) {
		const auto* b = static_cast<const uint8_t*>(p);
		v.insert(v.end(), b, b + n);
	}
};

struct In {
	const uint8_t* p;
	size_t         n, at = 0;
	bool           bad = false;
	bool           Has(size_t k) { if (at + k > n) { bad = true; return false; } return true; }
	uint32_t       U32() { uint32_t x = 0; if (Has(4)) { std::memcpy(&x, p + at, 4); at += 4; } return x; }
	uint64_t       U64() { uint64_t x = 0; if (Has(8)) { std::memcpy(&x, p + at, 8); at += 8; } return x; }
	const uint8_t* Take(size_t k) { if (!Has(k)) return nullptr; const uint8_t* r = p + at; at += k; return r; }
};

bool AllZero(const uint8_t* b, size_t n) {
	for (size_t i = 0; i < n; i += 8) {
		uint64_t w;
		std::memcpy(&w, b + i, 8);
		if (w != 0) return false;
	}
	return true;
}

} // namespace

bool Writer::Open(const std::string& path) {
	Close();
	f_ = std::fopen(path.c_str(), "wb");
	if (f_ == nullptr) return false;
	Out h;
	h.Raw("PTRCAP01", 8);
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
	auto* f = static_cast<FILE*>(f_);
	const bool ok = std::fwrite(h.v.data(), 1, h.v.size(), f) == h.v.size() &&
	                (payload.empty() || std::fwrite(payload.data(), 1, payload.size(), f) == payload.size());
	bytes_ += h.v.size() + payload.size();
	return ok;
}

bool Writer::Module(const ModuleRec& m) {
	Out o;
	o.U64(m.key);
	o.U64(m.spirv);
	o.U32(m.flags);
	o.U32(static_cast<uint32_t>(m.name.size()));
	o.Raw(m.name.data(), m.name.size());
	return Record(Kind::Module, o.v);
}

bool Writer::Table(const TableRec& t) {
	Out o;
	o.U64(t.table_gpu);
	o.U64(t.fault_gpu);
	o.U64(t.entries);
	o.U64(t.mapped_pages);
	return Record(Kind::Table, o.v);
}

bool Writer::Page(uint64_t guest, uint64_t entry, const uint8_t* bytes) {
	Out o;
	o.U64(guest);
	o.U64(entry);
	if (AllZero(bytes, PageBytes)) {
		o.U32(0);
		o.U32(PageBytes);
		return Record(Kind::Page, o.v);
	}
	std::vector<uint8_t> comp(PageBytes);
	size_t n = compression_encode_buffer(comp.data(), comp.size(), bytes, PageBytes, nullptr, COMPRESSION_LZFSE);
	if (n == 0 || n >= PageBytes) { // incompressible: raw
		o.U32(PageBytes);
		o.U32(PageBytes);
		o.Raw(bytes, PageBytes);
	} else {
		o.U32(static_cast<uint32_t>(n));
		o.U32(PageBytes);
		o.Raw(comp.data(), n);
	}
	return Record(Kind::Page, o.v);
}

bool Writer::Dispatch(const DispatchRec& d) {
	Out o;
	o.U64(d.key);
	o.U32(d.seq);
	for (uint32_t g: d.groups) o.U32(g);
	for (uint32_t t: d.threads) o.U32(t);
	o.U32(static_cast<uint32_t>(d.push.size()));
	o.U32(static_cast<uint32_t>(d.args.size()));
	o.U64(d.args_gpu);
	o.Raw(d.push.data(), d.push.size() * 4);
	o.Raw(d.args.data(), d.args.size());
	return Record(Kind::Dispatch, o.v);
}

bool Writer::Segments(const std::vector<SegmentRec>& s) {
	Out o;
	o.U32(static_cast<uint32_t>(s.size()));
	for (const auto& x: s) {
		o.U64(x.lo);
		o.U64(x.span);
		o.U64(x.arena_off);
	}
	return Record(Kind::Segments, o.v);
}

bool Writer::Close() {
	if (f_ == nullptr) return true;
	const bool ok = std::fclose(static_cast<FILE*>(f_)) == 0;
	f_ = nullptr;
	return ok;
}

bool Read(const std::string& path, Capture& out, std::string& error, bool* partial) {
	out = {};
	if (partial != nullptr) *partial = false;
	FILE* f = std::fopen(path.c_str(), "rb");
	if (f == nullptr) { error = "cannot open " + path; return false; }
	uint8_t hdr[16];
	if (std::fread(hdr, 1, 16, f) != 16 || std::memcmp(hdr, "PTRCAP01", 8) != 0) { std::fclose(f); error = "not a PTRCAP01 file"; return false; }
	uint32_t version, page;
	std::memcpy(&version, hdr + 8, 4);
	std::memcpy(&page, hdr + 12, 4);
	if (version != 1 || page != PageBytes) { std::fclose(f); error = "unsupported version or page size"; return false; }
	for (;;) {
		uint8_t rh[16];
		const size_t got = std::fread(rh, 1, 16, f);
		if (got == 0) break;
		uint32_t kind;
		uint64_t len;
		std::memcpy(&kind, rh, 4);
		std::memcpy(&len, rh + 8, 8);
		if (got != 16 || len > (1ull << 32)) { if (partial) *partial = true; break; }
		std::vector<uint8_t> payload(len);
		if (len != 0 && std::fread(payload.data(), 1, len, f) != len) { if (partial) *partial = true; break; }
		In in {payload.data(), payload.size()};
		switch (static_cast<Kind>(kind)) {
		case Kind::Module: {
			ModuleRec m;
			m.key = in.U64();
			m.spirv = in.U64();
			m.flags = in.U32();
			const uint32_t n = in.U32();
			if (const uint8_t* s = in.Take(n)) m.name.assign(reinterpret_cast<const char*>(s), n);
			if (!in.bad) out.modules.push_back(std::move(m));
			break;
		}
		case Kind::Table:
			out.table.table_gpu = in.U64();
			out.table.fault_gpu = in.U64();
			out.table.entries = in.U64();
			out.table.mapped_pages = in.U64();
			break;
		case Kind::Page: {
			PageRec p;
			p.guest = in.U64();
			p.entry = in.U64();
			const uint32_t comp = in.U32(), raw = in.U32();
			if (raw != PageBytes) { in.bad = true; break; }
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
		case Kind::Dispatch: {
			DispatchRec d;
			d.key = in.U64();
			d.seq = in.U32();
			for (auto& g: d.groups) g = in.U32();
			for (auto& t: d.threads) t = in.U32();
			const uint32_t np = in.U32(), na = in.U32();
			d.args_gpu = in.U64();
			if (const uint8_t* s = in.Take(size_t{np} * 4)) { d.push.resize(np); std::memcpy(d.push.data(), s, size_t{np} * 4); }
			if (const uint8_t* s = in.Take(na)) d.args.assign(s, s + na);
			if (!in.bad) out.dispatches.push_back(std::move(d));
			break;
		}
		case Kind::Segments: {
			const uint32_t n = in.U32();
			for (uint32_t i = 0; i < n && !in.bad; i++) {
				SegmentRec s;
				s.lo = in.U64();
				s.span = in.U64();
				s.arena_off = in.U64();
				if (!in.bad) out.segments.push_back(s);
			}
			break;
		}
		default:
			break; // a newer record kind: skipped
		}
		if (in.bad) { std::fclose(f); error = "corrupt record of kind " + std::to_string(kind); return false; }
	}
	std::fclose(f);
	return true;
}

} // namespace Libs::Graphics::Psm::PtrCap
