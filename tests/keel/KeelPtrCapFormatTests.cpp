// SPDX-License-Identifier: GPL-2.0-only
// NPS5_PSM_PTRCAP file format (psm_ptrcap_format.cpp): round trip of every record kind, zero and incompressible pages,
// 2000 random pages, a truncated tail keeps what was read, foreign and corrupt files are refused. Synthetic data only.
#include "check.h"
#include "graphics/psm/psm_ptrcap_format.h"

#include <cstring>
#include <fstream>
#include <random>

using namespace Libs::Graphics::Psm::PtrCap;

int main() {
	TempDir dir;
	const std::string path = dir.path + "/a.ptrcap";
	std::mt19937_64 rng(3);
	std::vector<std::vector<uint8_t>> pages;
	{
		Writer w;
		CHECK(w.Open(path));
		CHECK(w.Module({0x1234abcd, 0x55, 0x700, "compute_1234abcd"}));
		CHECK(w.Table({0x300000000ull, 0x300800000ull, 12345, 999}));
		for (int i = 0; i < 2000; i++) {
			std::vector<uint8_t> b(PageBytes, 0);
			switch (i % 4) {
			case 0: break; // zero page
			case 1: for (auto& x: b) x = static_cast<uint8_t>(rng()); break; // incompressible
			case 2: std::memset(b.data(), 0x5a, PageBytes); b[7] = static_cast<uint8_t>(i); break; // compressible
			default: for (size_t k = 0; k < 64; k++) b[k * 256] = static_cast<uint8_t>(k + i); break;
			}
			pages.push_back(b);
			CHECK(w.Page(0x1000000000ull + static_cast<uint64_t>(i) * PageBytes, 0x200000000ull + static_cast<uint64_t>(i) * 3 * PageBytes, b.data()));
		}
		DispatchRec d;
		d.key = 0x1234abcd;
		d.seq = 7;
		d.groups[0] = 4; d.groups[1] = 2; d.groups[2] = 1;
		d.threads[0] = 64; d.threads[1] = 1; d.threads[2] = 1;
		d.args_gpu = 0x400000000ull;
		d.push = {1, 2, 3, 4};
		d.args.resize(96);
		for (size_t i = 0; i < d.args.size(); i++) d.args[i] = static_cast<uint8_t>(i * 3);
		CHECK(w.Dispatch(d));
		CHECK(w.Segments({{0x1000000000ull, 0x4000000, 0}, {0x2000000000ull, 0x8000, 0x4000000}}));
		CHECK(w.Close());
		CHECK(w.Bytes() > 0);
	}
	Capture c;
	std::string err;
	bool partial = true;
	CHECK(Read(path, c, err, &partial));
	CHECK(!partial);
	CHECK(c.modules.size() == 1 && c.modules[0].key == 0x1234abcd && c.modules[0].flags == 0x700 && c.modules[0].name == "compute_1234abcd");
	CHECK(c.table.table_gpu == 0x300000000ull && c.table.fault_gpu == 0x300800000ull && c.table.entries == 12345 && c.table.mapped_pages == 999);
	CHECK_EQ(c.pages.size(), 2000u);
	bool same = c.pages.size() == 2000;
	for (size_t i = 0; same && i < c.pages.size(); i++) {
		same &= c.pages[i].guest == 0x1000000000ull + i * PageBytes && c.pages[i].entry == 0x200000000ull + i * 3 * PageBytes;
		if (i % 4 == 0) same &= c.pages[i].zero && c.pages[i].data.empty();
		else same &= !c.pages[i].zero && c.pages[i].data == pages[i];
	}
	CHECK(same);
	CHECK(c.dispatches.size() == 1 && c.dispatches[0].seq == 7 && c.dispatches[0].groups[0] == 4 && c.dispatches[0].threads[0] == 64);
	CHECK(c.dispatches[0].push == std::vector<uint32_t>({1, 2, 3, 4}) && c.dispatches[0].args.size() == 96 && c.dispatches[0].args[10] == 30);
	CHECK(c.dispatches[0].args_gpu == 0x400000000ull);
	CHECK(c.segments.size() == 2 && c.segments[1].arena_off == 0x4000000 && c.segments[0].span == 0x4000000);

	// truncated tail: the records before it are kept, partial is set
	{
		std::ifstream in(path, std::ios::binary);
		std::vector<char> all((std::istreambuf_iterator<char>(in)), {});
		const std::string cut = dir.path + "/cut.ptrcap";
		std::ofstream(cut, std::ios::binary).write(all.data(), static_cast<std::streamsize>(all.size() - 40));
		Capture t;
		bool p = false;
		CHECK(Read(cut, t, err, &p));
		CHECK(p && t.pages.size() == 2000 && t.dispatches.size() == 1 && t.segments.empty());
	}
	// foreign / missing / bad version
	{
		const std::string bad = dir.path + "/bad.ptrcap";
		std::ofstream(bad, std::ios::binary) << "NOTACAPTUREFILE-0123456789";
		Capture t;
		CHECK(!Read(bad, t, err) && !err.empty());
		CHECK(!Read(dir.path + "/missing", t, err));
		std::ifstream in(path, std::ios::binary);
		std::vector<char> all((std::istreambuf_iterator<char>(in)), {});
		all[8] = 9; // version
		std::ofstream(bad, std::ios::binary).write(all.data(), static_cast<std::streamsize>(all.size()));
		CHECK(!Read(bad, t, err));
	}
	// a corrupt compressed page is refused
	{
		std::ifstream in(path, std::ios::binary);
		std::vector<char> all((std::istreambuf_iterator<char>(in)), {});
		// first compressible page record: find "kind 3" records; corrupt the byte after the 40-byte page header of record #3
		size_t off = 16, seen = 0;
		bool hit = false;
		while (off + 16 <= all.size() && !hit) {
			uint32_t kind; uint64_t len;
			std::memcpy(&kind, &all[off], 4);
			std::memcpy(&len, &all[off + 8], 8);
			if (kind == 3 && ++seen == 3) { // page index 2: compressible
				for (size_t k = 0; k < 64; k++) all[off + 16 + 24 + k] = static_cast<char>(0xff);
				hit = true;
			}
			off += 16 + len;
		}
		const std::string bad = dir.path + "/bad2.ptrcap";
		std::ofstream(bad, std::ios::binary).write(all.data(), static_cast<std::streamsize>(all.size()));
		Capture t;
		CHECK(hit && !Read(bad, t, err));
	}
	return Finish("KeelPtrCapFormat");
}
