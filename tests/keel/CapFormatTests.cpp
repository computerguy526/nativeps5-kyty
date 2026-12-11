// Keel capture format, writer, reader, hash and spec parsing. Standalone:
//   clang++ -std=c++20 -O1 -Isrc -I/opt/homebrew/include tests/keel/CapFormatTests.cpp \
//     -L/opt/homebrew/lib -lzstd -o /tmp/cap_format_tests && /tmp/cap_format_tests
// Synthetic data only. CMake target: keel_cap_format_tests.
#include "keel/cap/capIo.h"
#include "keel/cap/capRecorder.h"
#include "keel/cap/rangeTable.h"

#include "CheckMacros.h"

#include <random>

using namespace Keel::Cap;

static std::vector<uint8_t> Payload(uint32_t seed, size_t n) {
	std::mt19937 g(seed);
	std::vector<uint8_t> v(n);
	for (auto& b : v) {
		b = static_cast<uint8_t>(g());
	}
	return v;
}

static std::vector<uint8_t> Build(int records, size_t chunk, bool compressible, uint32_t seed = 1) {
	Writer w;
	Header h;
	h.abi = 0x10009;
	h.created_unix = 1234567;
	h.frames = 7;
	h.skip = 3;
	w.Open(nullptr, h);
	w.SetChunkTarget(chunk);
	for (int i = 0; i < records; ++i) {
		std::vector<uint8_t> p = compressible ? std::vector<uint8_t>(100 + i % 50, uint8_t(i))
		                                      : Payload(seed + i, 40 + i % 37);
		w.Append(static_cast<Kind>(1 + i % 20), static_cast<uint16_t>(i % 3), p);
	}
	w.Close();
	return w.MemoryData();
}

int main() {
	// ---- Buf / Cur ----
	{
		Buf b;
		b.U8(0xab);
		b.U16(0xbeef);
		b.U32(0xdeadbeefu);
		b.I32(-5);
		b.U64(0x0123456789abcdefull);
		b.I64(-9);
		b.Str("hello");
		b.Bytes(nullptr, 0);
		const uint8_t raw[3] = {1, 2, 3};
		b.Bytes(raw, 3);
		Cur c(b.Data().data(), b.Data().size());
		CHECK(c.U8() == 0xab);
		CHECK(c.U16() == 0xbeef);
		CHECK(c.U32() == 0xdeadbeefu);
		CHECK(c.I32() == -5);
		CHECK(c.U64() == 0x0123456789abcdefull);
		CHECK(c.I64() == -9);
		CHECK(c.Str() == "hello");
		uint32_t n = 99;
		CHECK(c.Bytes(&n) == nullptr || n == 0);
		const uint8_t* p = c.Bytes(&n);
		CHECK(n == 3 && p != nullptr && p[2] == 3);
		CHECK(c.Done() && !c.Bad());
		// little endian on disk, whatever the host
		Buf e;
		e.U32(0x04030201u);
		CHECK(e.Data()[0] == 1 && e.Data()[3] == 4);
	}
	// ---- Cur bounds ----
	{
		const uint8_t d[5] = {1, 2, 3, 4, 5};
		Cur c(d, 5);
		CHECK(c.U32() == 0x04030201u);
		CHECK(!c.Bad());
		CHECK(c.U32() == 0);
		CHECK(c.Bad());
		Cur c2(d, 5);
		uint32_t n;
		CHECK(c2.Bytes(&n) == nullptr && n == 0 && c2.Bad()); // length 0x04030201 > remaining
		Cur c3(d, 0);
		CHECK(c3.Str().empty() && c3.Bad());
	}
	// ---- writer / reader round trip, many chunk sizes, both compressibilities ----
	for (size_t chunk : {size_t(1), size_t(64), size_t(1000), size_t(1) << 20}) {
		for (bool comp : {true, false}) {
			auto bytes = Build(300, chunk, comp);
			Reader r;
			CHECK(r.LoadMemory(bytes));
			CHECK(r.Hdr().abi == 0x10009 && r.Hdr().created_unix == 1234567 &&
			      r.Hdr().frames == 7 && r.Hdr().skip == 3);
			Record rec;
			int i = 0;
			bool ok = true;
			while (r.Next(&rec)) {
				std::vector<uint8_t> want = comp ? std::vector<uint8_t>(100 + i % 50, uint8_t(i))
				                                 : Payload(1 + i, 40 + i % 37);
				ok = ok && rec.kind == static_cast<Kind>(1 + i % 20) && rec.thread == i % 3 &&
				     rec.payload == want;
				++i;
			}
			CHECK(ok);
			CHECK(i == 300);
			CHECK(!r.Truncated());
		}
	}
	// ---- empty capture, header only ----
	{
		Writer w;
		w.Open(nullptr, Header {});
		w.Close();
		Reader r;
		CHECK(r.LoadMemory(w.MemoryData()));
		Record rec;
		CHECK(!r.Next(&rec) && !r.Truncated());
		CHECK(w.MemoryData().size() == kHeaderSize);
	}
	// ---- compressible data really compresses; random data is stored ----
	{
		auto a = Build(500, 1 << 20, true);
		auto b = Build(500, 1 << 20, false);
		size_t rawa = 0, rawb = 0;
		for (int i = 0; i < 500; ++i) {
			rawa += 8 + 100 + i % 50;
			rawb += 8 + 40 + i % 37;
		}
		CHECK(a.size() < rawa / 3);
		CHECK(b.size() <= rawb + kHeaderSize + 64); // stored chunks add only the chunk header
	}
	// ---- truncation: every cut point of a multi-chunk file reads a clean prefix ----
	{
		auto full = Build(60, 700, false);
		int  fulln = 0;
		{
			Reader r;
			r.LoadMemory(full);
			Record rec;
			while (r.Next(&rec)) {
				++fulln;
			}
		}
		CHECK(fulln == 60);
		int  prev = 0;
		bool mono = true, sawtrunc = false;
		for (size_t cut = kHeaderSize; cut < full.size(); cut += 13) {
			std::vector<uint8_t> part(full.begin(), full.begin() + cut);
			Reader r;
			CHECK(r.LoadMemory(part));
			Record rec;
			int n = 0;
			while (r.Next(&rec)) {
				++n;
			}
			mono = mono && n >= prev && n <= fulln;
			prev = n;
			sawtrunc = sawtrunc || r.Truncated();
			// a cut exactly on a chunk boundary is a clean (shorter) file
			if (!r.Truncated()) {
				CHECK(n <= fulln);
			}
		}
		CHECK(mono);
		CHECK(sawtrunc);
	}
	// ---- corruption: flipped byte in a chunk is detected, earlier chunks still read ----
	{
		auto full = Build(60, 700, false);
		auto bad  = full;
		bad[full.size() - 20] ^= 0x40;
		Reader r;
		CHECK(r.LoadMemory(bad));
		Record rec;
		int n = 0;
		while (r.Next(&rec)) {
			++n;
		}
		CHECK(r.Truncated());
		CHECK(n > 0 && n < 60);
	}
	// ---- header validation ----
	{
		auto full = Build(3, 1 << 20, true);
		Reader r;
		CHECK(!r.LoadMemory({}));
		CHECK(!r.LoadMemory(std::vector<uint8_t>(full.begin(), full.begin() + 30)));
		auto badmagic = full;
		badmagic[0] = 'X';
		CHECK(!r.LoadMemory(badmagic));
		CHECK(r.Error() == "not a keel capture");
		auto badver = full;
		badver[8] = 9;
		CHECK(!r.LoadMemory(badver));
		CHECK(r.Error() == "unsupported capture version");
		CHECK(!r.LoadFile("/nonexistent/keel.cap"));
	}
	// ---- an oversized record is refused by the writer ----
	{
		Writer w;
		w.Open(nullptr, Header {});
		CHECK(!w.Append(Kind::Mem, 0, std::vector<uint8_t>(kMaxRecord + 1)));
		CHECK(w.Append(Kind::Mem, 0, std::vector<uint8_t>(16)));
	}
	// ---- file round trip ----
	{
		const char* path = "/private/tmp/keel_cap_format_test.cap";
		Writer w;
		CHECK(w.Open(path, Header {}));
		CHECK(w.Append(Kind::Note, 0, std::vector<uint8_t>{1, 2, 3}));
		CHECK(w.Close());
		Reader r;
		CHECK(r.LoadFile(path));
		Record rec;
		CHECK(r.Next(&rec) && rec.payload.size() == 3);
		std::remove(path);
		Writer bad;
		CHECK(!bad.Open("/nonexistent-dir/x.cap", Header {}));
	}
	// ---- Hash64: deterministic, sensitive to every byte, length and seed ----
	{
		auto d = Payload(5, 1000);
		CHECK(Hash64(d.data(), d.size()) == Hash64(d.data(), d.size()));
		CHECK(Hash64(d.data(), d.size(), 1) != Hash64(d.data(), d.size(), 2));
		bool all_differ = true;
		const uint64_t base = Hash64(d.data(), d.size());
		for (size_t i = 0; i < d.size(); i += 7) {
			auto e = d;
			e[i] ^= 1;
			all_differ = all_differ && Hash64(e.data(), e.size()) != base;
		}
		CHECK(all_differ);
		CHECK(Hash64(d.data(), 999) != Hash64(d.data(), 1000));
		CHECK(Hash64(nullptr, 0) == Hash64(nullptr, 0));
		const uint8_t z8[8] = {}, z9[9] = {};
		CHECK(Hash64(z8, 8) != Hash64(z9, 9)); // trailing zeros count
		// fixed values: the algorithm must never change (digests are compared across builds)
		const uint8_t abc[3] = {'a', 'b', 'c'};
		CHECK(Hash64(abc, 3) == 0x70c17caf146bc467ull);
		std::printf("hash64(abc)=%016llx\n", (unsigned long long)Hash64(abc, 3));
	}
	// ---- spec parsing ----
	{
		Options o;
		CHECK(ParseSpec("a.cap", &o) && o.path == "a.cap" && o.frames == 0 && o.skip == 0);
		CHECK(ParseSpec("a.cap,120", &o) && o.frames == 120 && o.skip == 0);
		CHECK(ParseSpec("/x/y z.cap,5,300", &o) && o.path == "/x/y z.cap" && o.frames == 5 &&
		      o.skip == 300);
		Options p;
		CHECK(!ParseSpec(nullptr, &p));
		CHECK(!ParseSpec("", &p));
		CHECK(!ParseSpec(",5", &p));
		CHECK(!ParseSpec("a,b", &p));
		CHECK(!ParseSpec("a,1,2,3", &p));
		CHECK(!ParseSpec("a,-1", &p));
		CHECK(!ParseSpec("a,99999999999", &p));
		CHECK(!ParseSpec("a,1x", &p));
		CHECK(p.path.empty()); // a refused spec leaves the options alone
	}
	// ---- range table: register replaces, unregister cuts, aliases die on cut ----
	{
		RangeTable t;
		uint8_t a1[1], a2[1];
		t.Register(0x1000, 0x4000, 7, a1);
		uint64_t base;
		const RangeTable::R* r;
		CHECK(t.Find(0x1000, &base, &r) && base == 0x1000 && r->alias == a1);
		CHECK(t.Find(0x4fff, &base, &r));
		CHECK(!t.Find(0x5000, &base, &r));
		CHECK(!t.Find(0xfff, &base, &r));
		t.Cut(0x2000, 0x1000); // middle
		CHECK(t.Count() == 2);
		CHECK(t.Find(0x1000, &base, &r) && r->size == 0x1000 && r->alias == nullptr);
		CHECK(!t.Find(0x2000, &base, &r));
		CHECK(t.Find(0x3000, &base, &r) && base == 0x3000 && r->size == 0x2000 && r->flags == 7);
		t.Register(0x1800, 0x2000, 1, a2); // overlaps both remainders
		CHECK(t.Find(0x1800, &base, &r) && r->alias == a2 && r->size == 0x2000);
		CHECK(t.Find(0x1000, &base, &r) && r->size == 0x800);
		CHECK(t.Find(0x3800, &base, &r) && base == 0x3800 && r->size == 0x1800);
		t.Cut(0, 0x100000);
		CHECK(t.Count() == 0);
		t.Register(0x10, 0, 1, nullptr);
		CHECK(t.Count() == 0); // empty range is nothing
		t.Register(0x1000, 0x1000, 1, a1);
		t.SetFlags(0x1000, 0x1000, 9);
		CHECK(t.Find(0x1000, &base, &r) && r->flags == 9);
	}
	TEST_DONE("keel cap format");
}
