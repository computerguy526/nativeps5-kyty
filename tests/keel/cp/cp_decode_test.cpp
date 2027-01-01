// SPDX-License-Identifier: GPL-2.0-only
// keel_cp decode tests: header helpers, every opcode row's size rules, fillers, truncation, the named bad-packet cases
// (Rayman header 0xf04ef148), the policy, table completeness against Kyty's handler list and pm4.h (read from the tree),
// and a fuzz run (seed printed; CP_FUZZ_SEED / CP_FUZZ_N to replay or lengthen it).
#include "../check.h"

#include <cstdint>
#include <cstring>
#include <ctime>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "keel/cp/decode.h"
#include "keel/pm4.h"

using namespace Keel::Cp::decode;
namespace P = Keel::Pm4;

static std::vector<uint32_t> MakePacket(const OpRow& row, uint32_t body, bool pred = false) {
	const uint32_t r = row.r < 0 ? 0u : static_cast<uint32_t>(row.r);
	std::vector<uint32_t> w(body + 1u, 0u);
	w[0] = P::MakeType3(row.opcode, body, r, pred);
	return w;
}

static void TestHeaders() {
	CHECK_EQ(P::MakeType3(0x27, 5), 0xc0042700u);
	CHECK_EQ(P::MakeType3(0x10, 7, P::R_RELEASE_MEM), 0xc0061060u);
	CHECK_EQ(P::MakeType3(0x10, 6, P::R_WAIT_FLIP_DONE), 0xc0051018u);
	CHECK_EQ(P::MakeType3(0x10, 5, P::R_FLIP), 0xc004105cu);
	const Header h = DecodeHeader(0xc0061061u);
	CHECK_EQ(h.type, 3);
	CHECK_EQ(h.opcode, 0x10);
	CHECK_EQ(h.r, P::R_RELEASE_MEM);
	CHECK(h.predicated);
	CHECK_EQ(h.body_words, 7u);
	CHECK_EQ(h.total_words, 8u);
}

static void TestTable() {
	std::set<std::string> names;
	std::set<Handler> used;
	for (const OpRow& row : Rows()) {
		CHECK(names.insert(row.name).second);
		CHECK(row.min_body >= 1 && row.min_body <= row.max_body && row.max_body <= P::kMaxBodyWords);
		if (row.opcode == P::IT_NOP) CHECK(row.max_body < P::kMaxBodyWords); // 0x4000 body words is the one-word reservation
		CHECK(row.handler != Handler::None);
		used.insert(row.handler);
		if (row.r < 0) CHECK(FindOpcode(row.opcode) == &row);
		else CHECK(FindCustom(static_cast<uint32_t>(row.r)) == &row);
	}
	for (uint32_t h = 1; h < static_cast<uint32_t>(Handler::Count); h++) CHECK(used.count(static_cast<Handler>(h)) == 1);
	CHECK(FindOpcode(0xF1) == nullptr);
	CHECK(FindCustom(0x3f) == nullptr);
}

static void TestRowSizeRules() {
	for (const OpRow& row : Rows()) {
		auto expect = [&](uint32_t body, bool ok, Reason why) {
			std::vector<uint32_t> w = MakePacket(row, body);
			if ((row.flags & kRowCond) && w.size() > 4) w[4] = 0;
			const Verdict v = Classify(w);
			CHECK_EQ(v.Ok(), ok);
			if (!ok) CHECK(v.reason == why);
			else {
				CHECK_EQ(v.total_words, body + 1u);
				CHECK(v.kind == Kind::Packet);
				if (row.opcode != P::IT_NOP || row.r >= 0) CHECK(v.view.row == &row);
				CHECK(v.view.body == w.data() + 1);
			}
		};
		expect(row.min_body, true, Reason::Ok);
		expect(row.max_body, true, Reason::Ok);
		if (row.min_body > 1) expect(row.min_body - 1, false, Reason::BodyTooShort);
		if (row.max_body < P::kMaxBodyWords && row.opcode != P::IT_NOP) expect(row.max_body + 1, false, Reason::BodyTooLong);
		if ((row.flags & kRowTwo) && row.max_body - row.min_body > 1) expect(row.min_body + 1, false, Reason::BodyWrongSize);
		// predicate bit changes nothing about validity
		std::vector<uint32_t> w = MakePacket(row, row.min_body, true);
		if ((row.flags & kRowCond) && w.size() > 4) w[4] = 0;
		CHECK(Classify(w).Ok());
		// one word short of the packet: truncated, never read past the span
		w = MakePacket(row, row.min_body);
		if ((row.flags & kRowCond) && w.size() > 4) w[4] = 0;
		w.pop_back();
		CHECK(Classify(w).reason == Reason::Truncated);
	}
	// exact sizes of a few rows, from Kyty's cmd_id constants
	auto body_of = [](uint32_t cmd_id) { return P::BodyWords(cmd_id); };
	auto row_for = [](uint32_t cmd_id) {
		const Header h = DecodeHeader(cmd_id);
		return h.opcode == P::IT_NOP ? FindCustom(h.r) : FindOpcode(h.opcode);
	};
	for (uint32_t cmd : {0xc0042700u, 0xc0073a00u, 0xc0032400u, 0xc0082c00u, 0xc0033500u, 0xc0012d00u, 0xc0001200u, 0xC0038300u,
	                     0xC0044700u, 0xC0034802u, 0xc004105cu, 0xc0051018u, 0xc0061050u, 0xC0001024u, 0xc0064900u, 0xc0061060u,
	                     0xc0023900u, 0xc0038e00u, 0xc0021600u, 0xc0011600u}) {
		const OpRow* r = row_for(cmd);
		CHECK(r != nullptr);
		if (r) CHECK(r->SizeOk(body_of(cmd)));
	}
	CHECK(FindOpcode(P::IT_WAIT_REG_MEM)->SizeOk(6));
	CHECK(FindOpcode(P::IT_WAIT_REG_MEM_64)->SizeOk(8));
	CHECK(FindCustom(P::R_PSSR)->min_body == P::kPssrRequestDwords);
}

static void TestFillersAndBuffers() {
	uint32_t f = 0x80000000u;
	Verdict v = Classify({&f, 1});
	CHECK(v.Ok() && v.kind == Kind::Filler2 && v.total_words == 1);
	uint32_t nop1 = 0xffff1000u; // IT_NOP, count 0x3fff: one-word reservation
	v = Classify({&nop1, 1});
	CHECK(v.Ok() && v.kind == Kind::OneWordNop && v.total_words == 1);
	nop1 = 0xffff1003u; // low bits ignored like Kyty's Pm4::PacketSizeDw
	CHECK(Classify({&nop1, 1}).kind == Kind::OneWordNop);
	CHECK(Classify({}).reason == Reason::Empty);
	CHECK(!Classify({}).Bad());
	uint32_t t0 = 0x00001000u, t1 = 0x40001000u, t2 = 0x80000001u;
	CHECK(Classify({&t0, 1}).reason == Reason::NotType3);
	CHECK(Classify({&t1, 1}).reason == Reason::NotType3);
	CHECK(Classify({&t2, 1}).reason == Reason::NotType3);
	uint32_t lone = P::MakeType3(P::IT_DRAW_INDEX_AUTO, 2);
	CHECK(Classify({&lone, 1}).reason == Reason::Truncated); // header as the last word
	// a buffer of packets, ending inside one
	std::vector<uint32_t> b = {0x80000000u};
	for (uint32_t i : {0u, 1u, 2u}) {
		auto p = MakePacket(*FindOpcode(P::IT_SET_CONTEXT_REG), 3 + i);
		b.insert(b.end(), p.begin(), p.end());
	}
	b.push_back(0xffff1000u);
	BufferVerdict bv = Validate(b);
	CHECK(bv.Ok());
	CHECK_EQ(bv.packets, 5u);
	CHECK_EQ(bv.words, b.size());
	b.pop_back();
	b.pop_back(); // now ends inside the last packet
	bv = Validate(b);
	CHECK(bv.reason == Reason::Truncated);
	CHECK_EQ(bv.offset, 1u + 4u + 5u);
	CHECK(Validate({}).Ok());
	// COND_EXEC guard must fit the buffer
	auto ce = MakePacket(*FindOpcode(P::IT_COND_EXEC), 4);
	ce[4] = 10;
	CHECK(Classify(ce).reason == Reason::CondExecOverrun);
	ce.resize(ce.size() + 20, 0x80000000u);
	CHECK(Classify(ce).Ok());
}

static void TestBadHeader_f04ef148() {
	// Rayman: type 3, opcode 0xF1, r 0x12, 12,367 body words. Not a packet.
	const Header h = DecodeHeader(0xf04ef148u);
	CHECK_EQ(h.type, 3);
	CHECK_EQ(h.opcode, 0xF1);
	CHECK_EQ(h.r, 0x12);
	CHECK(!h.predicated);
	CHECK_EQ(h.body_words, 12367u);
	std::vector<uint32_t> small = {0xf04ef148u, 1, 2, 3};
	Verdict v = Classify(small);
	CHECK(v.reason == Reason::UnknownOpcode && v.Bad());
	std::vector<uint32_t> big(12368, 0);
	big[0] = 0xf04ef148u;
	v = Classify(big);
	CHECK(v.reason == Reason::UnknownOpcode); // fits the span, still not a packet
	// inside a buffer: valid packets, then the bad header at an offset
	std::vector<uint32_t> buf = {0x80000000u};
	auto p = MakePacket(*FindOpcode(P::IT_DRAW_INDEX_AUTO), 2);
	buf.insert(buf.end(), p.begin(), p.end());
	buf.push_back(0xf04ef148u);
	buf.resize(buf.size() + 40, 0xdeadbeefu);
	BufferVerdict bv = Validate(buf);
	CHECK(bv.reason == Reason::UnknownOpcode);
	CHECK_EQ(bv.offset, 4u);
	CHECK_EQ(bv.header, 0xf04ef148u);
	CHECK_EQ(bv.packets, 2u);
	// the report names header, offset, buffer address, context
	char out[2048];
	BadReport rep {0x0000000800123400ull, bv.offset, 1, bv.reason};
	const int n = FormatBadReport(out, sizeof(out), rep, buf);
	CHECK(n > 0 && n == static_cast<int>(std::strlen(out)));
	CHECK(std::strstr(out, "f04ef148") != nullptr);
	CHECK(std::strstr(out, "unknown-opcode") != nullptr);
	CHECK(std::strstr(out, "0x0000000800123400") != nullptr);
	char tiny[16];
	CHECK(FormatBadReport(tiny, sizeof(tiny), rep, buf) < 16);
	CHECK_EQ(std::strlen(tiny) < 16, true);
}

static void TestPolicy() {
	const Verdict bad = Classify(std::vector<uint32_t> {0xf04ef148u, 0, 0});
	auto pk = MakePacket(*FindOpcode(P::IT_INDEX_TYPE), 1);
	const Verdict good = Classify(pk);
	CHECK(good.Ok());
	BadPacketPolicy pol;
	CHECK(pol.OnBad(bad, good) == BadAction::Resume);
	CHECK_EQ(pol.Rereads(), 1u);
	CHECK_EQ(pol.Abandoned(), 0u);
	for (int i = 1; i <= 16; i++) CHECK(pol.OnBad(bad, bad) == BadAction::Abandon);
	CHECK_EQ(pol.Abandoned(), 16u);
	CHECK(pol.OnBad(bad, bad) == BadAction::Exit); // the 17th
	BadPacketPolicy ex(BadMode::Exit, 16);
	CHECK(ex.OnBad(bad, bad) == BadAction::Exit);
	CHECK(ex.OnBad(bad, good) == BadAction::Resume);
	CHECK(ParseBadMode("exit") == BadMode::Exit);
	CHECK(ParseBadMode("abandon") == BadMode::Abandon);
	CHECK(ParseBadMode(nullptr) == BadMode::Abandon);
	CHECK(std::strlen(kBadExitName) > 0);
}

// ---- table vs Kyty ----
static std::string Slurp(const std::string& path) {
	std::string s;
	if (FILE* f = std::fopen(path.c_str(), "rb")) {
		char buf[65536];
		size_t n;
		while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) s.append(buf, n);
		std::fclose(f);
	}
	return s;
}

static void TestAgainstKyty() {
	std::string dir;
	if (const char* e = std::getenv("KYTY_GUEST_GPU")) dir = e;
	else {
		dir = __FILE__;
		dir = dir.substr(0, dir.rfind('/')) + "/../../../src/graphics/guest_gpu";
	}
	const std::string pm4  = Slurp(dir + "/pm4.h");
	const std::string disp = Slurp(dir + "/command_processor/pm4Dispatch.cpp");
	if (pm4.empty() || disp.empty()) {
		std::printf("note: Kyty sources not found at %s, table-vs-Kyty check skipped\n", dir.c_str());
		return;
	}
	std::map<std::string, uint32_t> kyty_consts;
	size_t pos = 0;
	while (pos < pm4.size()) {
		size_t e = pm4.find('\n', pos);
		if (e == std::string::npos) e = pm4.size();
		const std::string line = pm4.substr(pos, e - pos);
		pos = e + 1;
		char name[96];
		unsigned val;
		if (std::sscanf(line.c_str(), "constexpr uint32_t %95s = 0x%x;", name, &val) == 2 &&
		    (std::strncmp(name, "IT_", 3) == 0 || std::strncmp(name, "R_", 2) == 0) && std::strcmp(name, "R_NUM") != 0)
			kyty_consts[name] = val;
	}
	CHECK(kyty_consts.size() > 60);
	std::map<std::string, const OpRow*> by_name;
	for (const OpRow& r : Rows()) by_name[r.name] = &r;
	for (const auto& [name, val] : kyty_consts) {
		auto it = by_name.find(name);
		CHECK(it != by_name.end()); // every Kyty opcode / custom id has a row
		if (it == by_name.end()) { std::printf("  missing row: %s\n", name.c_str()); continue; }
		const uint32_t ours = it->second->r < 0 ? it->second->opcode : static_cast<uint32_t>(it->second->r);
		CHECK_EQ(ours, val);
	}
	for (const OpRow& r : Rows()) CHECK(kyty_consts.count(r.name) == 1); // and nothing extra
	// Kyty's handler tables
	std::set<std::string> handled;
	for (const char* key : {"g_cp_op_func[Pm4::", "g_cp_op_custom_func[Pm4::"}) {
		size_t p = 0;
		while ((p = disp.find(key, p)) != std::string::npos) {
			p += std::strlen(key);
			const size_t e = disp.find(']', p);
			const std::string n = disp.substr(p, e - p);
			if (disp.compare(e, 5, "] = C") == 0 || disp.find('=', e) < disp.find(';', e)) handled.insert(n);
		}
	}
	CHECK(handled.size() > 40);
	for (const OpRow& r : Rows()) {
		if (std::strcmp(r.name, "R_ZERO") == 0) continue; // handled inside CpOpNop itself
		const bool kyty = handled.count(r.name) == 1;
		if (kyty != r.KytyHandled()) std::printf("  handler flag mismatch: %s kyty=%d row=%d\n", r.name, kyty, r.KytyHandled());
		CHECK_EQ(kyty, r.KytyHandled());
	}
	for (const std::string& n : handled) CHECK(by_name.count(n) == 1);
}

static void TestFuzz() {
	uint64_t seed = static_cast<uint64_t>(std::time(nullptr));
	if (const char* e = std::getenv("CP_FUZZ_SEED")) seed = std::strtoull(e, nullptr, 0);
	uint64_t n = 1000000;
	if (const char* e = std::getenv("CP_FUZZ_N")) n = std::strtoull(e, nullptr, 0);
	std::printf("cp_decode fuzz: seed=%llu n=%llu (replay with CP_FUZZ_SEED=%llu)\n", (unsigned long long)seed, (unsigned long long)n,
	            (unsigned long long)seed);
	std::mt19937_64 rng(seed);
	uint64_t ok = 0, bad = 0;
	for (uint64_t i = 0; i < n; i++) {
		// exact-size heap blocks so ASan sees any read past the span
		const size_t len = rng() % 40;
		std::vector<uint32_t> v(len);
		for (auto& w : v) w = static_cast<uint32_t>(rng());
		if (len > 0 && (rng() & 3u) != 0) { // bias towards plausible headers
			const OpRow& row = Rows()[rng() % Rows().size()];
			uint32_t body = (rng() & 1u) ? row.min_body : static_cast<uint32_t>(rng() % 20) + 1u;
			v[0]          = P::MakeType3(row.opcode, body, row.r < 0 ? 0u : static_cast<uint32_t>(row.r), (rng() & 1u) != 0);
		}
		const Verdict r = Classify(v);
		if (r.Ok()) {
			CHECK(r.total_words >= 1 && r.total_words <= len);
			ok++;
		} else bad++;
		const BufferVerdict bv = Validate(v);
		CHECK(bv.words <= len);
		if (!bv.Ok()) CHECK(bv.offset < len);
		if (i % 64 == 0) {
			char out[512];
			BadReport rep {rng(), static_cast<uint32_t>(len ? rng() % (len + 3) : 0), 1, Reason::UnknownOpcode};
			CHECK(FormatBadReport(out, sizeof(out), rep, v) < static_cast<int>(sizeof(out)));
		}
	}
	// random headers alone (no body): classification of the header must not depend on reads past the span
	for (uint64_t i = 0; i < n; i++) {
		const uint32_t h = static_cast<uint32_t>(rng());
		const Verdict r = Classify({&h, 1});
		CHECK(!r.Ok() || r.total_words == 1);
	}
	std::printf("cp_decode fuzz: %llu ok packets, %llu rejected\n", (unsigned long long)ok, (unsigned long long)bad);
}

int main() {
	TestHeaders();
	TestTable();
	TestRowSizeRules();
	TestFillersAndBuffers();
	TestBadHeader_f04ef148();
	TestPolicy();
	TestAgainstKyty();
	TestFuzz();
	return Finish("cp_decode_test");
}
