// SPDX-License-Identifier: GPL-2.0-only
// keel_cp decode: see decode.h. Behaviour reference: Kyty's packet loop (graphicsRun.cpp) and the handlers' size checks.
#include "keel/cp/decode.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>

namespace Keel::Cp::decode {
namespace {

constexpr uint8_t Two  = kRowTwo;
constexpr uint8_t Unh  = kRowUnh;
constexpr uint8_t Cond = kRowCond;

constexpr OpRow kRows[] = {
#define KEEL_CP_STD(n, mn, mx, c, h, f) {#n, static_cast<uint8_t>(Pm4::n), -1, mn, mx, Class::c, Handler::h, static_cast<uint8_t>(f)},
#define KEEL_CP_CUSTOM(n, mn, mx, c, h, f) \
	{#n, static_cast<uint8_t>(Pm4::IT_NOP), static_cast<int8_t>(Pm4::n), mn, mx, Class::c, Handler::h, static_cast<uint8_t>(f)},
#include "keel/cp/optable.inc"
#undef KEEL_CP_STD
#undef KEEL_CP_CUSTOM
};
constexpr size_t kRowCount = sizeof(kRows) / sizeof(kRows[0]);

struct Tables {
	std::array<const OpRow*, 256> std {};
	std::array<const OpRow*, Pm4::R_NUM> custom {};
};
constexpr Tables MakeTables() {
	Tables t;
	for (const auto& r : kRows) {
		if (r.r < 0) t.std[r.opcode] = &r;
		else t.custom[static_cast<size_t>(r.r)] = &r;
	}
	return t;
}
constexpr Tables kTables = MakeTables();

} // namespace

std::span<const OpRow> Rows() noexcept { return {kRows, kRowCount}; }
const OpRow* FindOpcode(uint32_t opcode) noexcept { return opcode < 256 ? kTables.std[opcode] : nullptr; }
const OpRow* FindCustom(uint32_t r) noexcept { return r < Pm4::R_NUM ? kTables.custom[r] : nullptr; }

const char* ClassName(Class c) noexcept {
	switch (c) {
		case Class::Filler: return "Filler";
		case Class::State: return "State";
		case Class::Draw: return "Draw";
		case Class::Sync: return "Sync";
		case Class::Wait: return "Wait";
		case Class::Flow: return "Flow";
		case Class::Mem: return "Mem";
	}
	return "?";
}

const char* ReasonName(Reason r) noexcept {
	switch (r) {
		case Reason::Ok: return "ok";
		case Reason::Empty: return "empty";
		case Reason::NotType3: return "not-type3";
		case Reason::UnknownOpcode: return "unknown-opcode";
		case Reason::UnknownCustom: return "unknown-custom-nop";
		case Reason::BodyTooShort: return "body-too-short";
		case Reason::BodyTooLong: return "body-too-long";
		case Reason::BodyWrongSize: return "body-wrong-size";
		case Reason::Truncated: return "truncated";
		case Reason::CondExecOverrun: return "condexec-overrun";
	}
	return "?";
}

Header DecodeHeader(uint32_t h) noexcept {
	Header v;
	v.header      = h;
	v.type        = static_cast<uint8_t>(Pm4::Type(h));
	v.opcode      = static_cast<uint8_t>(Pm4::Opcode(h));
	v.r           = static_cast<uint8_t>(Pm4::CustomId(h));
	v.predicated  = Pm4::Predicated(h);
	v.count       = static_cast<uint16_t>((h >> 16u) & 0x3fffu);
	v.body_words  = Pm4::BodyWords(h);
	v.total_words = v.body_words + 1u;
	return v;
}

Verdict Classify(std::span<const uint32_t> words) noexcept {
	Verdict v;
	if (words.empty()) return v; // Empty
	const uint32_t h = words[0];
	v.view.h         = DecodeHeader(h);
	if (h == Pm4::kFillerType2) {
		v.reason = Reason::Ok; v.kind = Kind::Filler2; v.total_words = 1;
		return v;
	}
	if (v.view.h.type != 3) { v.reason = Reason::NotType3; return v; }
	if (v.view.h.opcode == Pm4::IT_NOP && v.view.h.count == 0x3fffu) { // one-word NOP reservation (Pm4::PacketSizeDw)
		v.reason = Reason::Ok; v.kind = Kind::OneWordNop; v.total_words = 1;
		return v;
	}
	const OpRow* row = FindOpcode(v.view.h.opcode);
	if (row == nullptr) { v.reason = Reason::UnknownOpcode; return v; }
	if (v.view.h.opcode == Pm4::IT_NOP) {
		row = FindCustom(v.view.h.r);
		if (row == nullptr) { v.reason = Reason::UnknownCustom; return v; }
	}
	v.view.row = row;
	const uint32_t body = v.view.h.body_words;
	if (body < row->min_body) { v.reason = Reason::BodyTooShort; return v; }
	if (body > row->max_body) { v.reason = Reason::BodyTooLong; return v; }
	if (!row->SizeOk(body)) { v.reason = Reason::BodyWrongSize; return v; }
	v.total_words = v.view.h.total_words;
	if (v.total_words > words.size()) { v.reason = Reason::Truncated; return v; }
	if ((row->flags & kRowCond) != 0) {
		// Kyty: payload + exec_count must be < the words left (header included).
		const uint32_t exec_count = words[4] & 0x3fffu;
		if (static_cast<uint64_t>(body) + exec_count >= words.size()) { v.reason = Reason::CondExecOverrun; return v; }
	}
	v.reason    = Reason::Ok;
	v.kind      = Kind::Packet;
	v.view.body = words.data() + 1;
	return v;
}

BufferVerdict Validate(std::span<const uint32_t> buffer) noexcept {
	BufferVerdict b;
	size_t pos = 0;
	while (pos < buffer.size()) {
		const Verdict v = Classify(buffer.subspan(pos));
		if (!v.Ok()) {
			b.reason = v.reason;
			b.offset = static_cast<uint32_t>(pos);
			b.header = buffer[pos];
			return b;
		}
		pos += v.total_words;
		b.packets++;
	}
	b.words = static_cast<uint32_t>(pos);
	return b;
}

BadMode ParseBadMode(const char* text) noexcept { return text != nullptr && std::strcmp(text, "exit") == 0 ? BadMode::Exit : BadMode::Abandon; }

BadAction BadPacketPolicy::OnBad(const Verdict& first, const Verdict& reread) noexcept {
	(void)first;
	if (reread.Ok()) {
		reread_.fetch_add(1, std::memory_order_relaxed);
		return BadAction::Resume;
	}
	const uint32_t n = abandoned_.fetch_add(1, std::memory_order_relaxed) + 1;
	if (mode_ == BadMode::Exit || n > max_) return BadAction::Exit;
	return BadAction::Abandon;
}

int FormatBadReport(char* out, size_t cap, const BadReport& rep, std::span<const uint32_t> buffer) noexcept {
	if (cap == 0) return 0;
	out[0] = 0;
	size_t n = 0;
	auto put = [&](const char* fmt, auto... a) {
		if (n + 1 >= cap) return;
		const int w = std::snprintf(out + n, cap - n, fmt, a...);
		if (w > 0) n = std::min(cap - 1, n + static_cast<size_t>(w));
	};
	const uint32_t hdr = rep.offset_words < buffer.size() ? buffer[rep.offset_words] : 0;
	put("[keel-cp] bad packet: %s header=0x%08x offset=0x%05x buffer=0x%016llx level=%u words=%zu\n", ReasonName(rep.reason), hdr,
	    rep.offset_words, static_cast<unsigned long long>(rep.buffer_addr), rep.level, buffer.size());
	const size_t begin = rep.offset_words > 8 ? rep.offset_words - 8 : 0;
	const size_t end   = std::min<size_t>(buffer.size(), static_cast<size_t>(rep.offset_words) + 16);
	for (size_t i = begin; i < end; i++) put("\t%05zx%s %08x\n", i, i == rep.offset_words ? ":" : " ", buffer[i]);
	return static_cast<int>(n);
}

} // namespace Keel::Cp::decode
