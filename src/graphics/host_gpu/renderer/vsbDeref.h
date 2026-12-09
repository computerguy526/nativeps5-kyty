// nps5 ryvel (LOCAL diagnostic, default off): the pure parts of KYTY_DRAW_VERIFY_VSB_TRIGGER and
// KYTY_DRAW_VERIFY_VSB_DEREF (renderDraw.cpp VerifyVsbDraw). Header only, unit tested
// (tests/VsbDerefTests.cpp, synthetic data). Never changes rendering.
//
// KYTY_DRAW_VERIFY_VSB_TRIGGER=<file>[:<frames>]: VerifyVsb captures only while armed. A draw that
// finds <file> renames it to <file>.taken and arms that frame and the next <frames> - 1 (default
// 3). KYTY_DRAW_VERIFY_VSB_DEREF=<pool vsb>:<window bytes>[:<max records>[:all]]: the first
// verified VS buffer is read as 16-byte instance records {w0, w1, w2, w3}; record k names two
// 16-byte-row windows of VS buffer <pool vsb>: "cur" at row w0 + lo16(w3) and "prev" at row w1 (a
// skinned mesh's current and previous bone palette). Records whose two windows coincide are skipped
// unless ":all". <pool vsb> may be "@<hex base>": the VS buffer whose base is that guest address
// (the same pool sits at different buffer indices in different programs). Only the draw's own
// instances are read. KYTY_DRAW_VERIFY_VSB_HASHES=<hex>,<hex>,...: more vertex programs verified
// like KYTY_DRAW_VERIFY_VSB's.
#ifndef KYTY_GRAPHICS_HOST_GPU_RENDERER_VSBDEREF_H_
#define KYTY_GRAPHICS_HOST_GPU_RENDERER_VSBDEREF_H_

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace Libs::Graphics::VsbDeref {

inline constexpr uint32_t kMaxWindowBytes = 16 * 1024;
inline constexpr uint32_t kMaxRecords     = 512;
inline constexpr uint32_t kRowBytes       = 16;

struct Request {
	bool     enabled      = false;
	uint32_t pool_index   = 0;
	uint64_t pool_address = 0; // "@<hex>": match the pool by base address instead of index
	uint32_t window_bytes = 0;
	uint32_t max_records  = 64;
	bool     all          = false;
};

// "<pool vsb>:<window bytes>[:<max records>[:all]]"; window bytes rounded down to 16 and clamped to
// 16..16 KiB, records to 1..512. Anything malformed = disabled.
inline Request ParseRequest(const char* v) {
	Request r;
	if (v == nullptr || *v == '\0') return r;
	char*         end          = nullptr;
	uint64_t      pool_address = 0;
	unsigned long pool         = 0;
	if (*v == '@') {
		pool_address = std::strtoull(v + 1, &end, 16);
		if (end == v + 1 || *end != ':' || pool_address == 0) return r;
	} else {
		pool = std::strtoul(v, &end, 10);
		if (end == v || *end != ':' || pool >= 32) return r;
	}
	const char* p     = end + 1;
	const auto  bytes = std::strtoul(p, &end, 0);
	if (end == p || bytes == 0) return r;
	r.pool_index   = static_cast<uint32_t>(pool);
	r.pool_address = pool_address;
	r.window_bytes =
	    std::clamp<uint32_t>(static_cast<uint32_t>(std::min<unsigned long>(bytes, kMaxWindowBytes)),
	                         kRowBytes, kMaxWindowBytes) &
	    ~(kRowBytes - 1u);
	if (*end == ':') {
		p                = end + 1;
		const auto count = std::strtoul(p, &end, 10);
		if (end == p) return Request {};
		r.max_records = std::clamp<uint32_t>(
		    static_cast<uint32_t>(std::min<unsigned long>(count, kMaxRecords)), 1u, kMaxRecords);
		if (*end == ':') {
			if (std::strcmp(end + 1, "all") != 0) return Request {};
			r.all = true;
		} else if (*end != '\0') {
			return Request {};
		}
	} else if (*end != '\0') {
		return Request {};
	}
	r.enabled = true;
	return r;
}

struct Window {
	uint32_t record      = 0;
	uint32_t words[4]    = {};
	uint64_t cur_offset  = 0; // bytes into the pool buffer
	uint64_t prev_offset = 0;
};

// The windows of the first `limit` records in [records, records + bytes) (16 bytes each) whose cur
// and prev windows both lie inside a pool of pool_bytes; distinct ones only unless request.all; at
// most max_records.
inline std::vector<Window> SelectWindows(const uint8_t* records, uint64_t bytes,
                                         uint64_t pool_bytes, const Request& request,
                                         uint64_t limit = UINT64_MAX) {
	std::vector<Window> out;
	if (!request.enabled || records == nullptr) return out;
	const uint64_t n = std::min<uint64_t>(bytes / kRowBytes, limit);
	for (uint64_t k = 0; k < n && out.size() < request.max_records; k++) {
		Window w;
		std::memcpy(w.words, records + k * kRowBytes, kRowBytes);
		w.record      = static_cast<uint32_t>(k);
		w.cur_offset  = (uint64_t {w.words[0]} + (w.words[3] & 0xffffu)) * kRowBytes;
		w.prev_offset = uint64_t {w.words[1]} * kRowBytes;
		if (!request.all && w.cur_offset == w.prev_offset) continue;
		if (w.cur_offset + request.window_bytes > pool_bytes ||
		    w.prev_offset + request.window_bytes > pool_bytes) {
			continue;
		}
		out.push_back(w);
	}
	return out;
}

// Number of 16-byte rows that are equal in a and b (bytes rounded down to rows).
inline uint32_t EqualRows(const uint8_t* a, const uint8_t* b, uint32_t bytes) {
	uint32_t equal = 0;
	for (uint32_t i = 0; i + kRowBytes <= bytes; i += kRowBytes) {
		if (std::memcmp(a + i, b + i, kRowBytes) == 0) equal++;
	}
	return equal;
}

// "<hex>,<hex>,..." -> hashes (malformed items skipped).
inline std::vector<uint64_t> ParseHashList(const char* v) {
	std::vector<uint64_t> out;
	while (v != nullptr && *v != '\0') {
		char*      end = nullptr;
		const auto h   = std::strtoull(v, &end, 16);
		if (end != v && h != 0 && (*end == ',' || *end == '\0')) out.push_back(h);
		const char* comma = std::strchr(v, ',');
		if (comma == nullptr) break;
		v = comma + 1;
	}
	return out;
}

// Byte ring for the download copies: Take(n) returns an offset with n bytes free (wrapping to 0
// when the tail is too short), or UINT64_MAX when n exceeds the ring.
struct Ring {
	uint64_t size = 0;
	uint64_t next = 0;
	uint64_t Take(uint64_t n) {
		if (n == 0 || n > size) return UINT64_MAX;
		if (next + n > size) next = 0;
		const auto at = next;
		next += n;
		return at;
	}
};

// KYTY_DRAW_VERIFY_VSB_TRIGGER "<file>[:<frames>]" (frames 1..64, default 3).
struct Trigger {
	std::string file;
	uint32_t    frames = 3;
};
inline Trigger ParseTrigger(const char* v) {
	Trigger t;
	if (v == nullptr || *v == '\0') return t;
	std::string s(v);
	const auto  colon = s.rfind(':');
	if (colon != std::string::npos && colon + 1 < s.size() &&
	    s.find_first_not_of("0123456789", colon + 1) == std::string::npos) {
		t.frames = std::clamp<uint32_t>(
		    static_cast<uint32_t>(std::strtoul(s.c_str() + colon + 1, nullptr, 10)), 1u, 64u);
		s.resize(colon);
	}
	t.file = s;
	return t;
}

// Arming state: armed for frames [first, first + frames). take() is called when not armed: it
// returns true when the trigger file was there and is now consumed.
struct ArmState {
	int64_t first = -1;
	int64_t last  = -1; // inclusive
};
template <typename TakeFn>
inline bool Armed(ArmState& s, int64_t frame, uint32_t frames, TakeFn&& take) {
	if (s.first >= 0 && frame >= s.first && frame <= s.last) return true;
	if (!take()) return false;
	s.first = frame;
	s.last  = frame + static_cast<int64_t>(frames) - 1;
	return true;
}

} // namespace Libs::Graphics::VsbDeref

#endif
