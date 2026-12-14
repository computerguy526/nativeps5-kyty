// SPDX-License-Identifier: GPL-2.0-only
// Keel capture format v1 (workstream keelcap). A capture is a recording of everything that crosses
// the KytyGpuApi edge (hybrid/kytyGpuApi.h, ABI 1.x): the table calls, the routed exports with
// their raw argument registers, the PM4 words submitted, memory notifications, what the library
// asked of the host (callbacks) and guest bytes the front end read. Captures are GAME DATA: local
// files only, never in git.
//
// File = header (64 bytes) + chunks. A chunk is independently zstd-compressed, so a capture whose
// process died is readable up to its last whole chunk. A chunk's payload is a sequence of records:
//   u16 kind, u16 thread, u32 length, payload[length]        (little endian)
// `thread` is a small index in order of first appearance (0 = the first thread seen); the records
// are in one global order (the recorder's lock order).
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace Keel::Cap {

inline constexpr char     kMagic[8]      = {'K', 'E', 'E', 'L', 'C', 'A', 'P', '1'};
inline constexpr uint32_t kVersion       = 1;
inline constexpr uint32_t kHeaderSize    = 64;
inline constexpr uint32_t kChunkMagic    = 0x4b4e4843u; // "CHNK"
inline constexpr uint32_t kChunkHdrSize  = 16;
inline constexpr uint32_t kRecordHdrSize = 8;
inline constexpr uint32_t kMaxRecord     = 64u << 20; // a record above this is a corrupt file
inline constexpr uint32_t kMaxChunk      = 256u << 20;

enum class Kind : uint16_t {
	Init          = 1,  // abi, host callbacks size, pointer_mode, host info, build, NID table
	StartGraphics = 2,  // result
	Shutdown      = 3,
	GuestReady    = 4,  // result
	Register      = 5,  // base size flags has_alias result
	Unregister    = 6,  // base size result
	Invalidate    = 7,  // base size result
	Protect       = 8,  // base size flags result
	Discard       = 9,  // base size result
	SubmitDcb     = 10, // addr dw_num flags result words
	SubmitAcb     = 11, // queue addr dw_num flags result words
	Fault         = 12, // addr is_write result
	Call          = 13, // index x0..x7 stack[8] d0..d7 (an export reached through the thunks)
	Frame         = 14, // frame number (a frame marker call completed)
	Mem           = 15, // addr bytes (guest bytes the front end read, or a start-of-window dump)
	HostQuery     = 16, // addr result base size flags has_alias
	HostAddEvent  = 17, // equeue kind ident udata result
	HostDelEvent  = 18, // equeue kind ident result
	HostDeliver   = 19, // kind ident data
	HostProtect   = 20, // addr size watch result
	HostRunMain   = 21, // wait result
	HostCallGuest = 22, // function args[6] result
	HostExit      = 23, // code
	HostLog       = 24, // level text
	Note          = 25, // text
	End           = 26, // records frames dropped
	Digest        = 27, // frame hash (the render-trace digest of a frame, stored for comparison)
};

inline const char* KindName(uint16_t k) {
	static const char* const names[] = {
	    "?",          "Init",         "StartGraphics", "Shutdown",      "GuestReady",
	    "Register",   "Unregister",   "Invalidate",    "Protect",       "Discard",
	    "SubmitDcb",  "SubmitAcb",    "Fault",         "Call",          "Frame",
	    "Mem",        "HostQuery",    "HostAddEvent",  "HostDelEvent",  "HostDeliver",
	    "HostProtect", "HostRunMain", "HostCallGuest", "HostExit",      "HostLog",
	    "Note",       "End",          "Digest"};
	return k < sizeof(names) / sizeof(names[0]) ? names[k] : "?";
}

struct Header {
	uint32_t version       = kVersion;
	uint32_t abi           = 0; // KYTY_GPU_ABI_VERSION of the recorded library
	uint32_t flags         = 0;
	uint64_t created_unix  = 0; // 0 when unknown (kept as given so a replay can reproduce the file)
	uint32_t frames        = 0; // frames requested (0 = unlimited)
	uint32_t skip          = 0; // frames skipped before the window opened
};

// ---- little-endian payload builder / cursor ----
class Buf {
public:
	void U8(uint8_t v) { d_.push_back(v); }
	void U16(uint16_t v) { Raw(v); }
	void U32(uint32_t v) { Raw(v); }
	void I32(int32_t v) { Raw(static_cast<uint32_t>(v)); }
	void U64(uint64_t v) { Raw(v); }
	void I64(int64_t v) { Raw(static_cast<uint64_t>(v)); }
	void Bytes(const void* p, uint32_t n) {
		U32(n);
		if (n != 0) {
			const auto* b = static_cast<const uint8_t*>(p);
			d_.insert(d_.end(), b, b + n);
		}
	}
	void Str(const char* s) { Bytes(s, s != nullptr ? static_cast<uint32_t>(std::strlen(s)) : 0); }
	const std::vector<uint8_t>& Data() const { return d_; }
	std::vector<uint8_t>&       Data() { return d_; }
	void                        Clear() { d_.clear(); }

private:
	template <class T> void Raw(T v) {
		for (unsigned i = 0; i < sizeof(T); ++i) {
			d_.push_back(static_cast<uint8_t>(static_cast<uint64_t>(v) >> (8u * i)));
		}
	}
	std::vector<uint8_t> d_;
};

class Cur {
public:
	Cur(const uint8_t* p, size_t n) : p_(p), n_(n) {}
	uint8_t  U8() { return static_cast<uint8_t>(Raw(1)); }
	uint16_t U16() { return static_cast<uint16_t>(Raw(2)); }
	uint32_t U32() { return static_cast<uint32_t>(Raw(4)); }
	int32_t  I32() { return static_cast<int32_t>(U32()); }
	uint64_t U64() { return Raw(8); }
	int64_t  I64() { return static_cast<int64_t>(U64()); }
	// A length-prefixed byte string; the pointer stays valid as long as the record does.
	const uint8_t* Bytes(uint32_t* n) {
		*n = U32();
		if (bad_ || *n > n_ - pos_) {
			bad_ = true;
			*n   = 0;
			return nullptr;
		}
		const uint8_t* r = p_ + pos_;
		pos_ += *n;
		return r;
	}
	std::string Str() {
		uint32_t       n = 0;
		const uint8_t* b = Bytes(&n);
		return b != nullptr ? std::string(reinterpret_cast<const char*>(b), n) : std::string();
	}
	bool Bad() const { return bad_; }
	bool Done() const { return !bad_ && pos_ == n_; }

private:
	uint64_t Raw(unsigned bytes) {
		if (bad_ || bytes > n_ - pos_) {
			bad_ = true;
			return 0;
		}
		uint64_t v = 0;
		for (unsigned i = 0; i < bytes; ++i) {
			v |= static_cast<uint64_t>(p_[pos_ + i]) << (8u * i);
		}
		pos_ += bytes;
		return v;
	}
	const uint8_t* p_;
	size_t         n_;
	size_t         pos_ = 0;
	bool           bad_ = false;
};

struct Record {
	Kind                 kind   = Kind::Note;
	uint16_t             thread = 0;
	std::vector<uint8_t> payload;
	Cur                  Reader() const { return Cur(payload.data(), payload.size()); }
};

// A 64-bit hash of a byte range (fixed algorithm, byte order independent of the host): used for
// the guest-read dedupe and by the render-trace digest. Not cryptographic.
inline uint64_t Hash64(const void* data, size_t n, uint64_t seed = 0) {
	const auto*    p = static_cast<const uint8_t*>(data);
	uint64_t       h = 0x9e3779b97f4a7c15ull ^ (seed * 0xff51afd7ed558ccdull) ^ n;
	size_t         i = 0;
	auto           mix = [](uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ull;
        x ^= x >> 33;
        return x;
	};
	for (; i + 8 <= n; i += 8) {
		uint64_t w = 0;
		for (unsigned b = 0; b < 8; ++b) {
			w |= static_cast<uint64_t>(p[i + b]) << (8u * b);
		}
		h = mix(h ^ w) + 0x9e3779b97f4a7c15ull;
	}
	uint64_t tail = 0;
	for (unsigned b = 0; i + b < n; ++b) {
		tail |= static_cast<uint64_t>(p[i + b]) << (8u * b);
	}
	return mix(h ^ tail ^ (static_cast<uint64_t>(n) << 56));
}

} // namespace Keel::Cap
