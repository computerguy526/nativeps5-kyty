#ifndef KYTY_GRAPHICS_PSM_OPTIME_H_
#define KYTY_GRAPHICS_PSM_OPTIME_H_

// A diagnostic for NPS5_PSM_LONG_FRAME_MS: running totals (time, count, bytes) of the Metal object work a frame may
// hide: textures and staging buffers made, the scaler's encode, command buffers committed. Off (one load of a flag per
// site) unless the long-frame line is on. Pure: tests/psm/psm_optime_test.cpp.

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>
#include <time.h>

namespace Libs::Graphics::Psm::OpTime {

enum class Op { TextureNew, ScratchNew, StagingNew, ScalerMake, ScalerEncode, CbCommit, UploadFlush, Count };

inline const char* Name(Op op) {
	static constexpr const char* names[] = {"texture make", "scaler texture make", "staging make", "scaler make",
	                                        "scaler encode", "command buffer commit", "upload flush"};
	return names[static_cast<int>(op)];
}

struct Totals {
	std::atomic<uint64_t> ns {0}, count {0}, bytes {0};
};

inline std::atomic<bool>& On() {
	static std::atomic<bool> on {false};
	return on;
}
inline Totals& Of(Op op) {
	static Totals totals[static_cast<int>(Op::Count)];
	return totals[static_cast<int>(op)];
}
inline void Note(Op op, uint64_t ns, uint64_t bytes = 0) {
	auto& t = Of(op);
	t.ns.fetch_add(ns, std::memory_order_relaxed);
	t.count.fetch_add(1, std::memory_order_relaxed);
	t.bytes.fetch_add(bytes, std::memory_order_relaxed);
}

class Scope {
public:
	explicit Scope(Op op) : op_(op), start_(On().load(std::memory_order_relaxed) ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0) {}
	~Scope() {
		if (start_ != 0) Note(op_, clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start_, bytes_);
	}
	void Bytes(uint64_t b) { bytes_ = b; }
	Scope(const Scope&)            = delete;
	Scope& operator=(const Scope&) = delete;

private:
	Op       op_;
	uint64_t start_, bytes_ = 0;
};

// "made: texture make 12x 48.0 MiB, staging make 1x 64.0 MiB" for what grew since `last` (which is brought up to date);
// "" when nothing did.
struct Snapshot {
	uint64_t count[static_cast<int>(Op::Count)] {}, bytes[static_cast<int>(Op::Count)] {}, ns[static_cast<int>(Op::Count)] {};
};
inline std::string Grown(Snapshot& last) {
	std::string out;
	for (int i = 0; i < static_cast<int>(Op::Count); i++) {
		const auto&    t = Of(static_cast<Op>(i));
		const uint64_t c = t.count.load(std::memory_order_relaxed), b = t.bytes.load(std::memory_order_relaxed);
		const uint64_t n = t.ns.load(std::memory_order_relaxed);
		if (c != last.count[i]) {
			char buf[96];
			std::snprintf(buf, sizeof(buf), "%s%s %llux %.1f MiB %.1f ms", out.empty() ? "made: " : ", ", Name(static_cast<Op>(i)),
			              static_cast<unsigned long long>(c - last.count[i]), double(b - last.bytes[i]) / 1048576.0,
			              double(n - last.ns[i]) / 1e6);
			out += buf;
		}
		last.count[i] = c;
		last.bytes[i] = b;
		last.ns[i]    = n;
	}
	return out;
}

} // namespace Libs::Graphics::Psm::OpTime

#endif // KYTY_GRAPHICS_PSM_OPTIME_H_
