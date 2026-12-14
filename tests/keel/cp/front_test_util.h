// SPDX-License-Identifier: GPL-2.0-only
// Shared helpers of the keel_cp front tests: an op-collecting sink, a host-memory guest reader (guest address == host address, the
// front's bias is 0 in tests), packet builders in the form of Kyty's KYTY_PM4(len, op, r).
#ifndef KEEL_CP_FRONT_TEST_UTIL_H_
#define KEEL_CP_FRONT_TEST_UTIL_H_

#include <cstdint>
#include <cstring>
#include <functional>
#include <vector>

#include "keel/cp/front.h"
#include "keel/cp/ops.h"

namespace Keel::Cp::ftest {

constexpr uint32_t Hdr(uint32_t len, uint32_t op, uint32_t r = 0) {
	return 0xC0000000u | (((len - 2u) & 0x3fffu) << 16u) | ((op & 0xffu) << 8u) | ((r & 0x3fu) << 2u);
}
using Words = std::vector<uint32_t>;
inline void Cat(Words& a, const Words& b) { a.insert(a.end(), b.begin(), b.end()); }

struct Rec {
	OpHeader             h;
	std::vector<uint8_t> payload, data;
	[[nodiscard]] OpKind Kind() const { return h.kind; }
	template <typename T> [[nodiscard]] T As() const { T t {}; std::memcpy(&t, payload.data(), sizeof(T)); return t; }
};

class VecSink : public OpSink {
public:
	std::vector<Rec> ops;
	std::function<void(const OpHeader&)> on_emit; // called inside Emit (a snapshotting sink reads Front::State() here)
	uint64_t Emit(const OpHeader& h, const void* payload, const void* data) override {
		Rec r;
		r.h = h;
		r.h.sequence = ops.size();
		r.payload.assign(static_cast<const uint8_t*>(payload), static_cast<const uint8_t*>(payload) + PayloadSize(h.kind));
		if (data != nullptr && h.data_size != 0) r.data.assign(static_cast<const uint8_t*>(data), static_cast<const uint8_t*>(data) + h.data_size);
		if (on_emit) on_emit(h);
		ops.push_back(std::move(r));
		return ops.size() - 1;
	}
	[[nodiscard]] size_t Count(OpKind k) const { size_t n = 0; for (auto& o : ops) n += o.h.kind == k; return n; }
};

// Reads host memory directly; `script` (call index -> words) overrides the bytes of a call, `calls` logs (address, size).
class HostReader : public GuestReader {
public:
	struct Call { uint64_t addr, size; };
	std::vector<Call> calls;
	std::vector<std::vector<uint32_t>> script; // script[i] answers call i when non-empty
	std::function<void()> on_settle;
	uint32_t settles = 0;
	bool Read(uint64_t addr, uint64_t size, void* dst) override {
		const size_t i = calls.size();
		calls.push_back({addr, size});
		if (i < script.size() && !script[i].empty()) {
			std::memset(dst, 0, size);
			std::memcpy(dst, script[i].data(), std::min<size_t>(size, script[i].size() * 4));
			return true;
		}
		std::memcpy(dst, reinterpret_cast<const void*>(addr), size);
		return true;
	}
	void Settle(const void*) override { settles++; if (on_settle) on_settle(); }
	std::function<bool(uint64_t, uint64_t)> owes; // GpuOwes answer (unset: never)
	bool GpuOwes(uint64_t addr, uint64_t size) override { return owes && owes(addr, size); }
};

inline uint64_t Addr(const void* p) { return reinterpret_cast<uint64_t>(p); }
inline Words DrawAuto(uint32_t count = 3) { return {Hdr(3, 0x2d), count, 0}; }
inline Words SetCx(uint32_t first, std::initializer_list<uint32_t> v) { Words w = {Hdr(2 + static_cast<uint32_t>(v.size()), 0x69), first}; w.insert(w.end(), v); return w; }
inline Words SetSh(uint32_t first, std::initializer_list<uint32_t> v) { Words w = {Hdr(2 + static_cast<uint32_t>(v.size()), 0x76), first}; w.insert(w.end(), v); return w; }
inline Words SetUc(uint32_t first, std::initializer_list<uint32_t> v) { Words w = {Hdr(2 + static_cast<uint32_t>(v.size()), 0x79), first}; w.insert(w.end(), v); return w; }
inline Words SetBase(uint64_t addr, bool dispatch) { return {Hdr(4, 0x11) | (dispatch ? 2u : 0u), 1u, static_cast<uint32_t>(addr) & ~7u, static_cast<uint32_t>(addr >> 32) & 0xffffu}; }
inline Words DrawIndirect(uint32_t data_offset) { return {Hdr(5, 0x24), data_offset, 0, 0, 2u}; }
inline Words DispatchReset() { return {Hdr(2, 0x10, 0x09), 0}; }
inline Words ClearState() { return {Hdr(2, 0x12), 0}; }
inline Words RegsIndirect(uint32_t op, const uint32_t* list, uint32_t pairs) {
	return {Hdr(5, op), static_cast<uint32_t>(Addr(list)), static_cast<uint32_t>(Addr(list) >> 32), 0, pairs};
}
inline Words WaitRegMem32(const uint32_t* addr, uint32_t ref) { // func 3 (==), mask all
	return {Hdr(7, 0x3C), 0x10u | 3u, static_cast<uint32_t>(Addr(addr)) & ~3u, static_cast<uint32_t>(Addr(addr) >> 32) & 0x3ffffu, ref, 0xffffffffu, 0x10};
}

// A front with its sink and reader, ready to run a buffer.
struct Rig {
	VecSink    sink;
	HostReader reader;
	FrontConfig cfg;
	Front      front;
	Execution  exec;
	explicit Rig(const FrontConfig& c = {}, uint32_t queue = 0) : cfg(c), front(sink, reader, queue, c) {}
	// Starts a stream on `w` (which must outlive the run) and runs it until it ends or suspends.
	bool Run(const Words& w) { front.BeginStream(exec, std::span<const uint32_t>(w.data(), w.size())); return front.Run(exec); }
};

} // namespace Keel::Cp::ftest
#endif
