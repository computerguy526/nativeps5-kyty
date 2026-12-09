#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_INDIRECTGPUARGS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_INDIRECTGPUARGS_H_

// nps5 ryindirect: GPU-produced indirect dispatch arguments (KYTY_INDIRECT_GPU_ARGS, default off).
//
// The dispatch itself always consumes its arguments on the GPU (vkCmdDispatchIndirect from the
// buffer cache's buffer at the record's address, after a ShaderWrite -> IndirectCommandRead
// barrier). Two CPU-side decisions read the guest (backing) copy of the record instead:
// KYTY_SKIP_EMPTY_INDIRECT (drops a dispatch whose backing record has a zero count) and the
// KYTY_WORKGROUP_IMAGES count read. They trust the backing whenever the buffer cache reports the
// bytes clean. A record a GPU producer writes every frame (a 1x1x1 init kernel stores (2,2,0), a
// tile classifier adds the tile count to z with atomics) can be reported clean while the backing
// still holds an older value: the decision then drops or sizes the dispatch from a stale count.
//
// With the switch on:
//  - a record whose bytes any GPU-side transition ever touched (sticky 1 KiB marks, kept from the
//    first transition on: GpuTouched::g_indirect_args_pages) is never read from the backing for a
//    decision: the GPU's count decides (a zero count dispatches nothing on the GPU);
//  - KYTY_DISPATCH_OVERLAP keeps the barrier between two consecutive direct dispatches when the
//    later one reads or writes guest bytes the open chain wrote (or writes bytes it read), or when
//    either access is not known exactly: a producer of indirect counts (init then atomics, or
//    atomics then a direct reader of the lists) is ordered as on a serial queue.
// KYTY_INDIRECT_GPU_ARGS_LOG=<hash>[,<hash>...]|all (diagnostic): for those compute shaders'
// indirect dispatches, the record the GPU consumed (copied on the GPU right before the dispatch and
// read back at completion), the backing copy, its ownership, and the newest GPU writers whose
// written bindings overlap the record (KYTY_INDIRECT_GPU_ARGS_LOG_LIMIT lines per shader, default
// 48, then every 256th).
//
// Header only (no Vulkan objects), unit tested without a GPU (tests/IndirectGpuArgsTests.cpp).

#include "graphics/host_gpu/gpuTouchedPages.h"
#include "graphics/host_gpu/renderer/hazardTracker.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace Libs::Graphics::IndirectGpuArgs {

// KYTY_INDIRECT_GPU_ARGS=1 (read once, so the sticky marks cover the whole run).
[[nodiscard]] inline bool Enabled() noexcept {
	return GpuTouched::IndirectArgsMarksEnabled();
}

enum class Source : uint8_t { Backing, Gpu };

// Where a CPU-side decision may take the record's counts from.
//  gate off: the backing whenever the buffer cache reports the bytes clean (unchanged behaviour);
//  gate on: the backing only when the bytes are clean AND no GPU-side transition ever touched them.
[[nodiscard]] constexpr Source ChooseSource(bool gate, bool clean, bool gpu_touched) noexcept {
	if (!clean) {
		return Source::Gpu;
	}
	return gate && gpu_touched ? Source::Gpu : Source::Backing;
}

// KYTY_SKIP_EMPTY_INDIRECT's verdict: only a backing record that was read and has a zero count.
[[nodiscard]] constexpr bool SkipEmpty(Source source, bool read, uint32_t x, uint32_t y,
                                       uint32_t z) noexcept {
	return source == Source::Backing && read && (x == 0 || y == 0 || z == 0);
}

// Whether the sticky marks cover any byte of the record (the process-wide map).
[[nodiscard]] inline bool ArgsGpuTouched(uint64_t address, uint64_t size) noexcept {
	return GpuTouched::g_indirect_args_pages.AnyTouched(address, address + size);
}

// The KYTY_DISPATCH_OVERLAP chain's accesses (guest ranges), for the gate's hazard break. One per
// recording thread; `buffer` names the command buffer the chain lives in.
class OverlapChain {
public:
	// Before TakeDispatchOverlap: true when the next dispatch must not overlap the open chain.
	[[nodiscard]] bool MustBreak(const void* buffer, std::span<const Hazard::Range> access,
	                             bool precise) const noexcept {
		if (buffer != m_buffer || !precise) {
			return true;
		}
		return m_tracker.Check(access) != Hazard::Verdict::Free;
	}
	// After TakeDispatchOverlap: `continued` = the dispatch joined the open chain.
	void Note(const void* buffer, bool continued, std::span<const Hazard::Range> access,
	          bool precise) {
		if (!continued || buffer != m_buffer) {
			m_tracker.Reset();
		}
		m_buffer = buffer;
		if (precise) {
			m_tracker.Add(access);
		} else {
			m_tracker.Poison();
		}
	}
	[[nodiscard]] size_t Size() const noexcept { return m_tracker.Size(); }

private:
	const void*     m_buffer = nullptr;
	Hazard::Tracker m_tracker;
};

// The newest GPU writers (written or atomic buffer bindings of a dispatch), for the log.
struct Writer {
	uint64_t hash        = 0; // guest shader hash
	uint64_t lo          = 0; // binding guest range [lo, hi)
	uint64_t hi          = 0;
	uint64_t ordinal     = 0; // dispatch ordinal (WriterLog::Next)
	uint32_t frame       = 0;
	bool     atomic      = false;
	uint64_t host        = 0; // host VkBuffer of the binding (0: unknown)
	uint64_t host_offset = 0; // its descriptor offset
	uint64_t tick        = 0; // scheduler tick (host recording) of the dispatch
	bool     async       = false;
};

class WriterLog {
public:
	static constexpr size_t Capacity = 512;

	[[nodiscard]] uint64_t Next() noexcept { return ++m_ordinal; }
	[[nodiscard]] uint64_t Ordinal() const noexcept { return m_ordinal; }

	void Note(const Writer& writer) noexcept {
		m_ring[m_count % Capacity] = writer;
		m_count++;
	}
	// Writers whose range overlaps [address, address + size), newest first, at most out.size().
	[[nodiscard]] size_t Find(uint64_t address, uint64_t size,
	                          std::span<Writer> out) const noexcept {
		size_t     found = 0;
		const auto kept  = std::min<uint64_t>(m_count, Capacity);
		for (uint64_t i = 0; i < kept && found < out.size(); i++) {
			const auto& w = m_ring[(m_count - 1u - i) % Capacity];
			if (w.lo < address + size && address < w.hi) {
				out[found++] = w;
			}
		}
		return found;
	}

private:
	std::array<Writer, Capacity> m_ring {};
	uint64_t                     m_count   = 0;
	uint64_t                     m_ordinal = 0;
};

// KYTY_INDIRECT_GPU_ARGS_LOG=<hash>[,<hash>...]|all (hexadecimal, 0x optional).
struct LogFilter {
	bool                  all = false;
	std::vector<uint64_t> hashes;
	uint32_t              limit = 48;

	[[nodiscard]] bool Active() const noexcept { return all || !hashes.empty(); }
	[[nodiscard]] bool Wants(uint64_t hash) const noexcept {
		return all || std::find(hashes.begin(), hashes.end(), hash) != hashes.end();
	}
	// The n-th (0-based) dispatch of one shader is printed: the first `limit`, then every 256th.
	[[nodiscard]] bool ShouldPrint(uint64_t n) const noexcept {
		return n < limit || (n % 256u) == 0;
	}

	[[nodiscard]] static LogFilter Parse(const char* list, const char* limit) {
		LogFilter filter;
		if (list != nullptr) {
			std::string text(list);
			size_t      begin = 0;
			while (begin <= text.size()) {
				const auto comma = text.find(',', begin);
				const auto item  = text.substr(begin, comma == std::string::npos ? std::string::npos
				                                                                 : comma - begin);
				if (item == "all") {
					filter.all = true;
				} else if (!item.empty() && item != "0") {
					char*      end   = nullptr;
					const auto value = std::strtoull(item.c_str(), &end, 16);
					if (end != item.c_str() && value != 0) {
						filter.hashes.push_back(value);
					}
				}
				if (comma == std::string::npos) {
					break;
				}
				begin = comma + 1u;
			}
		}
		if (limit != nullptr && limit[0] != '\0') {
			filter.limit = static_cast<uint32_t>(std::strtoul(limit, nullptr, 0));
		}
		return filter;
	}
};

[[nodiscard]] inline const LogFilter& LogRequest() {
	static const LogFilter filter = LogFilter::Parse(
	    std::getenv("KYTY_INDIRECT_GPU_ARGS_LOG"), std::getenv("KYTY_INDIRECT_GPU_ARGS_LOG_LIMIT"));
	return filter;
}

// One log line's CPU-side part (the GPU counts are appended at completion).
struct LineInfo {
	uint64_t                hash        = 0;
	uint64_t                shader_va   = 0;
	uint64_t                args        = 0;
	uint64_t                n           = 0; // dispatch ordinal of this shader
	uint32_t                frame       = 0;
	uint32_t                backing[3]  = {0, 0, 0};
	bool                    backing_ok  = false;
	bool                    dirty       = false; // HasGpuDirtyBytes
	bool                    clean       = false; // clean for a backing read (the strict test)
	bool                    gpu_touched = false; // sticky marks
	uint64_t                ordinal     = 0;     // WriterLog ordinal at the dispatch
	std::span<const Writer> writers;
	uint64_t                host = 0; // host VkBuffer + offset the dispatch reads the record from
	uint64_t                host_offset = 0;
	uint64_t                tick        = 0; // scheduler tick of the consumer's recording
	uint64_t                gpu_tick    = 0; // newest completed tick when it was recorded
	bool                    async       = false;
};

[[nodiscard]] inline std::string FormatLine(const LineInfo& info) {
	char text[256];
	std::snprintf(text, sizeof(text),
	              "[ryind] CS 0x%016" PRIx64 " va 0x%010" PRIx64 " #%" PRIu64
	              " frame %u args 0x%010" PRIx64 " backing %s%ux%ux%u%s%s%s",
	              info.hash, info.shader_va, info.n, info.frame, info.args,
	              info.backing_ok ? "" : "?", info.backing[0], info.backing[1], info.backing[2],
	              info.dirty ? " gpu-dirty" : "", info.clean ? " clean" : " owned",
	              info.gpu_touched ? " touched" : "");
	std::string line(text);
	std::snprintf(text, sizeof(text),
	              " host 0x%" PRIx64 "+0x%" PRIx64 " tick %" PRIu64 " done %" PRIu64 " q%d",
	              info.host, info.host_offset, info.tick, info.gpu_tick, info.async ? 1 : 0);
	line += text;
	if (info.writers.empty()) {
		line += " writers none";
	}
	for (const auto& w: info.writers) {
		std::snprintf(text, sizeof(text),
		              " w[%s0x%016" PRIx64 " 0x%010" PRIx64 "+0x%" PRIx64 " f%u -%" PRIu64
		              " host 0x%" PRIx64 "+0x%" PRIx64 " tick %" PRIu64 " q%d%s]",
		              w.atomic ? "atomic " : "", w.hash, w.lo, w.hi - w.lo, w.frame,
		              info.ordinal >= w.ordinal ? info.ordinal - w.ordinal : 0, w.host,
		              w.host_offset, w.tick, w.async ? 1 : 0,
		              w.host == 0 || info.host == 0                            ? ""
		              : w.host != info.host                                    ? " ALIAS"
		              : w.host_offset + (info.args - w.lo) != info.host_offset ? " OFFDIFF"
		                                                                       : "");
		line += text;
	}
	return line;
}

// The watched record blocks (gpuTouchedPages.h, so the coherence log can note their transitions).
using GpuTouched::ProbeRanges;
inline ProbeRanges& g_probe_ranges = GpuTouched::g_probe_ranges;

[[nodiscard]] inline std::string FormatWords(const uint32_t* words, uint32_t count) {
	std::string text;
	char        part[16];
	for (uint32_t i = 0; i < count; i++) {
		std::snprintf(part, sizeof(part), i == 0 ? "%u" : ",%u", words[i]);
		text += part;
	}
	return text;
}

[[nodiscard]] inline std::string FormatGpu(const uint32_t* slot_words) {
	char text[96];
	std::snprintf(text, sizeof(text), " gpu %ux%ux%u", slot_words[4], slot_words[5], slot_words[6]);
	return text;
}

} // namespace Libs::Graphics::IndirectGpuArgs

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_INDIRECTGPUARGS_H_
