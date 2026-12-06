#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_DCCALIASEXACT_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_DCCALIASEXACT_H_

// KYTY_DCC_ALIAS_EXACT=0|1|verify (default 0, live switch; nps5 ryS3): the native DCC / CMASK
// fast-clear inspection (KYTY_DCC_GPU=1, TextureCache::TryMaterializeGpuMetadataClear) for metadata
// that registered images overlap.
//
// Today such metadata goes to the CPU fallback (DccFallbackMetadataAliased unless
// KYTY_DCC_GPU_ALIASED / KYTY_DCC_GPU_WIDE relax it): a BufferCache::ReadMemory of the metadata on
// the command-processor thread, which drains the GPU when the metadata's writer (typically a compute
// pass that wrote the keys as a storage buffer in the same frame) is still in the current recording,
// or waits for a side copy behind the GPU backlog otherwise. A title whose transient heap places
// other surfaces over its targets' metadata (every DCC target, every frame) pays one full drain
// plus several side copies per frame.
//
// Both paths decide from the same bytes: the CPU fallback reads the guest backing after
// ReadMemory brought the canonical buffer's GPU-written bytes there; the native inspection reads
// the canonical buffer (ObtainBuffer uploads CPU-dirty guest bytes first). An overlapping image
// matters only when it holds the newest contents of some metadata byte, i.e. when it OWNS that byte
// (Image::OwnsBytesIn; KYTY_ALIAS_BYTES per-byte ownership, on by default; without it a
// GPU-modified image owns all of its bytes). A GPU buffer write over an image takes the written
// bytes from it (TextureCache::InvalidateMemoryFromGPU), so after the metadata writer ran no
// earlier image owns them. Rule, exactly the condition for "the buffer holds every current
// metadata byte":
//   - an image over the metadata that is the target itself: refuse (unchanged; the key consumption
//     would write into the target's own bytes);
//   - an image that owns any byte of the metadata: refuse (its contents are newer than the
//     buffer's);
//   - otherwise (images over the metadata that own none of its bytes): accept.
// KYTY_DCC_GPU_ALIASED=1 is the special case "no overlapping image is GPU-modified"; =2 also
// accepts owners (documented accuracy cost). This mode accepts more than =1 and never an owner.
//
// verify: inspections accepted through the rule also take the CPU fallback's decision first (the
// readback and its drain stay) and compare it with the GPU's per slice at completion (the
// KYTY_DCC_GPU_WIDE_VERIFY mechanics); mismatches are counted and logged, never fatal.
//
// One line every 10 s while the switch is set (any value, also 0 at startup, so a live run's
// off phases report too): "DccAliasExact 10s: ...". Off (unset) = the previous code path.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>

namespace Libs::Graphics::DccAliasExact {

enum class Mode : uint8_t { Off = 0, On = 1, Verify = 2 };

// nullptr / "" / "0" / anything else unknown: Off. "1": On. "verify" or "2": Verify.
[[nodiscard]] inline Mode ParseMode(const char* value) noexcept {
	if (value == nullptr || value[0] == '\0') {
		return Mode::Off;
	}
	if (std::strcmp(value, "1") == 0) {
		return Mode::On;
	}
	if (std::strcmp(value, "verify") == 0 || std::strcmp(value, "2") == 0) {
		return Mode::Verify;
	}
	return Mode::Off;
}

// The Live::Switch parser (value = the Mode).
[[nodiscard]] inline int64_t ParseLive(const char* value) noexcept {
	return static_cast<int64_t>(ParseMode(value));
}

// One image registered over the metadata bytes.
struct Alias {
	bool is_target           = false; // the image the binding resolved to (the cleared target)
	bool gpu_modified        = false; // Image::IsGpuModified (diagnostic only)
	bool owns_metadata_bytes = false; // Image::OwnsBytesIn(metadata range)
};

enum class Verdict : uint8_t {
	Accept       = 0, // inspect on the GPU: the buffer holds every current metadata byte
	RefuseTarget = 1, // the target overlaps its own metadata
	RefuseOwner  = 2, // another image owns metadata bytes
};

// The target wins over an owner (both refuse; the reason names the stronger one).
[[nodiscard]] inline Verdict Decide(std::span<const Alias> aliases) noexcept {
	bool owner = false;
	for (const auto& alias: aliases) {
		if (alias.is_target) {
			return Verdict::RefuseTarget;
		}
		owner |= alias.owns_metadata_bytes;
	}
	return owner ? Verdict::RefuseOwner : Verdict::Accept;
}

// The decision both paths take for one slice from its bytes: the first key is a clear code the
// binding decodes and every byte equals it (TextureCache::MaterializeDccClear's CPU loop and the
// native helper). `decodable(code)` says whether the binding decodes `code` to a clear colour.
template <typename Decodable>
[[nodiscard]] bool SliceClears(std::span<const uint8_t> bytes, Decodable&& decodable) {
	if (bytes.empty() || !decodable(bytes[0])) {
		return false;
	}
	for (const auto byte: bytes) {
		if (byte != bytes[0]) {
			return false;
		}
	}
	return true;
}

// Per-interval counters (GPU thread only; the verify counters are atomics elsewhere).
struct Counters {
	uint64_t decisions      = 0; // aliased metadata seen by the rule
	uint64_t accepted       = 0;
	uint64_t refused_target = 0;
	uint64_t refused_owner  = 0;
	// Images per decision that are GPU-modified but own no metadata byte (accepted only by this
	// rule, refused by KYTY_DCC_GPU_ALIASED=1).
	uint64_t gpu_modified_non_owners = 0;
	// CPU fallback readbacks of colour metadata (DCC and CMASK) and their wall time, ns.
	uint64_t fallback_readbacks  = 0;
	uint64_t fallback_readback_ns = 0;

	void Note(Verdict verdict) noexcept {
		decisions++;
		switch (verdict) {
			case Verdict::Accept: accepted++; break;
			case Verdict::RefuseTarget: refused_target++; break;
			case Verdict::RefuseOwner: refused_owner++; break;
		}
	}
};

[[nodiscard]] inline const char* ModeName(Mode mode) noexcept {
	switch (mode) {
		case Mode::Off: return "0";
		case Mode::On: return "1";
		case Mode::Verify: return "verify";
	}
	return "?";
}

// "DccAliasExact 10s: mode M | frames F | aliased decisions D/f: accepted A/f, refused target T/f
// owner O/f (gpu-modified non-owners G/f) | CPU fallback readbacks R/f W ms/f | verify checks C
// mismatches X (run totals)"
[[nodiscard]] inline std::string FormatLine(Mode mode, double seconds, uint64_t frames,
                                            const Counters& c, uint64_t verify_checks,
                                            uint64_t verify_mismatches) {
	const double f = frames != 0 ? static_cast<double>(frames) : 1.0;
	char         text[512];
	std::snprintf(text, sizeof(text),
	              "DccAliasExact %.0fs: mode %s | frames %llu | aliased decisions %.2f/f: accepted "
	              "%.2f/f, refused target %.2f/f owner %.2f/f (gpu-modified non-owners %.2f/f) | "
	              "CPU fallback readbacks %.2f/f %.3f ms/f | verify checks %llu mismatches %llu\n",
	              seconds, ModeName(mode), static_cast<unsigned long long>(frames),
	              static_cast<double>(c.decisions) / f, static_cast<double>(c.accepted) / f,
	              static_cast<double>(c.refused_target) / f,
	              static_cast<double>(c.refused_owner) / f,
	              static_cast<double>(c.gpu_modified_non_owners) / f,
	              static_cast<double>(c.fallback_readbacks) / f,
	              static_cast<double>(c.fallback_readback_ns) * 1e-6 / f,
	              static_cast<unsigned long long>(verify_checks),
	              static_cast<unsigned long long>(verify_mismatches));
	return text;
}

} // namespace Libs::Graphics::DccAliasExact

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_DCCALIASEXACT_H_
