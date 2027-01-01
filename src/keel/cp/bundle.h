// SPDX-License-Identifier: GPL-2.0-only
// keel_cp: the shader-bundle compaction stand-in (KYTY_BUNDLE_COMPACT, set by the SAROS profile). Behaviour reference: Kyty's
// CommandProcessor::DispatchDirect / ExecBundleCompact (graphicsRun.cpp) with command_processor/bundleCompact.h, which holds the
// kernel's bytes and the compaction itself. The kernel has no program in the renderer: its dispatch becomes a CPU op of the back.
// Without it the bins of the compute shading pass are never compacted and the scene's shading is missing.
#ifndef KEEL_CP_BUNDLE_H_
#define KEEL_CP_BUNDLE_H_

#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "graphics/guest_gpu/command_processor/bundleCompact.h"

namespace Keel::Cp::bundle {

// "Is the compute shader at this code address the compaction kernel": the code bytes are read once per address through the
// ports' copy_out (never faults) and the verdict is kept (Kyty IsBundleCompactKernel). Any thread.
class KernelMatcher {
public:
	using CopyOut = bool (*)(uint64_t addr, void* dst, uint64_t size);
	// *first_match (optional): set when this call found a new kernel address (the caller's log line).
	[[nodiscard]] bool Is(uint64_t code_addr, CopyOut copy_out, bool* first_match = nullptr) {
		if (first_match != nullptr) *first_match = false;
		if (code_addr == 0 || copy_out == nullptr) return false;
		{
			std::scoped_lock lock(m_mutex);
			if (const auto it = m_verdicts.find(code_addr); it != m_verdicts.end()) return it->second;
		}
		uint8_t    code[Libs::Graphics::BundleCompact::kKernelCodeSize] {};
		const bool match = copy_out(code_addr, code, sizeof(code)) && Libs::Graphics::BundleCompact::MatchesKernel(code);
		std::scoped_lock lock(m_mutex);
		const bool fresh = m_verdicts.emplace(code_addr, match).second;
		if (first_match != nullptr) *first_match = match && fresh;
		return match;
	}
	[[nodiscard]] size_t Known() { std::scoped_lock lock(m_mutex); return m_verdicts.size(); }
private:
	std::mutex                         m_mutex;
	std::unordered_map<uint64_t, bool> m_verdicts;
};

} // namespace Keel::Cp::bundle

#endif // KEEL_CP_BUNDLE_H_
