#ifndef KYTY_GRAPHICS_PSM_STALLSAMPLE_RUN_H_
#define KYTY_GRAPHICS_PSM_STALLSAMPLE_RUN_H_

// The sampler thread of psm_stallsample.h (NPS5_PSM_LONG_FRAME_SAMPLE=1 with NPS5_PSM_LONG_FRAME_MS).
#include <cstdint>
#include <string>

namespace Libs::Graphics::Psm::StallSampleRun {

// Starts the thread (once). describe(value) names the memory a register value points into ("" when it knows none).
// mode 2: whole call chains, and the frame's own threads also while they wait (psm_stallsample.h StackThread).
void Start(uint64_t threshold_ms, std::string (*describe)(uint64_t), int mode = 1);
// Every frame: the time its end was reached.
void NoteFrame(uint64_t now_ns) noexcept;
// What was sampled since the last call, as the line's text ("" when nothing).
std::string Take();

} // namespace Libs::Graphics::Psm::StallSampleRun

#endif
