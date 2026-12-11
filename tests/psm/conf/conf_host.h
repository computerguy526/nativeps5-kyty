// psmetal conformance: the host side of kyty_gpu*.dylib's C interface (src/hybrid/kytyGpuApi.h) without a game.
// The test process owns a small guest memory (at guest + 2^40, the bias of the real runtime), starts the library's
// renderer headless and feeds it PM4. The SAME cases run on kyty_gpu_psm.dylib and on kyty_gpu.dylib (Vulkan +
// KosmicKrisp): the second one is the reference. Only the C interface and guest memory are used.
//
//   PSM_CONF_LIB=<dylib>   the library under test (no default: the test is skipped without one)
#pragma once
#include "hybrid/kytyGpuApi.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace Conf {

inline constexpr uint64_t Bias      = 1ull << 40u;
inline constexpr uint64_t ArenaBase = 0x1000000000ull; // guest
inline constexpr uint64_t ArenaSize = 256ull << 20u;

// Loads the library and starts its renderer (once). False: no library set, or the start failed (message on stderr).
bool Start();
// The library's name for messages ("psm", "kk").
const char* LibName();
bool        IsPsm();
// dlsym in the library (C++ symbols by their mangled name); null when it has none.
void* Symbol(const char* name);

// Guest memory. Addresses are guest addresses. Host(): the CPU's always-writable view of the same bytes (the alias).
uint64_t Alloc(uint64_t size, uint64_t align = 256, uint8_t fill = 0);
void*    Host(uint64_t guest);
template <typename T> T* HostAs(uint64_t guest) { return static_cast<T*>(Host(guest)); }
// The CPU wrote the range (what a store's page fault tells the library).
void CpuWrote(uint64_t guest, uint64_t size);
// The CPU is about to read the range (what a load's page fault does): GPU-written bytes become visible.
void     CpuReads(uint64_t guest, uint64_t size);
uint64_t Upload(const void* data, uint64_t size, uint64_t align = 256);

// Guest memory that comes and goes (streaming): maps `size` bytes (16 KiB multiples) at guest address `at` and reports
// them; Unmap tells the library first, then gives the pages back. Extra(): the CPU's view of it.
bool     MapExtra(uint64_t at, uint64_t size);
void     UnmapExtra(uint64_t at, uint64_t size);
inline void* Extra(uint64_t guest) { return reinterpret_cast<void*>(guest + Bias); }
inline constexpr uint64_t ExtraBase = 0x1200000000ull; // a free range for it

// A guest shader: header + code in guest memory, registered with sceAgcCreateShader. type: Prospero::ShaderBinaryType
// (0 CS, 1 PS, 2 GS = vertex). Returns the code address. The same words give the same address.
uint64_t Shader(uint8_t type, const uint32_t* words, size_t count);
// A vertex shader with the engine's vertex tables: user SGPR `buffer_reg` (pair) = pointer to the V# table, `attrib_reg`
// = pointer to the attribute table; vgprs[i] = the VGPR semantic i is fetched to (4 components).
uint64_t VertexTableShader(const uint32_t* words, size_t count, uint16_t buffer_reg, uint16_t attrib_reg,
                           const std::vector<uint8_t>& vgprs);

// The native entry of an export by its function name in the NID table ("VideoOutOpen", "AgcCreateShader"); null: none.
void* Entry(const char* function);

// Submits the packets (graphics queue) and waits until a label written by a final RELEASE_MEM is visible.
// False: not visible within timeout_ms.
bool SubmitAndWait(const std::vector<uint32_t>& packets, int timeout_ms = 5000);
// Packets SubmitAndWait submits first (conf_case.h, CONF_BUSY), null: none.
extern std::vector<uint32_t> (*BusyWork)();
void Submit(const std::vector<uint32_t>& packets); // no label, no wait
void SubmitCompute(uint32_t queue, const std::vector<uint32_t>& packets); // async compute queue 0..55
bool WaitValue(uint64_t guest, uint32_t value, int timeout_ms = 5000);

// PSM_CONF_OUT=<dir>: writes a case's result bytes to <dir>/<name>.bin (psm against kk comparison).
void Record(const char* name, const void* data, size_t size);

// Runs `body` on a second thread while the main thread serves the main queue (windows live there); exits with its result.
int RunMain(int argc, char** argv, int (*body)(int, char**));

} // namespace Conf
