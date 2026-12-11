// SPDX-License-Identifier: GPL-2.0-only
#include "graphics/psm/psm_ptrcap.h"

#include "graphics/psm/psm_bind.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_ptrcap_format.h"
#include "graphics/psm/psm_shader.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>
#include <set>

namespace Libs::Graphics::Psm::PtrCap {

namespace {

enum class State : uint8_t { Off, Idle, Armed, Capturing };

struct Cap {
	std::string                    dir;
	uint32_t                       per_kernel = 4, max_total = 256;
	uint64_t                       max_bytes  = 3072ull << 20;
	std::mutex                     lock;
	std::vector<DispatchRec>       dispatches;
	std::vector<ModuleRec>         modules;
	std::map<uint64_t, uint32_t>   per;
	uint32_t                       seq = 0, files = 0;
};

std::atomic<uint8_t> g_state {static_cast<uint8_t>(State::Off)};
std::once_flag       g_once;

Cap& C() {
	static Cap c;
	return c;
}

void Init() {
	const char* dir = std::getenv("NPS5_PSM_PTRCAP");
	if (dir == nullptr || *dir == 0) return;
	Cap& c = C();
	c.dir  = dir;
	std::error_code ec;
	std::filesystem::create_directories(c.dir, ec);
	if (const char* v = std::getenv("NPS5_PSM_PTRCAP_PER_KERNEL")) c.per_kernel = static_cast<uint32_t>(std::max(1, std::atoi(v)));
	if (const char* v = std::getenv("NPS5_PSM_PTRCAP_MAXMB")) c.max_bytes = static_cast<uint64_t>(std::max(16, std::atoi(v))) << 20;
	g_state.store(static_cast<uint8_t>(State::Idle));
	std::fprintf(stderr, "[psm] ptrcap: enabled, dir %s (touch %s/ARM to capture the next frame)%s\n", dir, dir,
	             std::getenv("NPS5_PSM_MSL_DUMP") != nullptr ? "" : "; NPS5_PSM_MSL_DUMP is not set: the replay needs the MSL texts");
}

State Get() {
	std::call_once(g_once, Init);
	return static_cast<State>(g_state.load(std::memory_order_relaxed));
}

// The page image of the pointer table at the end of the captured frame.
void WriteFile() {
	Cap&           c = C();
	id<MTLBuffer>  table = Memory::BdaPageTable(), fault = Memory::BdaFaultBuffer();
	char           name[64];
	std::snprintf(name, sizeof name, "/ptrcap_%u.ptrcap", c.files++);
	Writer w;
	if (table == nil || fault == nil || !w.Open(c.dir + name)) {
		std::fprintf(stderr, "[psm] ptrcap: cannot write %s%s\n", c.dir.c_str(), name);
		return;
	}
	const auto*   entries = static_cast<const uint64_t*>(table.contents);
	uint64_t      nonzero = 0;
	for (uint64_t i = 0; i < (1ull << 26); i++) nonzero += entries[i] != 0;
	for (const auto& m: c.modules) w.Module(m);
	w.Table({table.gpuAddress, fault.gpuAddress, 1ull << 26, nonzero});
	std::vector<uint8_t> page(PageBytes);
	uint64_t written = 0, bytes = 0, missing = 0;
	for (uint64_t i = 0; i < (1ull << 26) && bytes < c.max_bytes; i++) {
		const uint64_t e = entries[i];
		if (e == 0) continue;
		if (!Memory::Read(i << 14, page.data(), PageBytes)) { // unmapped now: keep the entry, zeros
			std::memset(page.data(), 0, PageBytes);
			missing++;
		}
		w.Page(i << 14, e, page.data());
		written++;
		bytes += PageBytes;
	}
	for (const auto& d: c.dispatches) w.Dispatch(d);
	w.Close();
	std::fprintf(stderr, "[psm] ptrcap: wrote %s%s: %zu kernels, %zu dispatches, %llu of %llu table pages (%.0f MiB)%s%s\n", c.dir.c_str(), name,
	             c.modules.size(), c.dispatches.size(), static_cast<unsigned long long>(written), static_cast<unsigned long long>(nonzero),
	             static_cast<double>(bytes) / (1 << 20), bytes >= c.max_bytes ? " (CAP REACHED: pages left out)" : "",
	             missing != 0 ? " (some pages unmapped: zeros)" : "");
}

} // namespace

bool Enabled() noexcept {
	return Get() != State::Off;
}

bool Capturing() noexcept {
	return g_state.load(std::memory_order_relaxed) == static_cast<uint8_t>(State::Capturing);
}

bool Arm() noexcept {
	if (Get() == State::Off) return false;
	uint8_t idle = static_cast<uint8_t>(State::Idle);
	return g_state.compare_exchange_strong(idle, static_cast<uint8_t>(State::Armed));
}

void OnDispatch(const ShaderModule& module, const StageBindings& bindings, const uint32_t groups[3], const uint32_t threads[3],
                const uint32_t* push, uint32_t push_dwords) noexcept {
	if (!Capturing() || !module.refl.uses_bda) return;
	Cap&             c = C();
	std::lock_guard  lock(c.lock);
	if (c.dispatches.size() >= c.max_total || c.per[module.key] >= c.per_kernel) return;
	if (bindings.args == nil) return;
	const uint64_t bytes = std::max<uint64_t>(module.refl.ArgBytes(), 16);
	DispatchRec    d;
	d.key = module.key;
	d.seq = c.seq++;
	for (int i = 0; i < 3; i++) {
		d.groups[i]  = groups[i];
		d.threads[i] = threads[i];
	}
	d.args_gpu = bindings.args.gpuAddress + bindings.args_offset;
	d.args.assign(static_cast<const uint8_t*>(bindings.args.contents) + bindings.args_offset,
	              static_cast<const uint8_t*>(bindings.args.contents) + bindings.args_offset + bytes);
	if (push != nullptr) d.push.assign(push, push + push_dwords);
	c.per[module.key]++;
	if (c.per[module.key] == 1) {
		ModuleRec m;
		m.key   = module.key;
		m.spirv = module.spirv;
		m.flags = module.flags;
		char n[48];
		std::snprintf(n, sizeof n, "%016llx", static_cast<unsigned long long>(module.key));
		m.name = n;
		c.modules.push_back(m);
	}
	c.dispatches.push_back(std::move(d));
}

void OnFlip() noexcept {
	const State s = Get();
	if (s == State::Off) return;
	Cap& c = C();
	if (s == State::Capturing) { // the captured frame ended
		{
			std::lock_guard lock(c.lock);
			WriteFile();
			c.dispatches.clear();
			c.modules.clear();
			c.per.clear();
		}
		g_state.store(static_cast<uint8_t>(State::Idle));
		return;
	}
	if (s == State::Armed) { // the frame that begins now is the captured one
		g_state.store(static_cast<uint8_t>(State::Capturing));
		return;
	}
	std::error_code ec;
	const auto      arm = std::filesystem::path(c.dir) / "ARM";
	if (std::filesystem::exists(arm, ec)) {
		std::filesystem::remove(arm, ec);
		Arm();
	}
}

} // namespace Libs::Graphics::Psm::PtrCap
