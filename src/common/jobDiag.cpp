#include "common/jobDiag.h"

#include "common/timer.h"

#include <algorithm>
#include <cinttypes>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace Common::Thread {
int GetThreadIdUnique(); // common/threads.h
}

namespace Common::JobDiag {

namespace {

constexpr size_t kDefaultRing = 8192;
constexpr size_t kMaxRing     = size_t {1} << 22;

size_t RoundUpPow2(size_t value) {
	size_t result = 2;
	while (result < value && result < kMaxRing) {
		result <<= 1;
	}
	return result;
}

bool EnvOn(const char* name) {
	const char* value = std::getenv(name);
	return value != nullptr && value[0] == '1';
}

} // namespace

// Six words of payload and a sequence word: 2*position+1 while being written, 2*position+2 once
// complete. A reader accepts a slot only when the sequence is the same complete value before and
// after the copy.
struct Ring::Slot {
	std::atomic<uint64_t> seq {0};
	std::atomic<uint64_t> w[6] {};
};

Ring::Ring(size_t capacity): m_slots(new Slot[RoundUpPow2(capacity)]), m_mask(RoundUpPow2(capacity) - 1) {}

Ring::~Ring() {
	delete[] m_slots;
}

void Ring::Push(const Event& event) noexcept {
	const uint64_t position = m_head.fetch_add(1, std::memory_order_acq_rel);
	Slot&          slot     = m_slots[position & m_mask];
	slot.seq.store(2 * position + 1, std::memory_order_relaxed);
	std::atomic_thread_fence(std::memory_order_release);
	slot.w[0].store(event.t_ns, std::memory_order_relaxed);
	slot.w[1].store(event.obj, std::memory_order_relaxed);
	slot.w[2].store(event.arg, std::memory_order_relaxed);
	slot.w[3].store(static_cast<uint64_t>(event.result), std::memory_order_relaxed);
	slot.w[4].store(event.caller, std::memory_order_relaxed);
	slot.w[5].store(static_cast<uint64_t>(event.tid) | (static_cast<uint64_t>(event.call) << 32) |
	                    (static_cast<uint64_t>(event.phase) << 40),
	                std::memory_order_relaxed);
	slot.seq.store(2 * position + 2, std::memory_order_release);
}

void Ring::Snapshot(std::vector<Event>& out) const {
	const uint64_t head  = m_head.load(std::memory_order_acquire);
	const uint64_t first = head > Capacity() ? head - Capacity() : 0;
	for (uint64_t position = first; position < head; position++) {
		const Slot&    slot     = m_slots[position & m_mask];
		const uint64_t expected = 2 * position + 2;
		if (slot.seq.load(std::memory_order_acquire) != expected) {
			continue;
		}
		uint64_t w[6];
		for (int i = 0; i < 6; i++) {
			w[i] = slot.w[i].load(std::memory_order_relaxed);
		}
		std::atomic_thread_fence(std::memory_order_acquire);
		if (slot.seq.load(std::memory_order_relaxed) != expected) {
			continue;
		}
		Event event;
		event.t_ns   = w[0];
		event.obj    = w[1];
		event.arg    = w[2];
		event.result = static_cast<int64_t>(w[3]);
		event.caller = w[4];
		event.tid    = static_cast<uint32_t>(w[5] & 0xffffffffu);
		event.call   = static_cast<Call>((w[5] >> 32) & 0xffu);
		event.phase  = static_cast<Phase>((w[5] >> 40) & 0xffu);
		event.seq    = position + 1;
		out.push_back(event);
	}
}

const char* CallName(Call call) noexcept {
	static constexpr const char* kNames[] = {
	    "none",        "evf_wait",   "evf_poll",   "evf_set",    "evf_clear",  "evf_cancel",
	    "eq_wait",     "eq_trigger", "sema_wait",  "sema_poll",  "sema_signal", "sema_cancel",
	    "cond_wait",   "cond_timedwait", "cond_signal", "cond_broadcast", "mutex_lock",
	    "mutex_unlock", "usleep",    "nanosleep",  "thread_start", "thread_exit"};
	static_assert(sizeof(kNames) / sizeof(kNames[0]) == static_cast<size_t>(Call::Count));
	const auto index = static_cast<size_t>(call);
	return index < static_cast<size_t>(Call::Count) ? kNames[index] : "?";
}

// --- process-wide state --------------------------------------------------------------------------

std::atomic<bool> g_enabled {EnvOn("NPS5_CRASH_JOBDIAG")};

namespace {

bool g_mutex_events = EnvOn("NPS5_CRASH_JOBDIAG_MUTEX");

Ring& ProcessRing() {
	// Never destroyed: threads outlive static destructors.
	static Ring* ring = [] {
		size_t capacity       = kDefaultRing;
		const char* configured = std::getenv("NPS5_CRASH_JOBDIAG_RING");
		if (configured != nullptr && configured[0] != '\0') {
			const auto value = std::strtoull(configured, nullptr, 10);
			if (value >= 16) {
				capacity = static_cast<size_t>(std::min<unsigned long long>(value, kMaxRing));
			}
		}
		return new Ring(capacity);
	}();
	return *ring;
}

constexpr size_t kThreadNames = 512;
struct ThreadName {
	std::atomic<uint32_t> tid {0};
	char                  name[28] {};
};
ThreadName            g_thread_names[kThreadNames];
std::atomic<uint32_t> g_thread_names_used {0};

} // namespace

void SetEnabledForTests(bool on) noexcept {
	g_enabled.store(on, std::memory_order_relaxed);
}

bool MutexEventsEnabled() noexcept {
	return g_mutex_events;
}

void NoteSlow(Call call, Phase phase, uint64_t obj, uint64_t arg, int64_t result,
              uint64_t caller) noexcept {
	Event event;
	event.t_ns   = SteadyNs();
	event.obj    = obj;
	event.arg    = arg;
	event.result = result;
	event.caller = caller;
	event.tid    = static_cast<uint32_t>(Common::Thread::GetThreadIdUnique());
	event.call   = call;
	event.phase  = phase;
	ProcessRing().Push(event);
}

void NoteThreadName(uint32_t tid, const char* name) noexcept {
	if (!Enabled() || name == nullptr) {
		return;
	}
	const auto used = g_thread_names_used.load(std::memory_order_relaxed);
	for (uint32_t i = 0; i < used && i < kThreadNames; i++) {
		if (g_thread_names[i].tid.load(std::memory_order_acquire) == tid) {
			// Renamed: the slot is rewritten in place (a torn name in a crash report is harmless).
			std::snprintf(g_thread_names[i].name, sizeof(g_thread_names[i].name), "%s", name);
			return;
		}
	}
	const auto index = g_thread_names_used.fetch_add(1, std::memory_order_acq_rel);
	if (index >= kThreadNames) {
		return;
	}
	std::snprintf(g_thread_names[index].name, sizeof(g_thread_names[index].name), "%s", name);
	g_thread_names[index].tid.store(tid, std::memory_order_release);
}

namespace {

const char* LookupThreadName(uint32_t tid) {
	const auto used = std::min<uint32_t>(g_thread_names_used.load(std::memory_order_acquire),
	                                     static_cast<uint32_t>(kThreadNames));
	for (uint32_t i = 0; i < used; i++) {
		if (g_thread_names[i].tid.load(std::memory_order_acquire) == tid) {
			return g_thread_names[i].name;
		}
	}
	return "";
}

std::atomic<bool> g_fault_latch {false};

} // namespace

// --- fault dump ----------------------------------------------------------------------------------

bool ParseRange(const char* text, uint64_t* lo, uint64_t* hi) noexcept {
	if (text == nullptr || lo == nullptr || hi == nullptr) {
		return false;
	}
	char*      end   = nullptr;
	const auto first = std::strtoull(text, &end, 16);
	if (end == text || *end != '-') {
		return false;
	}
	const char* second_text = end + 1;
	const auto  second      = std::strtoull(second_text, &end, 16);
	if (end == second_text || *end != '\0' || second < first) {
		return false;
	}
	*lo = first;
	*hi = second;
	return true;
}

bool ShouldDumpFault(uint64_t pc) noexcept {
	if (!Enabled()) {
		return false;
	}
	uint64_t       lo = 0, hi = UINT64_MAX;
	const char*    word = std::getenv("NPS5_CRASH_JOBDIAG_PC");
	if (word != nullptr && word[0] != '\0' && !ParseRange(word, &lo, &hi)) {
		return false; // a malformed range arms nothing
	}
	if (pc < lo || pc > hi) {
		return false;
	}
	return !g_fault_latch.exchange(true, std::memory_order_acq_rel);
}

void ResetFaultLatchForTests() noexcept {
	g_fault_latch.store(false, std::memory_order_release);
}

namespace {

std::string Format(const char* format, ...) __attribute__((format(printf, 1, 2)));
std::string Format(const char* format, ...) {
	char    buffer[512];
	va_list args;
	va_start(args, format);
	std::vsnprintf(buffer, sizeof(buffer), format, args);
	va_end(args);
	return buffer;
}

bool PlausiblePointer(uint64_t value) {
	return value >= 0x10000 && value <= 0x00007fffffffffffull && (value & 7u) == 0;
}

struct Range {
	uint64_t lo, hi;
};

bool Covered(const std::vector<Range>& ranges, uint64_t address) {
	return std::any_of(ranges.begin(), ranges.end(),
	                   [address](const Range& r) { return address >= r.lo && address < r.hi; });
}

} // namespace

std::string FormatEvent(const Event& event) {
	const char* phase = event.phase == Phase::Begin ? "begin" : (event.phase == Phase::End ? "end  " : "     ");
	const char* name  = LookupThreadName(event.tid);
	return Format("#%-8" PRIu64 " t=%14.6f ms tid %-5u %-14s %-15s %s obj=0x%016" PRIx64
	              " arg=0x%" PRIx64 " res=%" PRId64 " caller=0x%" PRIx64 "\n",
	              event.seq, static_cast<double>(event.t_ns) / 1.0e6, event.tid, name,
	              CallName(event.call), phase, event.obj, event.arg, event.result, event.caller);
}

std::string FormatEvents(const std::vector<Event>& events, size_t newest) {
	std::string out;
	const size_t first = events.size() > newest ? events.size() - newest : 0;
	for (size_t i = first; i < events.size(); i++) {
		out += FormatEvent(events[i]);
	}
	return out;
}

std::string FormatHexWindow(uint64_t address, const uint8_t* bytes, size_t size) {
	std::string out;
	for (size_t offset = 0; offset + 8 <= size; offset += 16) {
		uint64_t a = 0, b = 0;
		std::memcpy(&a, bytes + offset, 8);
		if (offset + 16 <= size) {
			std::memcpy(&b, bytes + offset + 8, 8);
			out += Format("  %016" PRIx64 ": %016" PRIx64 " %016" PRIx64 "\n", address + offset, a, b);
		} else {
			out += Format("  %016" PRIx64 ": %016" PRIx64 "\n", address + offset, a);
		}
	}
	return out;
}

std::string FormatRbpChain(uint64_t rbp, ReadFn read, size_t max_frames) {
	std::string out;
	uint64_t    frame = rbp;
	for (size_t i = 0; i < max_frames; i++) {
		uint64_t pair[2] = {};
		if (!PlausiblePointer(frame) || !read(frame, pair, sizeof(pair))) {
			break;
		}
		out += Format("  #%zu frame 0x%016" PRIx64 " return 0x%016" PRIx64 "\n", i, frame, pair[1]);
		if (pair[0] <= frame) { // the chain must climb
			break;
		}
		frame = pair[0];
	}
	return out;
}

std::string BuildFaultReport(uint64_t pc, uint64_t fault_address, uint64_t rbp,
                             const NamedValue* registers, size_t register_count, ReadFn read,
                             const std::vector<Event>& events, const FaultDumpOptions& options) {
	std::string out;
	out += "--- NPS5_CRASH_JOBDIAG ---\n";
	out += Format("fault pc=0x%016" PRIx64 " address=0x%016" PRIx64 "\n", pc, fault_address);
	out += Format("sync events: %zu kept, newest %zu (oldest first; begin without end = still blocked)\n",
	              events.size(), std::min(events.size(), options.ring_events));
	out += FormatEvents(events, options.ring_events);
	out += "rbp chain:\n";
	out += FormatRbpChain(rbp, read, options.chain_frames);

	std::vector<Range> dumped;
	std::vector<uint8_t> buffer;
	size_t derefs = 0;
	out += "register windows:\n";
	for (size_t r = 0; r < register_count; r++) {
		const auto& reg = registers[r];
		if (reg.value < 0x10000) {
			continue;
		}
		bool duplicate = false;
		for (size_t p = 0; p < r; p++) {
			if (registers[p].value == reg.value) {
				out += Format("%s = 0x%016" PRIx64 " (same as %s)\n", reg.name, reg.value, registers[p].name);
				duplicate = true;
				break;
			}
		}
		if (duplicate) {
			continue;
		}
		const uint64_t start = (reg.value >= options.window_before ? reg.value - options.window_before : 0) & ~uint64_t {7};
		const size_t   size  = static_cast<size_t>(reg.value - start) + options.window_after;
		buffer.assign(size, 0);
		if (!read(start, buffer.data(), size)) {
			out += Format("%s = 0x%016" PRIx64 " (not readable)\n", reg.name, reg.value);
			continue;
		}
		out += Format("%s = 0x%016" PRIx64 " (window 0x%" PRIx64 "..)\n", reg.name, reg.value, start);
		out += FormatHexWindow(start, buffer.data(), size);
		dumped.push_back({start, start + size});

		// One level of the pointers stored at the start of the block: a job record's arrays.
		const size_t first_word = static_cast<size_t>(reg.value - start);
		for (size_t w = 0; w < options.deref_words && first_word + (w + 1) * 8 <= size; w++) {
			if (derefs >= options.deref_max) {
				break;
			}
			uint64_t target = 0;
			std::memcpy(&target, buffer.data() + first_word + w * 8, 8);
			if (!PlausiblePointer(target) || Covered(dumped, target)) {
				continue;
			}
			uint64_t from = target >= 16 ? target - 16 : target;
			std::vector<uint8_t> inner(options.deref_bytes + (target - from), 0);
			if (!read(from, inner.data(), inner.size())) {
				out += Format("  [%s+0x%zx] -> 0x%016" PRIx64 " (not readable)\n", reg.name, w * 8, target);
				continue;
			}
			derefs++;
			out += Format("  [%s+0x%zx] -> 0x%016" PRIx64 " (from -0x%" PRIx64 ")\n", reg.name, w * 8, target, target - from);
			out += FormatHexWindow(from, inner.data(), inner.size());
			dumped.push_back({from, from + inner.size()});
		}
	}
	out += "--- end NPS5_CRASH_JOBDIAG ---\n";
	return out;
}

std::string BuildLiveFaultReport(uint64_t pc, uint64_t fault_address, uint64_t rbp,
                                 const NamedValue* registers, size_t register_count, ReadFn read) {
	std::vector<Event> events;
	events.reserve(ProcessRing().Capacity());
	ProcessRing().Snapshot(events);
	return BuildFaultReport(pc, fault_address, rbp, registers, register_count, read, events);
}

// --- start delay ---------------------------------------------------------------------------------

bool NameMatches(const char* names, const char* thread_name) noexcept {
	if (names == nullptr || thread_name == nullptr || names[0] == '\0') {
		return false;
	}
	const char* cursor = names;
	while (*cursor != '\0') {
		const char*  comma = std::strchr(cursor, ',');
		const size_t len   = comma != nullptr ? static_cast<size_t>(comma - cursor) : std::strlen(cursor);
		if (len > 0) {
			const std::string needle(cursor, len);
			if (std::strstr(thread_name, needle.c_str()) != nullptr) {
				return true;
			}
		}
		if (comma == nullptr) {
			break;
		}
		cursor = comma + 1;
	}
	return false;
}

uint32_t ThreadStartDelayUs(const char* thread_name) noexcept {
	static const uint32_t delay = [] {
		const char* value = std::getenv("NPS5_THREAD_DELAY_US");
		if (value == nullptr || value[0] == '\0') {
			return 0u;
		}
		return static_cast<uint32_t>(std::min<unsigned long long>(std::strtoull(value, nullptr, 10), 5000000ull));
	}();
	if (delay == 0) {
		return 0;
	}
	static const char* names = std::getenv("NPS5_THREAD_DELAY_NAME");
	return NameMatches(names, thread_name) ? delay : 0u;
}

} // namespace Common::JobDiag
