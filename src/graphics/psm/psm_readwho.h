#ifndef KYTY_GRAPHICS_PSM_READWHO_H_
#define KYTY_GRAPHICS_PSM_READWHO_H_

// psm: who makes a CPU read wait for the GPU (NPS5_PSM_READ_WHO=1, a diagnostic, off).
//
// Sync::OnCpuRead logs its first 12 waits ("cpu read waits for the GPU: 0x...+0x10 tick ..."); the line does not say which
// reader it was (the command processor's indirect arguments, a program's descriptor walk, a fault handler, ...). With the word
// each of those 12 lines is followed by one line with the call chain's function names:
//
//   [psm]   read by: Psm::Sync::OnCpuRead <- ReadGuestNow <- CommandProcessor::DrawIndirect <- ...
//
// Pure (tests/psm/psm_readwho_test.cpp): SymbolOf takes one line of backtrace_symbols(3) on macOS
// ("3   libkyty_gpu_psm.dylib   0x0000000102f3c8a4 _ZN4Libs8Graphics3Psm4Sync9OnCpuReadEyy + 132") and gives the symbol, demangled
// when it is a C++ name, without its parameter list; Chain joins them with " <- ".

#include <cstddef>
#include <cstdint>
#include <utility>
#include <cstdlib>
#include <cxxabi.h>
#include <string>
#include <string_view>
#include <vector>

namespace Libs::Graphics::Psm::ReadWho {

// The symbol of one backtrace_symbols line: the 4th field up to " + offset". Empty: no such field.
[[nodiscard]] inline std::string RawSymbol(std::string_view line) {
	size_t at = 0;
	for (int field = 0; field < 3; field++) {
		while (at < line.size() && line[at] == ' ') at++;
		while (at < line.size() && line[at] != ' ') at++;
	}
	while (at < line.size() && line[at] == ' ') at++;
	if (at >= line.size()) {
		return {};
	}
	auto end = line.find(" + ", at);
	if (end == std::string_view::npos) {
		end = line.size();
	}
	return std::string(line.substr(at, end - at));
}

// Without the parameter list and without the leading "Libs::Graphics::" (a C++ name), else the name as it is.
[[nodiscard]] inline std::string Shorten(std::string name) {
	int depth = 0;
	for (size_t i = 0; i < name.size(); i++) { // the first '(' at template depth 0
		if (name[i] == '<') depth++;
		else if (name[i] == '>' && depth > 0) depth--;
		else if (name[i] == '(' && depth == 0 && i > 0) {
			name.resize(i);
			break;
		}
	}
	constexpr std::string_view prefix = "Libs::Graphics::";
	if (name.compare(0, prefix.size(), prefix) == 0) {
		name.erase(0, prefix.size());
	}
	return name;
}

[[nodiscard]] inline std::string SymbolOf(std::string_view line) {
	auto raw = RawSymbol(line);
	if (raw.empty()) {
		return "?";
	}
	int   status    = -1;
	char* demangled = abi::__cxa_demangle(raw.c_str(), nullptr, nullptr, &status);
	if (status == 0 && demangled != nullptr) {
		raw = demangled;
	}
	std::free(demangled);
	return Shorten(std::move(raw));
}

// "a <- b <- c" of the lines (innermost first), at most `most` names.
[[nodiscard]] inline std::string Chain(const std::vector<std::string>& lines, size_t most) {
	std::string out;
	size_t      n = 0;
	for (const auto& line : lines) {
		if (n == most) {
			break;
		}
		if (n++ != 0) {
			out += " <- ";
		}
		out += SymbolOf(line);
	}
	return out;
}


// NPS5_PSM_READ_WHO_MS=<ms> (off): the chain of every read whose wait took at least that long, at most `per_address` lines an
// address, `addresses` addresses and `total` lines in all (steady-state stalls, which the first-12 lines above never reach).
class SlowReads {
public:
	SlowReads(uint64_t min_ns, uint32_t per_address = 3, uint32_t addresses = 16, uint32_t total = 48)
	    : m_min_ns(min_ns), m_per_address(per_address), m_addresses(addresses), m_total(total) {}
	[[nodiscard]] bool On() const { return m_min_ns != 0; }
	// True: log this read (it waited wait_ns at address). Not thread-safe: the caller holds a lock.
	[[nodiscard]] bool Take(uint64_t address, uint64_t wait_ns) {
		if (m_min_ns == 0 || wait_ns < m_min_ns || m_logged >= m_total) {
			return false;
		}
		for (auto& [at, n]: m_seen) {
			if (at == address) {
				if (n >= m_per_address) return false;
				n++;
				m_logged++;
				return true;
			}
		}
		if (m_seen.size() >= m_addresses) {
			return false;
		}
		m_seen.emplace_back(address, 1u);
		m_logged++;
		return true;
	}

private:
	uint64_t                                    m_min_ns;
	uint32_t                                    m_per_address, m_addresses, m_total, m_logged = 0;
	std::vector<std::pair<uint64_t, uint32_t>> m_seen;
};

} // namespace Libs::Graphics::Psm::ReadWho

#endif
