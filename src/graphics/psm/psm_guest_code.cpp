// psmetal: the guest-code journal (psm_guest_code.h).

#include "graphics/psm/psm_guest_code.h"

#include "graphics/psm/psm_cache_run.h"
#include "graphics/shader/shader.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace Libs::Graphics::Psm::GuestCode {

namespace {

// On: the file is about 1 % of psm.programs.bin (Wolverine: 229 compute programs, 244 permutations, 1.0 MB packed against 87 MB).
// KYTY_JOURNAL_GUEST_CODE=0 switches it off.
constexpr bool DefaultCapture = true;

struct Capture {
	std::mutex                    mutex;
	std::unique_ptr<ShaderJournal> journal;
	bool                          tried = false;
};
Capture& C() {
	static auto* capture = new Capture; // never destroyed: sessions end by exit
	return *capture;
}

// (mutex held) The file of this title, opened once.
ShaderJournal* Open(Capture& c) {
	if (!c.tried) {
		c.tried = true;
		const auto path = Cache::TitleFile(".guest");
		if (!path.empty()) {
			ShaderJournal::Settings settings;
			settings.path           = path;
			settings.identity       = Identity();
			settings.compress       = true;
			settings.max_file_bytes = 4ull << 30u; // (a title's every program once; ~1/5 of it on disk)
			settings.log            = [](const std::string& message) { std::fprintf(stderr, "[psm] guest code: %s\n", message.c_str()); };
			c.journal               = std::make_unique<ShaderJournal>(std::move(settings));
			c.journal->ReleaseLoaded(); // (its identities stay: Has and Record need no code of what is in the file)
		}
	}
	return c.journal.get();
}

} // namespace

std::vector<uint8_t> Identity() {
	const std::string text = "kyty psm guest code; input infos " + std::to_string(ShaderStoredInputInfoSize<ShaderVertexInputInfo>()) + " " +
	                         std::to_string(ShaderStoredInputInfoSize<ShaderPixelInputInfo>()) + " " +
	                         std::to_string(ShaderStoredInputInfoSize<ShaderComputeInputInfo>());
	return {text.begin(), text.end()};
}

bool CaptureOn() {
	static const bool on = [] {
		const char* word = std::getenv("KYTY_JOURNAL_GUEST_CODE");
		return word != nullptr && *word != 0 ? std::atoi(word) != 0 : DefaultCapture;
	}();
	return on && Cache::IsOpen();
}

bool Has(const ShaderJournal::Source& identity) {
	auto&            c = C();
	std::scoped_lock lock(c.mutex);
	auto*            journal = Open(c);
	return journal != nullptr && journal->HasSource(identity);
}

void Record(ShaderJournal::Source source, uint32_t push_cursor, std::span<const uint8_t> specialization) {
	auto&            c = C();
	std::scoped_lock lock(c.mutex);
	if (auto* journal = Open(c); journal != nullptr) {
		journal->Record(std::move(source), push_cursor, specialization);
	}
}

void Flush() {
	auto&            c = C();
	std::scoped_lock lock(c.mutex);
	if (c.journal != nullptr) {
		(void)c.journal->Flush();
	}
}

Programs::Programs(const std::filesystem::path& path) {
	std::error_code error;
	if (path.empty() || !std::filesystem::exists(path, error)) {
		return;
	}
	ShaderJournal::Settings settings;
	settings.path              = path;
	settings.identity          = Identity();
	settings.background_writer = false; // (read only: nothing is recorded, so nothing is written)
	m_journal                  = std::make_unique<ShaderJournal>(std::move(settings));
	const auto& sources = m_journal->Sources();
	const auto& entries = m_journal->Entries();
	m_by_guest.reserve(entries.size());
	for (uint32_t i = 0; i < entries.size(); i++) {
		if (entries[i].source >= sources.size()) {
			continue;
		}
		const auto& s = sources[entries[i].source];
		m_by_guest.emplace(Cache::GuestShader(s.stage, s.hash, s.user_data_count, s.code_size, s.wave_size, s.user_data_base,
		                                      entries[i].push_data_cursor, s.static_state, entries[i].specialization),
		                   i);
	}
}

std::optional<Programs::Found> Programs::Find(const Cache::ShaderRecord& record) const {
	auto       it       = m_by_guest.find(record.guest);
	const bool counting = it == m_by_guest.end() && record.stage == static_cast<uint32_t>(ShaderType::Pixel);
	if (counting) {
		it = m_by_guest.find(record.guest ^ Cache::CountingTwin);
	}
	if (it == m_by_guest.end()) {
		return std::nullopt;
	}
	const auto& entry = m_journal->Entries()[it->second];
	return Found {&m_journal->Sources()[entry.source], &entry, counting};
}

Programs::Found Programs::At(size_t i) const {
	const auto& entry = m_journal->Entries()[i];
	return {&m_journal->Sources()[entry.source], &entry, false};
}

Programs::Sizes Programs::GetSizes() const {
	if (m_journal == nullptr) {
		return {};
	}
	const auto stats = m_journal->GetStats();
	return {m_journal->Sources().size(), m_journal->Entries().size(), stats.source_raw_bytes, stats.source_file_bytes};
}

std::string Programs::Describe(const std::filesystem::path& path) const {
	const auto sizes = GetSizes();
	std::error_code error;
	const auto file = std::filesystem::exists(path, error) ? std::filesystem::file_size(path, error) : 0;
	char line[320];
	std::snprintf(line, sizeof(line), "[psm] cache: guest code %s: %llu programs, %llu permutations, code and inputs %.1f MB unpacked, file %.1f MB (local only)",
	              path.c_str(), static_cast<unsigned long long>(sizes.sources), static_cast<unsigned long long>(sizes.permutations),
	              static_cast<double>(sizes.raw_bytes) / 1048576.0, static_cast<double>(file) / 1048576.0);
	return line;
}

} // namespace Libs::Graphics::Psm::GuestCode
