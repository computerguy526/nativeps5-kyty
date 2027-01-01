#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_GUEST_CODE_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_GUEST_CODE_H_

// psmetal: the guest programs a session translated, kept in the player's own cache folder so that a prepare run can translate
// them again, headless, with other codegen words (a new variant: helper calls, compact formats, ...) before any game run.
//
//   <cache dir>/<title>.guest   Kyty's shader journal (KYSHJRN1, shaderPrecompile.h), source records zstd-packed:
//                               per program the guest code words, the stage's input info (its translation inputs) and the
//                               static state; per permutation the push-data cursor and the specialization. Inputs, not
//                               outputs: it stays usable when the translator or the MSL words change (psm.programs.bin and the
//                               store do not: they are keyed by those words).
//
//   KYTY_JOURNAL_GUEST_CODE=0|1   record what a session translates (default: on; about 1 % of psm.programs.bin)
//   NPS5_PSM_PREPARE_GUEST=1|0    a prepare reads it (default: on in a prepare run, KYTY_PIPELINE_LIST_PREPARE=1; off in a game
//                                 start, which has the journal's stored texts)
//
// LOCAL ONLY: the file holds game code. Never in a repo, a release or a shipped list (the launcher's shipped lists name keys only).

#include "graphics/host_gpu/renderer/pipeline/shaderPrecompile.h"
#include "graphics/psm/psm_cache.h"
#include "graphics/psm/psm_cache_prepare.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>

namespace Libs::Graphics::Psm::GuestCode {

// The header identity of the file: its stored input infos' sizes (a build with other ones cannot read the records).
[[nodiscard]] std::vector<uint8_t> Identity();

// Whether this session records (KYTY_JOURNAL_GUEST_CODE) and the cache is open.
[[nodiscard]] bool CaptureOn();
// Whether the program is in the file already (then Record needs no code and no input info).
[[nodiscard]] bool Has(const ShaderJournal::Source& identity);
// One translated permutation (any thread). A new program needs its code and input_info.
void Record(ShaderJournal::Source source, uint32_t push_cursor, std::span<const uint8_t> specialization);
// Writes what is pending (the exit; the writer thread does it every 2 s).
void Flush();

// The file's programs by the guest identity a journal record names them by (Cache::GuestShader). No recompiler here.
class Programs {
public:
	// `path`: the file (it is not created or changed). `log`: null: nothing said.
	explicit Programs(const std::filesystem::path& path);
	struct Found {
		const ShaderJournal::Source* source = nullptr;
		const ShaderJournal::Entry*  entry  = nullptr;
		bool                         counting = false; // the pixel program with its mip statistics (Cache::CountingTwin)
	};
	[[nodiscard]] std::optional<Found> Find(const Cache::ShaderRecord& record) const;
	// The i-th permutation of the file, i < GetSizes().permutations (tools: every one of them once).
	[[nodiscard]] Found                At(size_t i) const;
	[[nodiscard]] bool                 Usable() const { return m_journal != nullptr && !m_by_guest.empty(); }
	struct Sizes {
		uint64_t sources = 0, permutations = 0, raw_bytes = 0, file_bytes = 0;
	};
	[[nodiscard]] Sizes GetSizes() const;
	// "[psm] cache: guest code: ..." one line (the sizes).
	[[nodiscard]] std::string Describe(const std::filesystem::path& path) const;

private:
	std::unique_ptr<ShaderJournal>         m_journal;
	std::unordered_map<uint64_t, uint32_t> m_by_guest; // guest identity -> entry
};

// The prepare's loader (psm_cache_prepare.h StartPrepare, its `guest` argument): program(record) translates the stored guest
// program again with this process's codegen words. Empty: switched off or no file.
[[nodiscard]] Cache::ListLoader PrepareLoader();

} // namespace Libs::Graphics::Psm::GuestCode

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_GUEST_CODE_H_
