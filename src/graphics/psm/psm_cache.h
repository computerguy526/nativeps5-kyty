#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_CACHE_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_CACHE_H_

// psmetal: which shaders and pipelines a game uses (the journal), and the compiled results of each
// (the store). No Metal and no Kyty types here: tests/psm/cache_*_test.cpp run it alone.
//
// Identity. A record names the GUEST's own data and nothing else: the guest program's digest with
// the guest state that selects the variant (GuestShader), and for a pipeline the two shaders with
// the normalised fixed-function state. No build id, converter version, SPIR-V bytes, MSL text, log
// or diagnostic switch is part of it, so a record made by one build, machine or session is the same
// record everywhere, and no change of ours ever invalidates a journal or a list.
// Results hang below the record: record key -> (Abi: our code generator's version and options) ->
// text hash -> Metal library. A new Abi converts again; a text that comes out the same keeps its
// library.

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics::Psm::Cache {

// --- records -------------------------------------------------------------------------------------

// Variants the guest's state asks for (ShaderFlags of psm_spirv.h that are not our own options), and the one of ours
// that only ray kernels have (the others' records stay as they are).
enum Variant : uint32_t { VariantNone = 0, VariantFixupClip = 1, VariantFlipY = 2, VariantRectList = 4, VariantRayLimit = 8,
                       VariantNoDepthExport = 16, // 16: NPS5_PSM_DROP_DEPTH_EXPORT's pixel variant (its own record: a prepare builds it)
                       VariantKillEarly = 32 }; // 32: NPS5_PSM_FEEDBACK_EARLY=2's pixel variant (ShaderFlagKillEarly; pixel records only)

struct ShaderRecord {
	uint64_t guest   = 0; // GuestShader(): the guest program and its guest state
	uint64_t program = 0; // the guest program's digest alone (diagnostics; not part of the key)
	uint32_t stage   = 0; // ShaderType
	uint32_t variant = 0; // Variant bits
	uint32_t missing = 0; // pixel: input locations the vertex stage does not write

	[[nodiscard]] uint64_t Key() const;
	bool                   operator==(const ShaderRecord&) const = default;
};

// The guest identity of a translated program: Kyty's PermutationIdentity (pipelineList.h) of the
// feedback-free form and without the host's SIMD width, so that records agree with Kyty's journals
// and lists. Same words here, to need no Kyty header.
[[nodiscard]] uint64_t GuestShader(uint32_t stage, uint64_t hash, uint32_t user_data_count,
                                   uint32_t code_size, uint32_t wave_size, uint32_t user_data_base,
                                   uint32_t push_cursor, std::span<const uint32_t> static_state,
                                   std::span<const uint8_t> specialization);
// A pixel program with its mip statistics (psm_lodstats.h): the plain program's guest identity ^ this.
inline constexpr uint64_t CountingTwin = 0x6c6f647374617473ull;

// The fixed-function state of a pipeline as words, written field by field (no padding, unused fields
// left out): psm_cache_state.h.
using StateWords = std::vector<uint32_t>;

struct PipelineRecord {
	uint64_t   vertex   = 0; // ShaderRecord::Key() of the vertex or mesh stage
	uint64_t   fragment = 0; // 0: none
	StateWords state;

	[[nodiscard]] uint64_t Key() const;
	bool                   operator==(const PipelineRecord&) const = default;
};

struct Usage {
	uint64_t                 uses = 0; // sessions' use counts added up
	std::vector<std::string> levels;   // where it was first used, per session
};

// --- journal -------------------------------------------------------------------------------------

// Everything a journal (or several, merged) holds, in first-use order.
struct Records {
	struct Item {
		bool     pipeline = false;
		uint32_t index    = 0; // into shaders or pipelines
	};
	std::vector<ShaderRecord>           shaders;
	std::vector<PipelineRecord>         pipelines;
	std::vector<Item>                   order;
	std::unordered_map<uint64_t, Usage> usage; // by record key
	std::unordered_map<uint64_t, uint32_t> shader_index, pipeline_index; // key -> index

	// What reading found.
	uint64_t records = 0, duplicates = 0, damaged_bytes = 0;
	bool     torn_tail = false;

	// False: already there.
	bool Add(const ShaderRecord& record);
	bool Add(const PipelineRecord& record);
	// Union; what is here keeps its place, new records follow in their own order.
	void Merge(const Records& other);
};

// Journals of several sessions and machines: every record once, ordered by the earliest place it
// has in any of them (ties: the first journal's order). The result does not depend on how often a
// journal is given.
[[nodiscard]] Records MergeRecords(std::span<const Records> inputs);

// The file. Appending, one write(2) a record, so that a record is kept whatever happens to the
// process next; every record carries its size and checksum, and reading skips what is damaged.
[[nodiscard]] std::vector<uint8_t> EncodeRecord(const ShaderRecord& record);
[[nodiscard]] std::vector<uint8_t> EncodeRecord(const PipelineRecord& record);
[[nodiscard]] std::vector<uint8_t> EncodeLevel(const std::string& level);
[[nodiscard]] std::vector<uint8_t> EncodeUses(uint64_t key, uint64_t uses);
void                               DecodeRecords(std::span<const uint8_t> bytes, Records& out);
[[nodiscard]] bool                 ReadRecords(const std::filesystem::path& path, Records& out);
[[nodiscard]] std::vector<uint8_t> EncodeRecords(const Records& records); // all of them
// A journal or list file with these records (temporary file + rename).
bool WriteRecords(const std::filesystem::path& path, const Records& records);

class Journal {
public:
	~Journal() { Close(); }
	// Reads what is there (into `known`) and opens it for appending. False: not writable (the
	// journal is then off, not an error).
	bool Open(const std::filesystem::path& path, Records* known = nullptr);
	void Close(); // writes the use counts, syncs
	// Any thread. Writes the record the first time it is seen. True: it was new to the file.
	bool Note(const ShaderRecord& record);
	bool Note(const PipelineRecord& record);
	void Use(uint64_t key, uint64_t count = 1);
	void SetLevel(const std::string& level); // of the records that follow
	void Sync();                             // fsync when something was written since the last one
	[[nodiscard]] uint64_t Written() const { return m_written; }

private:
	bool NoteBytes(uint64_t key, const std::vector<uint8_t>& bytes);

	std::mutex                             m_mutex;
	int                                    m_fd    = -1;
	bool                                   m_dirty = false;
	uint64_t                               m_written = 0;
	std::string                            m_level, m_level_written;
	std::unordered_set<uint64_t>           m_seen;
	std::unordered_map<uint64_t, uint64_t> m_uses;
};

// --- prepare order -------------------------------------------------------------------------------

// The order to build records in: first-use order in windows of `window` records; in a window the
// shaders first, the biggest ones (size_of) first, then its pipelines. A pipeline whose shaders are
// not in the records is left out.
[[nodiscard]] std::vector<Records::Item> PrepareOrder(const Records&                                  records,
                                                      const std::function<uint64_t(const ShaderRecord&)>& size_of,
                                                      uint32_t window = 64);
// The scene a game starts in: that of the earliest record which names one. Empty: none does.
[[nodiscard]] std::string FirstScene(const Records& records);
// Whether a record was used in that scene, or nobody knows where.
[[nodiscard]] bool UsedIn(const Records& records, const Records::Item& item, const std::string& scene);
// Whether the first draw waits for a list's items (psm_cache_prepare.mm; NPS5_PSM_PREPARE_HOLD says how much of it): in a
// prepare run, while this Mac has not built the whole list once (prepared false), and, with warm_hold
// (NPS5_PSM_PREPARE_WARM_HOLD=1), in the first session after a prepare run too: the journal names no scene yet, so nothing
// the game draws first is the journal's. Metal's cache has every result then, so that wait is the seconds of loading them;
// without it the game's first frames build them live.
[[nodiscard]] bool HoldsList(bool prepared, bool prepare_run, bool warm_hold, const Records& journal);

// --- diagnostics ---------------------------------------------------------------------------------

struct Field {
	std::string name;
	uint32_t    value = 0;
};
using DescribeFn = std::function<std::vector<Field>(const StateWords&)>;
// Why `live` was not among `known`: the nearest record and what differs.
[[nodiscard]] std::string ExplainMiss(const ShaderRecord& live, const Records& known);
[[nodiscard]] std::string ExplainMiss(const PipelineRecord& live, const Records& known,
                                      const DescribeFn& describe);

// --- store ---------------------------------------------------------------------------------------

// Files of the store (nothing of ours ever deletes one): fewer than when the list was marked as built = the store was pruned or
// deleted, and the list has to be built again before the first draw (ps5audit 2026-12-20; the PS4 runtime's prepared.abi).
struct StoreCounts {
	uint64_t texts = 0, shaders = 0;
	bool     operator==(const StoreCounts&) const = default;
};

struct TextHash {
	uint64_t           low = 0, high = 0;
	bool               operator==(const TextHash&) const = default;
	[[nodiscard]] bool Empty() const { return low == 0 && high == 0; }
	[[nodiscard]] std::string Hex() const;
};
[[nodiscard]] TextHash HashText(std::string_view text);

struct StoredShader {
	uint64_t             spirv = 0; // digest of the SPIR-V the text was made from
	TextHash             text;
	std::vector<uint8_t> reflection; // EncodeReflection
};

// <dir>/shaders/<record key>-<abi>.psr and <dir>/text/<text hash>.msl (and metallib/, made
// offline). Files are written whole (temporary name + rename) and carry a checksum (a text: its
// name); a damaged one reads as absent. Nothing is ever deleted: other versions' entries stay.
class Store {
public:
	bool                                      Open(const std::filesystem::path& dir);
	[[nodiscard]] bool                        IsOpen() const { return !m_dir.empty(); }
	[[nodiscard]] std::optional<StoredShader> Find(uint64_t key, uint64_t abi) const;
	bool                                      Put(uint64_t key, uint64_t abi, const StoredShader& shader);
	[[nodiscard]] std::optional<std::string>  Text(const TextHash& hash) const;
	[[nodiscard]] uint64_t                    TextBytes(const TextHash& hash) const; // 0: absent
	// False: could not be written. True and nothing written when it is there already.
	bool PutText(const TextHash& hash, std::string_view text);
	// A library built ahead of time from a text; empty when there is none.
	[[nodiscard]] std::filesystem::path Metallib(const TextHash& hash, const std::string& compiler) const;
	// Files in text/ and shaders/ (temporaries not counted).
	[[nodiscard]] StoreCounts Count() const;

private:
	[[nodiscard]] std::filesystem::path ShaderPath(uint64_t key, uint64_t abi) const;
	[[nodiscard]] std::filesystem::path TextPath(const TextHash& hash) const;
	std::filesystem::path               m_dir;
};

// A record's entry is the text of the SPIR-V that one code generator made: the converter and our options (abi), and the
// recompiler's own switches and version (codegen: a digest of psm_program.cpp CodegenIdentity, the program cache's identity
// without diagnostic words). Before wolvperf12 (12-20) the store was keyed on abi alone, so a run with other recompiler words
// (KYTY_CFG_*: other SPIR-V for the same guest program) prepared the other words' text ahead and converted every such shader
// again while the game ran, in every session (Wolverine: reconverted=32 a run). Now entries are written under CodegenAbi(abi,
// codegen); one from before (under abi) is taken only when it was made from the very SPIR-V asked for (spirv != 0), and
// "any SPIR-V" (spirv == 0, the prepare's look-up) never takes it. codegen 0: the old key, as before (NPS5_PSM_STORE_CODEGEN=0).
[[nodiscard]] uint64_t CodegenAbi(uint64_t abi, uint64_t codegen);
struct CodegenFind {
	StoredShader shader;
	bool         legacy = false; // found under abi alone (made before the codegen key): the caller may write it again under it
};
[[nodiscard]] std::optional<CodegenFind> FindForCodegen(const Store& store, uint64_t key, uint64_t abi, uint64_t codegen,
                                                        uint64_t spirv);
// Which identity a store's un-keyed entries (abi alone) belong to: <store>/codegen.base, written the first time it is asked for.
// Then: the identity of the program cache file beside the store (programs: XXH3 of psm.programs.bin's header identity, as it
// was before this run saved anything; it was written by the runs that filled the store), else this run's (current). The base
// identity keeps the old key (KeyCodegen 0: no store or prepared list made before is redone), every other identity gets its own
// entries. A clone of a store made by other words (a CFG arm on a copy of the control's cache) thus never takes them.
[[nodiscard]] uint64_t StoreBaseCodegen(const std::filesystem::path& store_dir, uint64_t current, std::optional<uint64_t> programs);
[[nodiscard]] inline uint64_t KeyCodegen(uint64_t base, uint64_t current) {
	return current == base ? 0 : current;
}
// XXH3-64 of the identity in a program cache file's header (programDiskCache.cpp: "KYPROGC1", format, 0, size, identity);
// nullopt: no such file or not that format.
[[nodiscard]] std::optional<uint64_t> ProgramsFileIdentity(const std::filesystem::path& programs_bin);

// --- counters ------------------------------------------------------------------------------------

struct Kind {
	uint64_t store = 0, live = 0, failed = 0; // first uses this session: ready before it, built for it
};
struct Counters {
	Kind     shaders, pipelines, kernels;
	uint64_t known = 0, prepared = 0, to_prepare = 0, verified = 0, reconverted = 0, skipped_draws = 0;
	uint64_t wait_ns = 0, prepare_ns = 0;
	// Guest programs the recompiler translated (or compiled to SPIR-V) for a draw or dispatch because the program cache
	// (psm.programs.bin) did not have them: CPU work on the asking thread that no Metal counter shows (ps5audit 2026-12-20).
	uint64_t translations = 0;
	bool     preparing = false;
};
// "[psm] cache: ..." without the prefix; the shader gate reads it. live=0 in all three = warm.
[[nodiscard]] std::string FormatCounters(const Counters& c);
[[nodiscard]] bool        ParseCounters(const std::string& line, Counters& c);
// "[psm] live builds 10s: 0 (...)" without the prefix: what was built while the game ran, in the time between two looks
// at the counters and since the start. The gate of a title whose list is whole: 0 in each such line.
// The window's translations are inside the brackets and the session's after "since the start" ("(translations N)"); neither is
// part of the build count, so a gate that reads only the builds judges as before.
[[nodiscard]] std::string FormatLive(const Counters& before, const Counters& now);
[[nodiscard]] bool        ParseLive(const std::string& line, uint64_t& built);
// The translations of such a line, the window's and the session's. False: a line without them (an older library).
[[nodiscard]] bool ParseLiveTranslations(const std::string& line, uint64_t& window, uint64_t& session);

// --- what a built list was built into ------------------------------------------------------------

// "store texts=N shaders=M": the second line of <title>.prepared.
[[nodiscard]] std::string FormatStoreCounts(const StoreCounts& counts);
[[nodiscard]] bool        ParseStoreCounts(const std::string& line, StoreCounts& counts);
// Whether the store lost files since the line was written; why says what. A missing or unreadable line: false (a marker of an
// older library, nothing to compare).
[[nodiscard]] bool StoreShrank(const std::string& recorded_line, const StoreCounts& now, std::string* why = nullptr);

} // namespace Libs::Graphics::Psm::Cache

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_CACHE_H_
