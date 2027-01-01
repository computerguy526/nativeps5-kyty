// psmetal: the journal of shaders and pipelines a game uses and the store of their compiled results
// (psm_cache.h).

#include "graphics/psm/psm_cache.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sys/stat.h>
#include <unistd.h>
#include <xxhash.h>

namespace Libs::Graphics::Psm::Cache {

namespace {

// A journal record: header, then `size` payload bytes.
constexpr uint32_t RecordMagic    = 0x524d5350u; // "PSMR"
constexpr uint32_t MaxRecordBytes = 64u * 1024u;
enum RecordType : uint32_t { TypeShader = 1, TypePipeline = 2, TypeLevel = 3, TypeUses = 4 };
struct Header {
	uint32_t magic = RecordMagic;
	uint32_t type  = 0;
	uint32_t size  = 0;
	uint32_t zero  = 0;
	uint64_t hash  = 0; // of the payload, seeded with type and size
};
static_assert(sizeof(Header) == 24);

uint64_t PayloadHash(uint32_t type, const uint8_t* data, size_t size) {
	return XXH3_64bits_withSeed(data, size, (static_cast<uint64_t>(type) << 32u) | size);
}

template <typename T>
void Put(std::vector<uint8_t>& out, T value) {
	const auto* bytes = reinterpret_cast<const uint8_t*>(&value);
	out.insert(out.end(), bytes, bytes + sizeof(value));
}

std::vector<uint8_t> Frame(uint32_t type, const std::vector<uint8_t>& payload) {
	Header header;
	header.type = type;
	header.size = static_cast<uint32_t>(payload.size());
	header.hash = PayloadHash(type, payload.data(), payload.size());
	std::vector<uint8_t> out(sizeof(header));
	std::memcpy(out.data(), &header, sizeof(header));
	out.insert(out.end(), payload.begin(), payload.end());
	return out;
}

// ShaderType::Compute, and BuildStageStaticKey's host_subgroup_size (shaderStaticKey.cpp).
constexpr uint32_t ComputeStage = 4, ComputeHostWord = 2;

class Reader {
public:
	explicit Reader(std::span<const uint8_t> bytes): m_bytes(bytes) {}
	template <typename T>
	T Get() {
		T value {};
		if (m_failed || m_bytes.size() - m_at < sizeof(T)) {
			m_failed = true;
			return value;
		}
		std::memcpy(&value, m_bytes.data() + m_at, sizeof(T));
		m_at += sizeof(T);
		return value;
	}
	[[nodiscard]] size_t Left() const { return m_bytes.size() - m_at; }
	[[nodiscard]] bool   Done() const { return !m_failed && Left() == 0; }

private:
	std::span<const uint8_t> m_bytes;
	size_t                   m_at     = 0;
	bool                     m_failed = false;
};

bool ReadWhole(const std::filesystem::path& path, std::vector<uint8_t>& out) {
	std::ifstream in(path, std::ios::binary);
	if (!in) {
		return false;
	}
	out.assign(std::istreambuf_iterator<char>(in), {});
	return !in.bad();
}

bool WriteAll(int fd, const uint8_t* data, size_t size) {
	while (size != 0) {
		const auto n = ::write(fd, data, size);
		if (n < 0) {
			if (errno == EINTR) {
				continue;
			}
			return false;
		}
		data += n;
		size -= static_cast<size_t>(n);
	}
	return true;
}

// Whole or not at all: temporary file, then rename. sync: for the few files that must survive the
// machine going down (a text can always be made again).
bool WriteWhole(const std::filesystem::path& path, const void* data, size_t size, bool sync) {
	static std::atomic<uint64_t> serial {0};
	auto                         temporary = path;
	temporary += ".tmp" + std::to_string(::getpid()) + "." + std::to_string(serial.fetch_add(1));
	const int fd = ::open(temporary.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
	if (fd < 0) {
		return false;
	}
	const bool written = WriteAll(fd, static_cast<const uint8_t*>(data), size) && (!sync || ::fsync(fd) == 0);
	::close(fd);
	std::error_code error;
	if (written) {
		std::filesystem::rename(temporary, path, error);
	}
	if (!written || error) {
		std::filesystem::remove(temporary, error);
		return false;
	}
	return true;
}

std::string Hex64(uint64_t value) {
	char text[20];
	std::snprintf(text, sizeof(text), "%016" PRIx64, value);
	return text;
}

uint64_t HashWords(std::span<const uint32_t> words, uint64_t seed) {
	return XXH3_64bits_withSeed(words.data(), words.size_bytes(), seed);
}

const char* StageText(uint32_t stage) {
	switch (stage) { // ShaderType
		case 1: return "vs";
		case 2: return "ps";
		case 4: return "cs";
		case 5: return "ms";
		default: return "shader";
	}
}

} // namespace

// --- records -------------------------------------------------------------------------------------

uint64_t ShaderRecord::Key() const {
	const uint32_t words[] {0x50535348u /* never 0 */, static_cast<uint32_t>(guest),
	                        static_cast<uint32_t>(guest >> 32u), stage, variant, missing};
	const auto     key = HashWords(words, 1);
	return key != 0 ? key : 1;
}

uint64_t PipelineRecord::Key() const {
	std::vector<uint32_t> words {static_cast<uint32_t>(vertex), static_cast<uint32_t>(vertex >> 32u),
	                             static_cast<uint32_t>(fragment), static_cast<uint32_t>(fragment >> 32u),
	                             static_cast<uint32_t>(state.size())};
	words.insert(words.end(), state.begin(), state.end());
	const auto key = HashWords(words, 2);
	return key != 0 ? key : 1;
}

uint64_t GuestShader(uint32_t stage, uint64_t hash, uint32_t user_data_count, uint32_t code_size,
                     uint32_t wave_size, uint32_t user_data_base, uint32_t push_cursor,
                     std::span<const uint32_t> static_state, std::span<const uint8_t> specialization) {
	std::vector<uint32_t> words {stage,
	                             static_cast<uint32_t>(hash),
	                             static_cast<uint32_t>(hash >> 32u),
	                             user_data_count,
	                             code_size,
	                             wave_size,
	                             user_data_base,
	                             0u, // the feedback-free form
	                             push_cursor,
	                             static_cast<uint32_t>(static_state.size())};
	words.insert(words.end(), static_state.begin(), static_state.end());
	// The one word of a compute shader's state that is the host's (its SIMD group width).
	if (stage == ComputeStage && static_state.size() > ComputeHostWord) {
		words[words.size() - static_state.size() + ComputeHostWord] = 0;
	}
	return XXH3_64bits_withSeed(specialization.data(), specialization.size(),
	                            XXH3_64bits(words.data(), words.size() * sizeof(uint32_t)));
}

// --- journal -------------------------------------------------------------------------------------

bool Records::Add(const ShaderRecord& record) {
	const auto index = static_cast<uint32_t>(shaders.size());
	if (!shader_index.try_emplace(record.Key(), index).second) {
		return false;
	}
	shaders.push_back(record);
	order.push_back({false, index});
	return true;
}

bool Records::Add(const PipelineRecord& record) {
	const auto index = static_cast<uint32_t>(pipelines.size());
	if (!pipeline_index.try_emplace(record.Key(), index).second) {
		return false;
	}
	pipelines.push_back(record);
	order.push_back({true, index});
	return true;
}

void Records::Merge(const Records& other) {
	for (const auto& item: other.order) {
		if (item.pipeline) {
			Add(other.pipelines[item.index]);
		} else {
			Add(other.shaders[item.index]);
		}
	}
	for (const auto& [key, u]: other.usage) {
		auto& mine = usage[key];
		mine.uses += u.uses;
		for (const auto& level: u.levels) {
			if (std::find(mine.levels.begin(), mine.levels.end(), level) == mine.levels.end()) {
				mine.levels.push_back(level);
			}
		}
	}
}

Records MergeRecords(std::span<const Records> inputs) {
	struct Place {
		uint64_t at = 0;
		size_t   input = 0, position = 0;
	};
	struct Entry {
		const Records* from = nullptr;
		Records::Item  item;
		Place          place;
	};
	std::unordered_map<uint64_t, size_t> seen; // key -> entries index
	std::vector<Entry>                   entries;
	Records                              out;
	for (size_t n = 0; n < inputs.size(); n++) {
		const auto& in = inputs[n];
		for (size_t i = 0; i < in.order.size(); i++) {
			const auto& item = in.order[i];
			const auto  key  = item.pipeline ? in.pipelines[item.index].Key() : in.shaders[item.index].Key();
			const auto [it, added] = seen.try_emplace(key, entries.size());
			if (added) {
				entries.push_back({&in, item, {i, n, i}});
			} else if (i < entries[it->second].place.at) {
				entries[it->second].place.at = i;
			}
		}
	}
	// A pipeline comes after its shaders, wherever those were first seen: a shader has a smaller
	// place than the pipeline in the journal that holds both, so the smallest places keep that too,
	// except for ties, which the shader wins.
	std::stable_sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
		if (a.place.at != b.place.at) return a.place.at < b.place.at;
		if (a.item.pipeline != b.item.pipeline) return !a.item.pipeline;
		return a.place.input < b.place.input;
	});
	for (const auto& e: entries) {
		if (e.item.pipeline) {
			out.Add(e.from->pipelines[e.item.index]);
		} else {
			out.Add(e.from->shaders[e.item.index]);
		}
	}
	for (const auto& in: inputs) {
		Records usage;
		usage.usage = in.usage;
		out.Merge(usage);
	}
	return out;
}

std::vector<uint8_t> EncodeRecord(const ShaderRecord& r) {
	std::vector<uint8_t> p;
	Put(p, r.guest);
	Put(p, r.program);
	Put(p, r.stage);
	Put(p, r.variant);
	Put(p, r.missing);
	return Frame(TypeShader, p);
}

std::vector<uint8_t> EncodeRecord(const PipelineRecord& r) {
	std::vector<uint8_t> p;
	Put(p, r.vertex);
	Put(p, r.fragment);
	Put(p, static_cast<uint32_t>(r.state.size()));
	for (const auto word: r.state) {
		Put(p, word);
	}
	return Frame(TypePipeline, p);
}

std::vector<uint8_t> EncodeLevel(const std::string& level) {
	const auto size = std::min<size_t>(level.size(), 256);
	return Frame(TypeLevel, {level.begin(), level.begin() + static_cast<std::ptrdiff_t>(size)});
}

std::vector<uint8_t> EncodeUses(uint64_t key, uint64_t uses) {
	std::vector<uint8_t> p;
	Put(p, key);
	Put(p, uses);
	return Frame(TypeUses, p);
}

void DecodeRecords(std::span<const uint8_t> bytes, Records& out) {
	size_t      at = 0;
	std::string level;
	const auto  first_use = [&](uint64_t key) {
		if (!level.empty()) {
			out.usage[key].levels.push_back(level);
		}
	};
	while (at < bytes.size()) {
		const auto left = bytes.size() - at;
		Header     header;
		bool       good = left >= sizeof(header);
		if (good) {
			std::memcpy(&header, bytes.data() + at, sizeof(header));
			good = header.magic == RecordMagic && header.size <= MaxRecordBytes && header.zero == 0 &&
			       header.size <= left - sizeof(header) &&
			       header.hash == PayloadHash(header.type, bytes.data() + at + sizeof(header), header.size);
		}
		if (!good) {
			// Damaged (a write cut short by a crash, or a bad block): go on at the next record.
			const uint32_t magic = RecordMagic;
			const auto*    begin = bytes.data() + at + 1;
			const auto*    found = std::search(begin, bytes.data() + bytes.size(),
                                               reinterpret_cast<const uint8_t*>(&magic),
                                               reinterpret_cast<const uint8_t*>(&magic) + sizeof(magic));
			const auto next = static_cast<size_t>(found - bytes.data());
			out.damaged_bytes += next - at;
			if (next >= bytes.size()) {
				out.torn_tail = true;
			}
			at = next;
			continue;
		}
		const std::span payload(bytes.data() + at + sizeof(header), header.size);
		at += sizeof(header) + header.size;
		out.records++;
		Reader r(payload);
		switch (header.type) {
			case TypeShader: {
				ShaderRecord s;
				s.guest   = r.Get<uint64_t>();
				s.program = r.Get<uint64_t>();
				s.stage   = r.Get<uint32_t>();
				s.variant = r.Get<uint32_t>();
				s.missing = r.Get<uint32_t>();
				if (r.Done()) {
					if (out.Add(s)) {
						first_use(s.Key());
					} else {
						out.duplicates++;
					}
				}
				break;
			}
			case TypePipeline: {
				PipelineRecord p;
				p.vertex   = r.Get<uint64_t>();
				p.fragment = r.Get<uint64_t>();
				const auto count = r.Get<uint32_t>();
				if (r.Left() == size_t {count} * sizeof(uint32_t)) {
					p.state.resize(count);
					for (auto& word: p.state) {
						word = r.Get<uint32_t>();
					}
					if (r.Done()) {
						if (out.Add(p)) {
							first_use(p.Key());
						} else {
							out.duplicates++;
						}
					}
				}
				break;
			}
			case TypeLevel: level.assign(payload.begin(), payload.end()); break;
			case TypeUses: {
				const auto key  = r.Get<uint64_t>();
				const auto uses = r.Get<uint64_t>();
				if (r.Done()) {
					out.usage[key].uses += uses;
				}
				break;
			}
			default: break; // a later version's record
		}
	}
}

bool ReadRecords(const std::filesystem::path& path, Records& out) {
	std::vector<uint8_t> bytes;
	if (!ReadWhole(path, bytes)) {
		return false;
	}
	DecodeRecords(bytes, out);
	return true;
}

std::vector<uint8_t> EncodeRecords(const Records& records) {
	std::vector<uint8_t> bytes;
	std::string          level;
	const auto           append = [&](const std::vector<uint8_t>& b) { bytes.insert(bytes.end(), b.begin(), b.end()); };
	const auto           place  = [&](uint64_t key) {
        const auto it = records.usage.find(key);
        const auto& at = it != records.usage.end() && !it->second.levels.empty() ? it->second.levels.front() : std::string();
        if (at != level) {
            level = at;
            append(EncodeLevel(level));
        }
	};
	for (const auto& item: records.order) {
		if (item.pipeline) {
			place(records.pipelines[item.index].Key());
			append(EncodeRecord(records.pipelines[item.index]));
		} else {
			place(records.shaders[item.index].Key());
			append(EncodeRecord(records.shaders[item.index]));
		}
	}
	std::map<uint64_t, uint64_t> uses; // (ordered: equal records give equal files)
	for (const auto& [key, u]: records.usage) {
		if (u.uses != 0) {
			uses[key] = u.uses;
		}
	}
	for (const auto& [key, count]: uses) {
		append(EncodeUses(key, count));
	}
	return bytes;
}

bool WriteRecords(const std::filesystem::path& path, const Records& records) {
	const auto bytes = EncodeRecords(records);
	return WriteWhole(path, bytes.data(), bytes.size(), true);
}

bool Journal::Open(const std::filesystem::path& path, Records* known) {
	Records records;
	(void)ReadRecords(path, records);
	std::scoped_lock lock(m_mutex);
	if (m_fd >= 0) {
		return true;
	}
	for (const auto& [key, index]: records.shader_index) {
		m_seen.insert(key);
	}
	for (const auto& [key, index]: records.pipeline_index) {
		m_seen.insert(key);
	}
	if (known != nullptr) {
		*known = std::move(records);
	}
	std::error_code error;
	std::filesystem::create_directories(path.parent_path(), error);
	m_fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
	return m_fd >= 0;
}

void Journal::Close() {
	{
		std::scoped_lock lock(m_mutex);
		if (m_fd < 0) {
			return;
		}
		std::vector<uint8_t> bytes;
		for (const auto& [key, uses]: m_uses) {
			const auto record = EncodeUses(key, uses);
			bytes.insert(bytes.end(), record.begin(), record.end());
		}
		m_uses.clear();
		if (!bytes.empty()) {
			(void)WriteAll(m_fd, bytes.data(), bytes.size());
			m_dirty = true;
		}
	}
	Sync();
	std::scoped_lock lock(m_mutex);
	if (m_fd >= 0) {
		::close(m_fd);
		m_fd = -1;
	}
}

bool Journal::NoteBytes(uint64_t key, const std::vector<uint8_t>& bytes) {
	std::scoped_lock lock(m_mutex);
	if (!m_seen.insert(key).second) {
		return false;
	}
	if (m_fd >= 0) {
		std::vector<uint8_t> out;
		if (m_level != m_level_written) {
			out             = EncodeLevel(m_level);
			m_level_written = m_level;
		}
		out.insert(out.end(), bytes.begin(), bytes.end());
		if (WriteAll(m_fd, out.data(), out.size())) {
			m_written++;
			m_dirty = true;
		}
	}
	return true;
}

bool Journal::Note(const ShaderRecord& record) {
	return NoteBytes(record.Key(), EncodeRecord(record));
}
bool Journal::Note(const PipelineRecord& record) {
	return NoteBytes(record.Key(), EncodeRecord(record));
}

void Journal::Use(uint64_t key, uint64_t count) {
	std::scoped_lock lock(m_mutex);
	m_uses[key] += count;
}

void Journal::SetLevel(const std::string& level) {
	std::scoped_lock lock(m_mutex);
	m_level = level;
}

void Journal::Sync() {
	int fd = -1;
	{
		std::scoped_lock lock(m_mutex);
		if (m_fd < 0 || !m_dirty) {
			return;
		}
		m_dirty = false;
		fd      = ::dup(m_fd); // the sync may take long: not under the lock
	}
	if (fd >= 0) {
		(void)::fsync(fd);
		::close(fd);
	}
}

// --- prepare order -------------------------------------------------------------------------------

std::vector<Records::Item> PrepareOrder(const Records&                                  records,
                                        const std::function<uint64_t(const ShaderRecord&)>& size_of,
                                        uint32_t                                        window) {
	std::vector<Records::Item> out;
	out.reserve(records.order.size());
	window = std::max(window, 1u);
	for (size_t from = 0; from < records.order.size(); from += window) {
		const auto to = std::min(records.order.size(), from + window);
		std::vector<std::pair<uint64_t, Records::Item>> shaders;
		for (auto i = from; i < to; i++) {
			if (!records.order[i].pipeline) {
				shaders.emplace_back(size_of ? size_of(records.shaders[records.order[i].index]) : 0, records.order[i]);
			}
		}
		std::stable_sort(shaders.begin(), shaders.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
		for (const auto& s: shaders) {
			out.push_back(s.second);
		}
		for (auto i = from; i < to; i++) {
			const auto& item = records.order[i];
			if (!item.pipeline) {
				continue;
			}
			const auto& p = records.pipelines[item.index];
			if (records.shader_index.contains(p.vertex) && (p.fragment == 0 || records.shader_index.contains(p.fragment))) {
				out.push_back(item);
			}
		}
	}
	return out;
}

namespace {
const Usage* UsageOf(const Records& records, const Records::Item& item) {
	const auto it = records.usage.find(item.pipeline ? records.pipelines[item.index].Key() : records.shaders[item.index].Key());
	return it != records.usage.end() ? &it->second : nullptr;
}
} // namespace

std::string FirstScene(const Records& records) {
	for (const auto& item: records.order) {
		if (const auto* usage = UsageOf(records, item); usage != nullptr && !usage->levels.empty()) {
			return usage->levels.front();
		}
	}
	return {};
}

bool UsedIn(const Records& records, const Records::Item& item, const std::string& scene) {
	const auto* usage = UsageOf(records, item);
	return usage == nullptr || usage->levels.empty() || std::ranges::find(usage->levels, scene) != usage->levels.end();
}

bool HoldsList(bool prepared, bool prepare_run, bool warm_hold, const Records& journal) {
	return prepare_run || !prepared || (warm_hold && FirstScene(journal).empty());
}

// --- diagnostics ---------------------------------------------------------------------------------

std::string ExplainMiss(const ShaderRecord& live, const Records& known) {
	const std::string head = std::string(StageText(live.stage)) + " " + Hex64(live.program) + " key " + Hex64(live.Key());
	const ShaderRecord *same_guest = nullptr, *same_program = nullptr;
	uint32_t            programs = 0;
	for (const auto& k: known.shaders) {
		if (k.guest == live.guest && k.stage == live.stage) {
			same_guest = &k;
		}
		if (k.program == live.program && k.stage == live.stage && live.program != 0) {
			same_program = same_program == nullptr ? &k : same_program;
			programs++;
		}
	}
	if (known.shader_index.contains(live.Key())) {
		return head + ": known, but its result was not in the store";
	}
	if (same_guest != nullptr) {
		std::string text = head + ": same guest shader as " + Hex64(same_guest->Key()) + "; differs:";
		if (same_guest->variant != live.variant) {
			text += " variant=" + std::to_string(live.variant) + " (known: " + std::to_string(same_guest->variant) + ")";
		}
		if (same_guest->missing != live.missing) {
			char part[64];
			std::snprintf(part, sizeof(part), " missing=%x (known: %x)", live.missing, same_guest->missing);
			text += part;
		}
		return text;
	}
	if (same_program != nullptr) {
		return head + ": " + std::to_string(programs) + " known with this guest program, each with other guest state (nearest " +
		       Hex64(same_program->Key()) + ")";
	}
	return head + ": a guest program no record names";
}

std::string ExplainMiss(const PipelineRecord& live, const Records& known, const DescribeFn& describe) {
	const std::string head = "pipeline " + Hex64(live.Key()) + " (vs " + Hex64(live.vertex) + " ps " + Hex64(live.fragment) + ")";
	if (known.pipeline_index.contains(live.Key())) {
		return head + ": known, but not built yet";
	}
	const PipelineRecord* best = nullptr;
	size_t                best_differences = SIZE_MAX;
	std::string           best_text;
	uint32_t              same_vertex = 0, same_fragment = 0;
	const auto            mine = describe ? describe(live.state) : std::vector<Field> {};
	for (const auto& k: known.pipelines) {
		if (k.vertex != live.vertex || k.fragment != live.fragment) {
			same_vertex += k.vertex == live.vertex ? 1 : 0;
			same_fragment += k.fragment == live.fragment && live.fragment != 0 ? 1 : 0;
			continue;
		}
		std::map<std::string, uint32_t> theirs;
		for (const auto& f: describe ? describe(k.state) : std::vector<Field> {}) {
			theirs[f.name] = f.value;
		}
		size_t      differences = 0;
		std::string text;
		const auto  add = [&](const std::string& part) {
			if (differences++ < 8) {
				text += (text.empty() ? "" : ", ") + part;
			}
		};
		for (const auto& f: mine) {
			const auto it = theirs.find(f.name);
			if (it == theirs.end()) {
				add(f.name + "=" + std::to_string(f.value) + " (known: none)");
				continue;
			}
			if (it->second != f.value) {
				add(f.name + "=" + std::to_string(f.value) + " (known: " + std::to_string(it->second) + ")");
			}
			theirs.erase(it);
		}
		for (const auto& [name, value]: theirs) {
			add(name + "=none (known: " + std::to_string(value) + ")");
		}
		if (differences < best_differences) {
			best             = &k;
			best_differences = differences;
			best_text        = std::move(text);
		}
	}
	if (best != nullptr) {
		return head + ": same shaders as " + Hex64(best->Key()) + "; " + std::to_string(best_differences) +
		       " field(s) differ: " + best_text;
	}
	if (same_vertex != 0 || same_fragment != 0) {
		return head + ": no record pairs these shaders (" + std::to_string(same_vertex) + " with the vertex stage, " +
		       std::to_string(same_fragment) + " with the pixel stage)";
	}
	return head + ": no record names either stage";
}

// --- store ---------------------------------------------------------------------------------------

TextHash HashText(std::string_view text) {
	const auto h = XXH3_128bits(text.data(), text.size());
	return {h.low64, h.high64};
}

std::string TextHash::Hex() const {
	return Hex64(high) + Hex64(low);
}

bool Store::Open(const std::filesystem::path& dir) {
	std::error_code error;
	for (const char* sub: {"shaders", "text", "metallib"}) {
		std::filesystem::create_directories(dir / sub, error);
		if (error) {
			m_dir.clear();
			return false;
		}
	}
	m_dir = dir;
	return true;
}

std::filesystem::path Store::ShaderPath(uint64_t key, uint64_t abi) const {
	return m_dir / "shaders" / (Hex64(key) + "-" + Hex64(abi) + ".psr");
}
std::filesystem::path Store::TextPath(const TextHash& hash) const {
	return m_dir / "text" / (hash.Hex() + ".msl");
}

namespace {
constexpr uint32_t StoredMagic = 0x31525350u; // "PSR1"
} // namespace

std::optional<StoredShader> Store::Find(uint64_t key, uint64_t abi) const {
	std::vector<uint8_t> bytes;
	if (m_dir.empty() || !ReadWhole(ShaderPath(key, abi), bytes) || bytes.size() < 8) {
		return std::nullopt;
	}
	const auto body = bytes.size() - 8;
	uint64_t   hash = 0;
	std::memcpy(&hash, bytes.data() + body, 8);
	if (hash != XXH3_64bits(bytes.data(), body)) {
		return std::nullopt;
	}
	Reader       r(std::span(bytes.data(), body));
	StoredShader out;
	if (r.Get<uint32_t>() != StoredMagic || r.Get<uint64_t>() != key || r.Get<uint64_t>() != abi) {
		return std::nullopt;
	}
	out.spirv        = r.Get<uint64_t>();
	out.text.low     = r.Get<uint64_t>();
	out.text.high    = r.Get<uint64_t>();
	const auto count = r.Get<uint32_t>();
	if (r.Left() != count) {
		return std::nullopt;
	}
	out.reflection.assign(bytes.begin() + static_cast<std::ptrdiff_t>(body - count),
	                      bytes.begin() + static_cast<std::ptrdiff_t>(body));
	return out;
}

bool Store::Put(uint64_t key, uint64_t abi, const StoredShader& shader) {
	if (m_dir.empty()) {
		return false;
	}
	std::vector<uint8_t> bytes;
	Cache::Put(bytes, StoredMagic);
	Cache::Put(bytes, key);
	Cache::Put(bytes, abi);
	Cache::Put(bytes, shader.spirv);
	Cache::Put(bytes, shader.text.low);
	Cache::Put(bytes, shader.text.high);
	Cache::Put(bytes, static_cast<uint32_t>(shader.reflection.size()));
	bytes.insert(bytes.end(), shader.reflection.begin(), shader.reflection.end());
	Cache::Put(bytes, static_cast<uint64_t>(XXH3_64bits(bytes.data(), bytes.size())));
	return WriteWhole(ShaderPath(key, abi), bytes.data(), bytes.size(), false);
}

uint64_t CodegenAbi(uint64_t abi, uint64_t codegen) {
	if (codegen == 0) return abi;
	const uint64_t words[2] = {abi, codegen};
	const auto     mixed    = static_cast<uint64_t>(XXH3_64bits(words, sizeof(words)));
	return mixed != abi ? mixed : mixed ^ 1u; // (never the old key)
}

std::optional<CodegenFind> FindForCodegen(const Store& store, uint64_t key, uint64_t abi, uint64_t codegen, uint64_t spirv) {
	const auto fits = [&](const std::optional<StoredShader>& found) { return found.has_value() && (spirv == 0 || found->spirv == spirv); };
	if (codegen == 0) {
		auto found = store.Find(key, abi);
		if (!fits(found)) return std::nullopt;
		return CodegenFind {std::move(*found), false};
	}
	if (auto found = store.Find(key, CodegenAbi(abi, codegen)); fits(found)) {
		return CodegenFind {std::move(*found), false};
	}
	if (spirv == 0) return std::nullopt; // an old entry may hold another code generator's text
	auto found = store.Find(key, abi);
	if (!fits(found)) return std::nullopt;
	return CodegenFind {std::move(*found), true};
}

uint64_t StoreBaseCodegen(const std::filesystem::path& store_dir, uint64_t current, std::optional<uint64_t> programs) {
	const auto path = store_dir / "codegen.base";
	{
		std::ifstream in(path);
		std::string   text;
		if (in >> text && text.size() == 16 && text.find_first_not_of("0123456789abcdef") == std::string::npos) {
			return std::stoull(text, nullptr, 16);
		}
	}
	const uint64_t base = programs.value_or(current);
	std::error_code error;
	std::filesystem::create_directories(store_dir, error);
	const auto text = Hex64(base) + "\n";
	(void)WriteWhole(path, text.data(), text.size(), false);
	return base;
}

std::optional<uint64_t> ProgramsFileIdentity(const std::filesystem::path& programs_bin) {
	std::ifstream in(programs_bin, std::ios::binary);
	char          head[24] = {};
	if (!in.read(head, sizeof(head)) || std::memcmp(head, "KYPROGC1", 8) != 0) return std::nullopt;
	uint64_t size = 0;
	std::memcpy(&size, head + 16, 8);
	if (size == 0 || size > (1u << 20u)) return std::nullopt;
	std::vector<char> identity(static_cast<size_t>(size));
	if (!in.read(identity.data(), static_cast<std::streamsize>(size))) return std::nullopt;
	return static_cast<uint64_t>(XXH3_64bits(identity.data(), identity.size()));
}

std::optional<std::string> Store::Text(const TextHash& hash) const {
	std::vector<uint8_t> bytes;
	if (m_dir.empty() || hash.Empty() || !ReadWhole(TextPath(hash), bytes) || bytes.empty()) {
		return std::nullopt;
	}
	std::string text(bytes.begin(), bytes.end());
	if (!(HashText(text) == hash)) {
		return std::nullopt;
	}
	return text;
}

uint64_t Store::TextBytes(const TextHash& hash) const {
	std::error_code error;
	const auto      size = m_dir.empty() ? 0 : std::filesystem::file_size(TextPath(hash), error);
	return error ? 0 : size;
}

bool Store::PutText(const TextHash& hash, std::string_view text) {
	if (m_dir.empty() || text.empty()) {
		return false;
	}
	// There already, and whole? (A damaged one is written again.)
	if (TextBytes(hash) == text.size() && Text(hash).has_value()) {
		return true;
	}
	return WriteWhole(TextPath(hash), text.data(), text.size(), false);
}

StoreCounts Store::Count() const {
	StoreCounts counts;
	if (m_dir.empty()) {
		return counts;
	}
	const auto files = [&](const char* sub, const char* ending) {
		uint64_t        n = 0;
		std::error_code error;
		for (auto it = std::filesystem::directory_iterator(m_dir / sub, error); !error && it != std::filesystem::directory_iterator();
		     it.increment(error)) {
			if (it->path().extension() == ending) {
				n++;
			}
		}
		return n;
	};
	counts.texts   = files("text", ".msl");
	counts.shaders = files("shaders", ".psr");
	return counts;
}

std::filesystem::path Store::Metallib(const TextHash& hash, const std::string& compiler) const {
	if (m_dir.empty()) {
		return {};
	}
	auto            path = m_dir / "metallib" / (hash.Hex() + "-" + compiler + ".metallib");
	std::error_code error;
	return std::filesystem::exists(path, error) ? path : std::filesystem::path {};
}

// --- counters ------------------------------------------------------------------------------------

std::string FormatCounters(const Counters& c) {
	char text[512];
	std::snprintf(text, sizeof(text),
	              "cache: shaders store=%" PRIu64 " live=%" PRIu64 " failed=%" PRIu64
	              "; pipelines store=%" PRIu64 " live=%" PRIu64 " failed=%" PRIu64
	              "; kernels store=%" PRIu64 " live=%" PRIu64 " failed=%" PRIu64
	              "; known=%" PRIu64 " prepared=%" PRIu64 "/%" PRIu64 " in %.1f s%s; reconverted=%" PRIu64
	              " same-text=%" PRIu64 "; skipped draws=%" PRIu64 " wait=%.1f ms",
	              c.shaders.store, c.shaders.live, c.shaders.failed, c.pipelines.store, c.pipelines.live,
	              c.pipelines.failed, c.kernels.store, c.kernels.live, c.kernels.failed, c.known, c.prepared,
	              c.to_prepare, static_cast<double>(c.prepare_ns) / 1e9, c.preparing ? " (running)" : "", c.reconverted,
	              c.verified, c.skipped_draws, static_cast<double>(c.wait_ns) / 1e6);
	return text;
}

std::string FormatLive(const Counters& before, const Counters& now) {
	const uint64_t s = now.shaders.live - before.shaders.live, p = now.pipelines.live - before.pipelines.live,
	               k = now.kernels.live - before.kernels.live, t = now.translations - before.translations;
	char           text[320];
	std::snprintf(text, sizeof(text),
	              "live builds 10s: %" PRIu64 " (shaders %" PRIu64 " pipelines %" PRIu64 " kernels %" PRIu64 " translations %" PRIu64
	              "), %" PRIu64 " since the start (translations %" PRIu64 ")%s",
	              s + p + k, s, p, k, t, now.shaders.live + now.pipelines.live + now.kernels.live, now.translations,
	              now.preparing ? ", the list is still being built" : "");
	return text;
}

bool ParseLiveTranslations(const std::string& line, uint64_t& window, uint64_t& session) {
	const auto at = line.find("live builds 10s: ");
	if (at == std::string::npos) {
		return false;
	}
	const auto in   = line.find(" translations ", at);
	const auto then = line.find(" since the start (translations ", at);
	return in != std::string::npos && then != std::string::npos && in < then &&
	       std::sscanf(line.c_str() + in, " translations %" SCNu64 ")", &window) == 1 &&
	       std::sscanf(line.c_str() + then, " since the start (translations %" SCNu64 ")", &session) == 1;
}

std::string FormatStoreCounts(const StoreCounts& counts) {
	char text[96];
	std::snprintf(text, sizeof(text), "store texts=%" PRIu64 " shaders=%" PRIu64, counts.texts, counts.shaders);
	return text;
}

bool ParseStoreCounts(const std::string& line, StoreCounts& counts) {
	StoreCounts read;
	char        end = 0;
	if (std::sscanf(line.c_str(), "store texts=%" SCNu64 " shaders=%" SCNu64 "%c", &read.texts, &read.shaders, &end) != 2) {
		return false;
	}
	counts = read;
	return true;
}

bool StoreShrank(const std::string& recorded_line, const StoreCounts& now, std::string* why) {
	StoreCounts then;
	if (!ParseStoreCounts(recorded_line, then) || (now.texts >= then.texts && now.shaders >= then.shaders)) {
		return false;
	}
	if (why != nullptr) {
		char text[200];
		std::snprintf(text, sizeof(text), "the store has %" PRIu64 " texts and %" PRIu64 " shader entries, %" PRIu64 " and %" PRIu64
		                                  " when the list was built",
		              now.texts, now.shaders, then.texts, then.shaders);
		*why = text;
	}
	return true;
}

bool ParseLive(const std::string& line, uint64_t& built) {
	const auto at = line.find("live builds 10s: ");
	return at != std::string::npos && std::sscanf(line.c_str() + at, "live builds 10s: %" SCNu64 " (", &built) == 1;
}

bool ParseCounters(const std::string& line, Counters& c) {
	const auto at = line.find("cache: shaders store=");
	if (at == std::string::npos) {
		return false;
	}
	double prepare = 0, wait = 0;
	c        = {};
	const int n = std::sscanf(line.c_str() + at,
	                          "cache: shaders store=%" SCNu64 " live=%" SCNu64 " failed=%" SCNu64
	                          "; pipelines store=%" SCNu64 " live=%" SCNu64 " failed=%" SCNu64
	                          "; kernels store=%" SCNu64 " live=%" SCNu64 " failed=%" SCNu64
	                          "; known=%" SCNu64 " prepared=%" SCNu64 "/%" SCNu64 " in %lf s",
	                          &c.shaders.store, &c.shaders.live, &c.shaders.failed, &c.pipelines.store,
	                          &c.pipelines.live, &c.pipelines.failed, &c.kernels.store, &c.kernels.live,
	                          &c.kernels.failed, &c.known, &c.prepared, &c.to_prepare, &prepare);
	if (n != 13) {
		return false;
	}
	c.prepare_ns     = static_cast<uint64_t>(prepare * 1e9);
	c.preparing      = line.find("(running)", at) != std::string::npos;
	const auto tail  = line.find("; reconverted=", at);
	if (tail != std::string::npos) {
		(void)std::sscanf(line.c_str() + tail,
		                  "; reconverted=%" SCNu64 " same-text=%" SCNu64 "; skipped draws=%" SCNu64 " wait=%lf ms",
		                  &c.reconverted, &c.verified, &c.skipped_draws, &wait);
		c.wait_ns = static_cast<uint64_t>(wait * 1e6);
	}
	return true;
}

} // namespace Libs::Graphics::Psm::Cache
