// psmetal: this session's shader/pipeline journal, store and counters (psm_cache_run.h).

#include "graphics/psm/psm_cache_run.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

namespace Libs::Graphics::Psm::Cache {

namespace {

struct State {
	std::mutex            mutex;
	bool                  open = false, diag = false;
	uint32_t              diag_lines = 0;
	std::filesystem::path dir;
	std::string           name; // of the title's own files
	Journal               journal;
	Store                 store;
	Records               known;
	DescribeFn            describe;
	Counters              counters;
	std::string           reported;
};

State& S() {
	static auto* state = new State; // never destroyed: used until exit
	return *state;
}

bool EnvOn(const char* name) {
	const char* v = std::getenv(name);
	return v != nullptr && *v != 0 && std::strcmp(v, "0") != 0;
}

// The scene the game is in, as the runtime's file system names it (the last folder it opened scene
// files in): the tag of new records. Empty without it.
std::string Scene() {
	using Fn             = const char* (*)();
	static const auto fn = reinterpret_cast<Fn>(::dlsym(RTLD_DEFAULT, "nps5_vfs_current_scene"));
	std::string       out;
	if (fn != nullptr) {
		if (const char* name = fn(); name != nullptr) {
			for (; *name > ' ' && *name < 127 && out.size() < 64; name++) {
				out += *name;
			}
		}
	}
	return out;
}

// One line for each live build, up to 256.
template <typename Record>
void Diagnose(const Record& record, const char* kind) {
	auto& s = S();
	{
		std::scoped_lock lock(s.mutex);
		if (!s.diag || s.diag_lines >= 256) {
			return;
		}
		s.diag_lines++;
	}
	std::string text;
	if constexpr (std::is_same_v<Record, PipelineRecord>) {
		text = ExplainMiss(record, s.known, s.describe);
	} else {
		text = ExplainMiss(record, s.known);
	}
	std::fprintf(stderr, "[psm] live key (%s): %s\n", kind, text.c_str());
}

} // namespace

void Open(const std::string& dir, const std::string& title) {
	auto&            s = S();
	std::scoped_lock lock(s.mutex);
	if (s.open || dir.empty()) {
		return;
	}
	s.dir = dir;
	// The host process owns the loader, so the library often has no title of its own: the launcher's
	// word for it then, as for the Vulkan renderer's caches.
	const char* hosted = title.empty() ? std::getenv("ASTROHYBRID_CACHE_TITLE_ID") : nullptr;
	std::string name; // of the title's own files
	for (const char c: hosted != nullptr ? std::string(hosted) : title) {
		if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) {
			name += c;
		}
	}
	if (name.empty()) {
		name = "psm";
	}
	if (!s.store.Open(s.dir / "store")) {
		std::fprintf(stderr, "[psm] cache: %s cannot be written, off\n", dir.c_str());
		return;
	}
	s.open = true;
	s.name = name;
	s.diag = EnvOn("NPS5_PSM_DIAG_LIVE_KEYS");
	if (!s.journal.Open(s.dir / (name + ".journal"), &s.known)) {
		std::fprintf(stderr, "[psm] cache: the journal cannot be written\n");
	}
	const auto own = s.known.order.size();
	Records    list;
	if (ReadRecords(s.dir / (name + ".list"), list)) {
		s.known.Merge(list);
	}
	s.counters.known = s.known.order.size();
	std::fprintf(stderr, "[psm] cache open: %s/%s.journal: %zu shaders and %zu pipelines known (journal %zu, list adds %zu)%s\n", dir.c_str(), name.c_str(),
	             s.known.shaders.size(), s.known.pipelines.size(), own, s.known.order.size() - own,
	             s.known.damaged_bytes != 0 ? ", damaged records skipped" : "");
}

void Close() {
	Report();
	S().journal.Close();
}

bool IsOpen() {
	return S().open;
}
Store& GetStore() {
	return S().store;
}
const Records& Known() {
	return S().known;
}
std::string CurrentScene() {
	return Scene();
}
std::filesystem::path TitleFile(const char* ending) {
	auto& s = S();
	return s.open ? s.dir / (s.name + ending) : std::filesystem::path();
}
bool DiagLiveKeys() {
	return S().diag;
}
void SetDescribe(DescribeFn describe) {
	S().describe = std::move(describe);
}

namespace {
void Count(Kind Counters::*kind, bool ready) {
	auto&            s = S();
	std::scoped_lock lock(s.mutex);
	((s.counters.*kind).*(ready ? &Kind::store : &Kind::live))++;
}
} // namespace

void NoteShader(const ShaderRecord& record, bool ready) {
	if (!S().open) return;
	S().journal.SetLevel(Scene());
	S().journal.Note(record);
	Count(&Counters::shaders, ready);
	if (!ready) Diagnose(record, "shader");
}

void NoteKernel(const ShaderRecord& record, bool ready) {
	if (!S().open) return;
	Count(&Counters::kernels, ready);
	if (!ready) Diagnose(record, "kernel");
}

void NotePipeline(const PipelineRecord& record, bool ready) {
	if (!S().open) return;
	S().journal.SetLevel(Scene());
	S().journal.Note(record);
	Count(&Counters::pipelines, ready);
	if (!ready) Diagnose(record, "pipeline");
}

void NoteFailed(Failed kind) {
	auto&            s = S();
	std::scoped_lock lock(s.mutex);
	(kind == Failed::Shader ? s.counters.shaders : kind == Failed::Pipeline ? s.counters.pipelines : s.counters.kernels).failed++;
}

void NoteVerified(bool same_text) {
	auto&            s = S();
	std::scoped_lock lock(s.mutex);
	(same_text ? s.counters.verified : s.counters.reconverted)++;
}

void NoteTranslation() {
	auto&            s = S();
	std::scoped_lock lock(s.mutex);
	s.counters.translations++;
}

void UseRecord(uint64_t key, uint64_t count) {
	if (S().open) S().journal.Use(key, count);
}

void NoteSkipped(uint64_t draws, uint64_t wait_ns) {
	auto&            s = S();
	std::scoped_lock lock(s.mutex);
	s.counters.skipped_draws += draws;
	s.counters.wait_ns += wait_ns;
}

void NoteFrame(uint64_t now_ns) {
	static uint64_t said_ns = 0;
	static Counters said;
	if (!S().open || now_ns - said_ns < 10'000'000'000ull) {
		return;
	}
	const auto now = GetCounters();
	if (said_ns != 0) {
		std::fprintf(stderr, "[psm] %s\n", FormatLive(said, now).c_str());
	}
	said_ns = now_ns;
	said    = now;
}

void NotePrepare(uint64_t done, uint64_t total, uint64_t ns, bool running) {
	auto&            s = S();
	std::scoped_lock lock(s.mutex);
	s.counters.prepared   = done;
	s.counters.to_prepare = total;
	s.counters.prepare_ns = ns;
	s.counters.preparing  = running;
}

Counters GetCounters() {
	auto&            s = S();
	std::scoped_lock lock(s.mutex);
	return s.counters;
}

void Report() {
	auto& s = S();
	if (!s.open) {
		return;
	}
	const auto text = FormatCounters(GetCounters());
	{
		std::scoped_lock lock(s.mutex);
		if (text == s.reported) {
			return;
		}
		s.reported = text;
	}
	std::fprintf(stderr, "[psm] %s\n", text.c_str());
	s.journal.Sync();
}

} // namespace Libs::Graphics::Psm::Cache
