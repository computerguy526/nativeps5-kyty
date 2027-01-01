// psm-src: src/graphics/psm/psm_segptr.cpp
// psm-src: src/graphics/psm/psm_cache.cpp
// psm-src: src/graphics/psm/psm_cache_run.cpp
// psm-src: src/graphics/psm/psm_cache_prepare.mm
// psm-src: src/graphics/psm/psm_shader.mm
// psm-src: src/graphics/psm/psm_spirv.cpp
// psm-src: src/graphics/psm/psm_pipeline.mm
// psm-src: src/keel/diag/stall.cpp
// psm-flags: -DXXH_INLINE_ALL -Wno-invalid-offsetof
// psm-flags: -I/opt/homebrew/opt/spirv-cross/include
// psm-flags: /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-msl.a /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-glsl.a /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-core.a
// Whole sessions of the shader/pipeline cache on the local GPU, each a process of its own: what one
// session used is built before the next one asks for it, whatever happened in between. The shaders
// are the synthetic ones of psm_shader_test.

#include "graphics/psm/psm.h"
#include "graphics/psm/psm_cache_prepare.h"
#include "graphics/psm/psm_cache_run.h"
#include "graphics/psm/psm_jobs.h"
#include "graphics/psm/psm_cache_state.h"
#include "graphics/psm/psm_pipeline.h"
#include "graphics/psm/psm_shader.h"
#include "psm_mesh_spv.inc"
#include "psm_shader_spv.inc"
#include "psm_test.h"
#include "keel/stall_monitor.h"

#include <thread>

// psm_mesh_spv.inc (glslangValidator --target-env vulkan1.3 -Os -g0 --vn LargeMeshShader):
//   #version 460
//   #extension GL_EXT_mesh_shader : require
//   layout(local_size_x = 32) in;
//   layout(triangles, max_vertices = 256, max_primitives = 128) out;
//   layout(location = 0) out vec4 a[]; ... (location = 7) out vec4 h[];
//   void main() {
//     SetMeshOutputsEXT(256, 128);
//     for (uint i = gl_LocalInvocationIndex; i < 256; i += 32) {
//       vec4 v = vec4(i, 0, 0.5, 1);
//       gl_MeshVerticesEXT[i].gl_Position = v;
//       a[i] = v; ... h[i] = v;
//     }
//     for (uint i = gl_LocalInvocationIndex; i < 128; i += 32) gl_PrimitiveTriangleIndicesEXT[i] = uvec3(i, i + 1, i + 2);
//   }

#include <atomic>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <mach-o/dyld.h>
#include <spawn.h>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <unordered_set>
#include <xxhash.h>

namespace Libs::Graphics::Psm {
static id<MTLDevice> g_device;
id<MTLDevice>        Device() noexcept {
	return g_device;
}
void Unsupported(const char*) {}
// psm_program.cpp is not linked: EndPrepareRun's last program-cache save (8510fcc52) prints a line
// here, so a prepare run's session shows the flush came before its _exit.
void FlushProgramCache() {
	std::printf("TEST program cache flushed\n");
	std::fflush(stdout);
}
namespace Guard {
bool Denied(uint64_t) noexcept;
bool Denied(uint64_t) noexcept { // the learned deny list (psm_guard)
	return false;
}
} // namespace Guard
} // namespace Libs::Graphics::Psm

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;
namespace fs = std::filesystem;
extern char** environ;

// --- one session (its own process) ---------------------------------------------------------------

static std::mutex                                                g_kernel_mutex;
static std::map<uint64_t, id<MTLComputePipelineState>>           g_kernels; // built ahead, by module key

static id<MTLComputePipelineState> MakeKernel(const ShaderModule& m) {
	auto* d           = [MTLComputePipelineDescriptor new];
	d.computeFunction = m.function;
	NSError* error    = nil;
	return [g_device newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error];
}
static bool PrepareKernel(const ShaderModule& m) {
	auto state = MakeKernel(m);
	if (state == nil) return false;
	std::scoped_lock lock(g_kernel_mutex);
	g_kernels[m.key] = state;
	return true;
}

static bool Has(const char* option) {
	const char* v = std::getenv("CR_OPTIONS");
	return v != nullptr && (std::string(" ") + v + " ").find(std::string(" ") + option + " ") != std::string::npos;
}

static ShaderModule* Ask(std::span<const uint32_t> words, ShaderType stage, uint64_t guest, uint32_t flags, uint32_t missing,
                         bool wait) {
	uint64_t id = XXH3_64bits(words.data(), words.size_bytes());
	if (Has("other-spirv")) id ^= 0x5555; // another build's recompiler: other bytes, same meaning
	return GetShaderModule(words, stage, id, flags, wait, missing, guest * 16, guest);
}

// The runtime's word for the scene the game is in.
extern "C" __attribute__((visibility("default"))) const char* nps5_vfs_current_scene() {
	return std::getenv("CR_SCENE");
}

// A list's kernels are built for Metal's cache on disk only.
static bool WarmKernel(const ShaderModule& m) {
	const bool built = MakeKernel(m) != nil;
	m.warm           = built;
	return built;
}

// A pipeline list: somebody else's records, and the programs of the scene below from "the game's files".
static Cache::ListLoader ListOf(const char* path) {
	return [file = std::string(path != nullptr ? path : "")] {
		if (Has("hang-load")) { // a loader that does not come back for a while (DRR load stall)
			usleep(static_cast<useconds_t>(std::atoi(std::getenv("CR_LOAD_SLEEP_MS")) * 1000));
		}
		Cache::ListInput in;
		(void)Cache::ReadRecords(file, in.records);
		in.program = [](const Cache::ShaderRecord& record) -> std::optional<Cache::ListedProgram> {
			const std::span<const uint32_t> kernels[] {AbiComp, OptComp, LoopComp, AtomComp};
			std::span<const uint32_t>       words;
			if (record.guest >= 0x100 && record.guest < 0x104) words = kernels[record.guest - 0x100];
			if (record.guest >= 0x200 && record.guest < 0x202) words = RectVert;
			if (record.guest >= 0x300 && record.guest < 0x302) words = SumFrag;
			if (record.guest == 0x500) { // a mesh stage over Metal's output size
				return Cache::ListedProgram {LargeMeshShader, XXH3_64bits(LargeMeshShader, sizeof(LargeMeshShader)), 0x500};
			}
			if (record.guest == 0x501) { // the same in smaller groups, as psm_program.cpp hands it over
				static const std::vector<uint32_t> small = [] {
					std::vector<uint32_t> half(std::begin(LargeMeshShader), std::end(LargeMeshShader));
					for (auto& w: half) w = w == 256 ? 128u : w == 128 ? 64u : w; // (its limits, and nothing else)
					return half;
				}();
				return Cache::ListedProgram {small, XXH3_64bits(small.data(), small.size() * 4), 0x777};
			}
			if (record.guest >= 0x400 && record.guest < 0x410) { // one kernel by many names
				return Cache::ListedProgram {AbiComp, XXH3_64bits(AbiComp, sizeof(AbiComp)), 0x100};
			}
			if (words.empty()) return std::nullopt;
			return Cache::ListedProgram {words, XXH3_64bits(words.data(), words.size_bytes()), record.guest};
		};
		in.why      = [](const Cache::ShaderRecord&) { return std::string("unknown here"); };
		in.left_out = {"pipeline 9: made up"};
		in.pending  = Has("code-missing") ? 1 : 0;
		for (const auto& s: in.records.shaders) { // a pixel stage that draws do without
			if (Has("spare") && s.guest == 0x301) in.spare.insert(s.Key());
		}
		return in;
	};
}

// The guest-code journal: the same programs, translated "again" (with the variant's words: kernel 0's text is another one).
static Cache::ListLoader GuestOf() {
	return [] {
		auto in = ListOf("")();
		auto base = std::move(in.program);
		in = {};
		in.program = [base](const Cache::ShaderRecord& record) -> std::optional<Cache::ListedProgram> {
			if (Has("other-text") && record.guest == 0x100) return Cache::ListedProgram {ByteComp, XXH3_64bits(ByteComp, sizeof(ByteComp)), 0x100};
			return base(record);
		};
		in.why = [](const Cache::ShaderRecord&) { return std::string("not in the guest-code journal (test)"); };
		return in;
	};
}

// The scene: 2 vertex/pixel pairs in 3 states each, 4 kernels.
static int Session() {
	g_device = MTLCreateSystemDefaultDevice();
	if (g_device == nil) return 3;
	const std::string dir = std::getenv("CR_DIR");
	Cache::Open(dir);
	InitShaders(g_device, dir);
	InitPipelines(dir.c_str());
	if (Has("stall")) { // the stall supervisor as the library starts it (psm_device.mm StartStallWatch), the prepare's progress as its work
		Keel::Stall::Providers p;
		p.sample = [](void*, Keel::Stall::Inputs& in) { in.work = Cache::PrepareProgressSignature(); };
		p.say    = [](void*, const char* l1, const char* l2, const char*) {
			if (l1 != nullptr) std::printf("STALL MESSAGE %s / %s\n", l1, l2);
			std::fflush(stdout);
		};
		(void)Keel::Stall::StartFromEnvironment(p, dir);
		// the player closes the window a while after the message: shutdown ends the injected hold, the first draw goes on
		std::thread([] {
			for (int i = 0; i < 400 && !Keel::Stall::TheMonitor().Said(); i++) usleep(50'000);
			usleep(500'000);
			std::printf("STALL SAID %d at %llu ms\n", Keel::Stall::TheMonitor().Said() ? 1 : 0,
			            static_cast<unsigned long long>(Keel::Stall::TheMonitor().MessageMs()));
			std::fflush(stdout);
			Keel::Stall::StopWatch();
		}).detach();
	}
	if (Has("list")) {
		if (Has("slow-shader")) SetShaderFaultsForTest(1, 3000); // the first build fails and is tried again 3 s later
		Cache::StartPrepare(PrepareKernel, ListOf(std::getenv("CR_LIST")), WarmKernel);
		if (Has("hold")) { // as a game's first draw
			(void)Cache::WaitPrepared();
			uint64_t done = 0, first = 0;
			(void)Cache::PrepareProgress(done, first);
			std::printf("FIRST %llu BUILT %llu\n", first, Cache::GetCounters().prepared >= first ? first : 0ull);
		}
		for (int i = 0; i < 3000 && Has("follow"); i++) { // frames of a game in a scene
			Cache::FollowScene();
			usleep(1000);
		}
		if (!Has("no-wait")) (void)Cache::WaitListed(60000);
		if (Has("no-draw")) {
			Cache::StopPrepare();
			Cache::Close();
			return 0;
		}
	} else if (!Has("no-prepare")) {
		const char* guest_word = std::getenv("NPS5_PSM_PREPARE_GUEST");
		Cache::StartPrepare(PrepareKernel, {}, nullptr, Has("guest") && !(guest_word != nullptr && *guest_word == '0') ? GuestOf() : Cache::ListLoader {});
		if (!Has("no-wait")) (void)Cache::WaitPrepared(60000);
		uint64_t done = 0, first = 0;
		(void)Cache::PrepareProgress(done, first);
		std::printf("FIRST %llu\n", first);
		if (Has("wait-all")) (void)Cache::WaitListed(60000);
	}
	const bool wait = !Has("quit-while-compiling");
	std::span<const uint32_t> kernels[] {AbiComp, OptComp, LoopComp, AtomComp};
	if (Has("other-text")) kernels[0] = ByteComp; // the same guest shader, but our code for it changed
	uint32_t                     made = 0, modules = 0;
	uint64_t                     guest = 0x100;
	for (const auto& words: kernels) {
		auto* m = Ask(words, ShaderType::Compute, guest++, 0, 0, wait);
		if (!wait || m->state != ShaderState::Ready) continue;
		modules++;
		id<MTLComputePipelineState> ready = nil;
		{
			std::scoped_lock lock(g_kernel_mutex);
			if (const auto it = g_kernels.find(m->key); it != g_kernels.end()) ready = it->second;
		}
		Cache::NoteKernel(m->record, ready != nil || m->warm.load());
		if (ready != nil || MakeKernel(*m) != nil) made++;
	}
	for (uint64_t pair = 0; pair < 2; pair++) {
		auto* vs = Ask(RectVert, ShaderType::Vertex, 0x200 + pair, ShaderFlagRectList, 0, wait);
		auto* ps = Ask(SumFrag, ShaderType::Pixel, 0x300 + pair, 0, 0, wait);
		auto* cut = Ask(SumFrag, ShaderType::Pixel, 0x300 + pair, 0, 8, wait); // location 3 is not written by the vertex stage
		(void)ps;
		if (!wait) continue;
		if (vs->state == ShaderState::Ready) modules++;
		if (cut->state == ShaderState::Ready) modules++;
		if (vs->state != ShaderState::Ready || cut->state != ShaderState::Ready) continue;
		for (uint32_t variant = 0; variant < (Has("more-states") ? 4u : 3u); variant++) {
			PipelineKey key {};
			key.vertex_key          = vs->key;
			key.fragment_key        = cut->key;
			key.color_format[0]     = MTLPixelFormatRGBA8Unorm;
			key.blend[0].write_mask = 15;
			key.blend[6].src        = static_cast<uint8_t>(variant); // what Metal does not read
			if (variant == 1) key.blend[0] = {15, 1, MTLBlendFactorSourceAlpha, MTLBlendFactorOne, 0, 1, 1, 0};
			if (variant == 2) key.color_format[0] = MTLPixelFormatRGBA16Float;
			if (variant == 3) key.depth_format = MTLPixelFormatDepth32Float;
			for (int use = 0; use < 5; use++) {
				PipelineState state {};
				if (GetRenderPipeline(key, vs, cut, -1, state) != nil && use == 0) made++;
			}
			if (variant == 0 && Has("depth-only")) { // a shadow map's: no pixel stage
				PipelineKey depth {};
				depth.vertex_key   = vs->key;
				depth.depth_format = MTLPixelFormatDepth32Float;
				PipelineState state {};
				if (GetRenderPipeline(depth, vs, nullptr, -1, state) != nil) made++;
			}
			auto twin = key; // the same pipeline by another draw's key
			twin.blend[7].dst = 9;
			PipelineState state {};
			(void)GetRenderPipeline(twin, vs, cut, -1, state);
		}
	}
	for (uint32_t set = 0; set < 3; set++) { // 60 pipelines more, others for each set
		if (!Has(("many-states-" + std::to_string(set)).c_str())) continue;
		auto* vs  = Ask(RectVert, ShaderType::Vertex, 0x200, ShaderFlagRectList, 0, true);
		auto* cut = Ask(SumFrag, ShaderType::Pixel, 0x300, 0, 8, true);
		for (uint32_t k = 0; k < 60; k++) {
			PipelineKey key {};
			key.vertex_key          = vs->key;
			key.fragment_key        = cut->key;
			key.color_format[0]     = k % 2 != 0 ? MTLPixelFormatRGBA8Unorm : MTLPixelFormatRGBA16Float;
			key.blend[0].write_mask = static_cast<uint8_t>(k / 4 + 1);
			key.depth_format        = MTLPixelFormatDepth32Float_Stencil8;
			key.stencil_format      = MTLPixelFormatDepth32Float_Stencil8;
			key.samples             = k % 4 < 2 ? 1 : 4;
			key.blend[0].enable     = 1;
			key.blend[0].src        = static_cast<uint8_t>(set + 1);
			key.blend[0].dst        = MTLBlendFactorOne;
			PipelineState state {};
			(void)GetRenderPipeline(key, vs, cut, -1, state);
		}
	}
	if (Has("spare-pipeline")) {
		auto*       vs  = Ask(RectVert, ShaderType::Vertex, 0x200, ShaderFlagRectList, 0, true);
		auto*       cut = Ask(SumFrag, ShaderType::Pixel, 0x300, 0, 8, true);
		PipelineKey key {};
		key.vertex_key          = vs->key;
		key.fragment_key        = cut->key;
		key.color_format[0]     = MTLPixelFormatRG16Float;
		key.blend[0].write_mask = 15;
		id<MTLRenderPipelineState> first = SparePipeline(key, vs, cut), then = nil;
		for (int i = 0; i < 10000 && then == nil; i++) {
			usleep(1000);
			then = SparePipeline(key, vs, cut);
		}
		std::printf("SPARE first=%s then=%s pipelines live=%llu\n", first == nil ? "nil" : "there", then == nil ? "nil" : "there",
		            Cache::GetCounters().pipelines.live);
	}
	const auto pipelines = GetPipelineCounters();
	std::printf("KEPT kernels=%zu\n", g_kernels.size());
	std::printf("RESULT modules=%u made=%u archive-hits=%llu archive-open=%d %s\n", modules, made, pipelines.archive_hits,
	            pipelines.archive_open ? 1 : 0, Cache::FormatCounters(Cache::GetCounters()).c_str());
	std::fflush(stdout);
	if (Has("kill")) kill(getpid(), SIGKILL);
	if (Has("watchdog")) _exit(87);
	Cache::StopPrepare();
	ShutdownPipelines();
	Cache::Close();
	ShutdownShaders();
	_exit(0);
}

// --- running sessions ----------------------------------------------------------------------------

struct Result {
	bool            ok = false;
	uint32_t        modules = 0, made = 0, archive_hits = 0, archive_open = 0;
	int             status = 0;
	std::string     text;
	Cache::Counters c;
};

static fs::path Dir(const char* name, bool fresh = true) {
	static const auto root = fs::temp_directory_path() / ("psm-cache-run-" + std::to_string(getpid()));
	auto              dir  = root / name;
	if (fresh) fs::create_directories(dir);
	return dir;
}

static Result RunSession(const fs::path& dir, const std::string& options, std::vector<std::string> env = {}) {
	char     path[4096];
	uint32_t size = sizeof(path);
	_NSGetExecutablePath(path, &size);
	int out[2];
	(void)pipe(out);
	posix_spawn_file_actions_t actions;
	posix_spawn_file_actions_init(&actions);
	posix_spawn_file_actions_adddup2(&actions, out[1], 1);
	posix_spawn_file_actions_adddup2(&actions, out[1], 2);
	posix_spawn_file_actions_addclose(&actions, out[0]);
	env.push_back("CR_DIR=" + dir.string());
	env.push_back("CR_OPTIONS=" + options);
	env.push_back("NPS5_PSM_PREPARE_LOG=1"); // the \"not built (...)\" line of each item looked for below (else one summary line)
	std::vector<char*> envp;
	for (auto& e: env) envp.push_back(e.data());
	for (char** e = environ; *e != nullptr; e++) envp.push_back(*e);
	envp.push_back(nullptr);
	char  arg[]  = "--session";
	char* argv[] = {path, arg, nullptr};
	pid_t pid    = 0;
	Result r;
	if (posix_spawn(&pid, path, &actions, nullptr, argv, envp.data()) != 0) return r;
	close(out[1]);
	char buffer[4096];
	for (ssize_t n; (n = read(out[0], buffer, sizeof(buffer))) > 0;) r.text.append(buffer, static_cast<size_t>(n));
	close(out[0]);
	waitpid(pid, &r.status, 0);
	posix_spawn_file_actions_destroy(&actions);
	const auto at = r.text.find("RESULT ");
	if (at == std::string::npos) {
		std::fprintf(stderr, "session without a result:\n%s\n", r.text.c_str());
		return r;
	}
	r.ok = std::sscanf(r.text.c_str() + at, "RESULT modules=%u made=%u archive-hits=%u archive-open=%u", &r.modules, &r.made,
	                   &r.archive_hits, &r.archive_open) == 4 &&
	       Cache::ParseCounters(r.text.substr(at), r.c);
	return r;
}

// Shaders: 4 kernels, 2 x (vertex, pixel, pixel with the missing input); 6 pipelines; 4 kernels' states.
static void Expect(int line, const char* what, uint64_t value, uint64_t wanted, const Result& r) {
	PsmTest::Checks()++;
	if (value != wanted) {
		PsmTest::Fail(__FILE__, line, what);
		std::fprintf(stderr, "     %llu, not %llu\n%s\n", value, wanted, r.text.c_str());
	}
}
static void Check(int line, const Result& r, bool warm) {
	Expect(line, "the session ended well", r.ok ? 1 : 0, 1, r);
	Expect(line, "modules ready", r.modules, 8, r);
	Expect(line, "pipelines and kernels made", r.made, 10, r);
	Expect(line, "shaders live", r.c.shaders.live, warm ? 0 : 10, r);
	Expect(line, "shaders from the store", r.c.shaders.store, warm ? 10 : 0, r);
	Expect(line, "pipelines live", r.c.pipelines.live, warm ? 0 : 6, r);
	Expect(line, "pipelines from the store", r.c.pipelines.store, warm ? 6 : 0, r);
	Expect(line, "kernels live", r.c.kernels.live, warm ? 0 : 4, r);
	Expect(line, "kernels from the store", r.c.kernels.store, warm ? 4 : 0, r);
	Expect(line, "failed", r.c.shaders.failed + r.c.pipelines.failed + r.c.kernels.failed, 0, r);
}
#define CHECK_COLD(r) Check(__LINE__, (r), false)
#define CHECK_WARM(r) Check(__LINE__, (r), true)

PSM_TEST(the_next_session_builds_nothing_live) {
	const auto dir = Dir("plain");
	CHECK_COLD(RunSession(dir, ""));
	const auto r = RunSession(dir, "");
	CHECK_WARM(r);
	PSM_EQ(r.c.known, uint64_t {16});
	PSM_EQ(r.c.prepared, uint64_t {16});
	CHECK_WARM(RunSession(dir, ""));
}

PSM_TEST(a_killed_session_is_remembered) {
	const auto dir = Dir("killed");
	auto       r   = RunSession(dir, "kill");
	PSM_CHECK(WIFSIGNALED(r.status));
	CHECK_COLD(r);
	CHECK_WARM(RunSession(dir, ""));
}

PSM_TEST(the_watchdogs_exit_is_remembered) {
	const auto dir = Dir("watchdog");
	CHECK_COLD(RunSession(dir, "watchdog"));
	CHECK_WARM(RunSession(dir, ""));
}

// A player who quits while the first screen still compiles: every shader asked for is recorded,
// and built ahead the next time.
PSM_TEST(quitting_while_compiling_keeps_everything) {
	const auto dir = Dir("quit");
	const auto q   = RunSession(dir, "quit-while-compiling", {"NPS5_PSM_JOB_THREADS=1"});
	PSM_CHECK(q.ok && WIFEXITED(q.status) && WEXITSTATUS(q.status) == 0);
	const auto r = RunSession(dir, "");
	PSM_EQ(r.c.shaders.store, uint64_t {10});
	PSM_EQ(r.c.shaders.live, uint64_t {0});
	CHECK_WARM(RunSession(dir, ""));
}

// Settings and diagnostics that change no shader change no key.
PSM_TEST(switches_that_change_no_shader_cost_nothing) {
	const auto dir = Dir("switches");
	CHECK_COLD(RunSession(dir, ""));
	const std::string dump = "NPS5_PSM_MSL_DUMP=" + (dir / "dump").string();
	for (const std::string& word: {std::string("NPS5_PSM_DIAG_LIVE_KEYS=1"), std::string("NPS5_PSM_JOB_THREADS=1"),
	                               std::string("NPS5_PSM_JOB_THREADS=12"),
	                               std::string("KYTY_PACER=60"), std::string("KYTY_METALFX=1"), std::string("NPS5_HAPTICS=0"),
	                               std::string("NPS5_WINDOW_SCREEN=builtin"), dump}) {
		CHECK_WARM(RunSession(dir, "", {word}));
	}
}

// Another build whose recompiler writes other SPIR-V for the same guest shaders, with the same MSL:
// nothing is compiled and the pipelines built ahead are used.
PSM_TEST(other_spirv_same_text_compiles_nothing) {
	const auto dir = Dir("spirv");
	CHECK_COLD(RunSession(dir, ""));
	const auto r = RunSession(dir, "other-spirv");
	CHECK_WARM(r);
	PSM_EQ(r.c.verified, uint64_t {10});
	PSM_EQ(r.c.reconverted, uint64_t {0});
	// And that build's next start has nothing to verify.
	const auto again = RunSession(dir, "other-spirv");
	CHECK_WARM(again);
	PSM_EQ(again.c.verified, uint64_t {0});
}

// One shader's text really changed: that one is built again, nothing else.
PSM_TEST(a_changed_text_costs_that_shader_only) {
	const auto dir = Dir("text");
	CHECK_COLD(RunSession(dir, ""));
	const auto r = RunSession(dir, "other-text");
	PSM_CHECK(r.ok);
	PSM_EQ(r.c.shaders.live, uint64_t {1});
	PSM_EQ(r.c.kernels.live, uint64_t {1});
	PSM_EQ(r.c.pipelines.live, uint64_t {0});
	PSM_EQ(r.c.reconverted, uint64_t {1});
	CHECK_WARM(RunSession(dir, "other-text"));
	// The journal did not change: no record is ours.
	Cache::Records records;
	PSM_CHECK(Cache::ReadRecords(dir / "psm.journal", records));
	PSM_EQ(records.order.size(), size_t {16});
	PSM_EQ(records.duplicates, uint64_t {0});
}

// A new codegen variant, built by a prepare run from the guest code alone: the next game start finds it all built, where
// without the guest code it builds that shader live (a_changed_text_costs_that_shader_only).
PSM_TEST(a_prepare_run_builds_a_new_variant_from_guest_code) {
	const auto control = Dir("variant-control"), dir = Dir("variant");
	CHECK_COLD(RunSession(control, ""));
	CHECK_COLD(RunSession(dir, ""));
	// The control: a prepare run of the variant without the guest code has no text for the changed shader.
	const auto without = RunSession(control, "other-text guest", {"KYTY_PIPELINE_LIST_PREPARE=1", "NPS5_PSM_PREPARE_GUEST=0"});
	PSM_CHECK(without.text.find("guest code:") == std::string::npos);
	const auto live = RunSession(control, "other-text");
	PSM_CHECK(live.ok);
	PSM_EQ(live.c.shaders.live, uint64_t {1});
	// With it: the prepare run translates again, and says what it made.
	const auto run = RunSession(dir, "other-text guest", {"KYTY_PIPELINE_LIST_PREPARE=1"});
	PSM_CHECK(run.text.find("shaders translated again from it") != std::string::npos);
	PSM_CHECK(run.text.find(", 0 not in it, 0 it could not make;") != std::string::npos);
	PSM_CHECK(run.text.find("no stored text") == std::string::npos);
	const auto r = RunSession(dir, "other-text");
	CHECK_WARM(r);
	PSM_EQ(r.c.shaders.live, uint64_t {0});
	PSM_EQ(r.c.reconverted, uint64_t {0});
}

// Libraries made by Xcode's command line tools (where there are some) land in the store, and the next start loads them.
PSM_TEST(offline_metal_makes_store_libraries) {
	if (std::system("xcrun -f metal > /dev/null 2>&1 && xcrun -f metallib > /dev/null 2>&1") != 0) return; // (no toolchain here)
	const auto dir = Dir("offline");
	CHECK_COLD(RunSession(dir, ""));
	const auto run = RunSession(dir, "other-text guest", {"KYTY_PIPELINE_LIST_PREPARE=1", "NPS5_PSM_OFFLINE_METAL=1"});
	PSM_CHECK(run.text.find("Metal libraries by the command line tools") != std::string::npos);
	PSM_CHECK(run.text.find("offline Metal (NPS5_PSM_OFFLINE_METAL): on") != std::string::npos);
	PSM_CHECK(run.text.find("fell back to the runtime compile 0,") != std::string::npos);
	size_t libs = 0;
	for (const auto& e: fs::directory_iterator(dir / "store" / "metallib")) libs += e.path().extension() == ".metallib" ? 1 : 0;
	PSM_CHECK(libs >= 1);
	const auto r = RunSession(dir, "other-text");
	CHECK_WARM(r);
}

// The same words: the prepare run from the guest code changes nothing (it takes the stored texts, which are the same).
PSM_TEST(a_prepare_run_from_guest_code_with_the_same_words_keeps_it_warm) {
	const auto dir = Dir("variant-miss");
	CHECK_COLD(RunSession(dir, ""));
	const auto run = RunSession(dir, "guest", {"KYTY_PIPELINE_LIST_PREPARE=1"});
	PSM_CHECK(run.text.find("shaders translated again from it") != std::string::npos);
	CHECK_WARM(RunSession(dir, ""));
}

// A new converter version (or option): its texts are made again, the old ones stay for the way back.
PSM_TEST(a_new_text_version_and_back) {
	const auto dir = Dir("abi");
	CHECK_COLD(RunSession(dir, ""));
	const auto count = [&](const char* sub) {
		size_t n = 0;
		for (const auto& f: fs::directory_iterator(dir / "store" / sub)) n += f.is_regular_file() ? 1 : 0;
		return n;
	};
	const auto texts = count("text"), shaders = count("shaders");
	const auto bumped = RunSession(dir, "", {"NPS5_PSM_LOOP_BUDGET=4096"}); // (in the version; the same default text)
	PSM_CHECK(bumped.ok);
	PSM_EQ(bumped.c.prepared, uint64_t {0}); // nothing of the old version is used
	PSM_EQ(bumped.c.shaders.live, uint64_t {10});
	PSM_EQ(count("shaders"), shaders * 2);
	PSM_EQ(count("text"), texts); // every text came out the same: one file, one library
	CHECK_WARM(RunSession(dir, "", {"NPS5_PSM_LOOP_BUDGET=4096"}));
	CHECK_WARM(RunSession(dir, ""));
}

PSM_TEST(damaged_files_cost_a_rebuild_not_a_crash) {
	const auto dir = Dir("damaged");
	CHECK_COLD(RunSession(dir, ""));
	for (const auto& f: fs::recursive_directory_iterator(dir)) {
		if (!f.is_regular_file() || f.path().filename() == "psm.journal") continue;
		std::fstream file(f.path(), std::ios::binary | std::ios::in | std::ios::out);
		file.seekp(static_cast<std::streamoff>(f.file_size() / 2));
		file.write("\xa5\x5a\xa5", 3);
	}
	const auto r = RunSession(dir, "");
	PSM_CHECK(r.ok && r.modules == 8 && r.made == 10);
	PSM_EQ(r.c.shaders.failed + r.c.pipelines.failed, uint64_t {0});
	CHECK_WARM(RunSession(dir, ""));
	// No journal at all: cold, not broken.
	fs::resize_file(dir / "psm.journal", 0);
	const auto cold = RunSession(dir, "");
	PSM_CHECK(cold.ok && cold.modules == 8 && cold.made == 10);
	PSM_EQ(cold.c.known, uint64_t {0});
	CHECK_WARM(RunSession(dir, ""));
}

// A list from another machine, with the results, and no session here yet.
PSM_TEST(a_list_is_built_ahead_as_a_journal_is) {
	const auto a = Dir("machine-a"), b = Dir("machine-b");
	CHECK_COLD(RunSession(a, ""));
	Cache::Records records;
	PSM_CHECK(Cache::ReadRecords(a / "psm.journal", records));
	PSM_CHECK(Cache::WriteRecords(b / "psm.list", records));
	fs::copy(a / "store", b / "store", fs::copy_options::recursive);
	CHECK_WARM(RunSession(b, ""));
}

// The first session of a player with the title's list: everything comes from the game's files ahead
// of its use, and nothing the list names stays in memory for it.
PSM_TEST(the_first_session_with_a_list_builds_nothing_live) {
	const auto a = Dir("list-a"), b = Dir("list-b");
	CHECK_COLD(RunSession(a, ""));
	const std::vector<std::string> list {"CR_LIST=" + (a / "psm.journal").string()};
	const auto                     first = RunSession(b, "list", list);
	CHECK_WARM(first);
	PSM_EQ(first.c.known, uint64_t {0});
	PSM_EQ(first.c.prepared, uint64_t {16});
	PSM_CHECK(first.text.find("KEPT kernels=0") != std::string::npos);
	// Its journal has it all now: built first and kept, the list adds nothing.
	const auto second = RunSession(b, "list", list);
	CHECK_WARM(second);
	PSM_EQ(second.c.prepared, uint64_t {16});
	PSM_CHECK(second.text.find("KEPT kernels=4") != std::string::npos);
	CHECK_WARM(RunSession(b, ""));
}

// Several of a list's kernels can be one here (a list is as another renderer sees the shaders): built
// once, and no thread waits for what another one built and dropped. What cannot be built is named.
PSM_TEST(a_list_with_one_kernel_by_many_names) {
	const auto a = Dir("names-a"), b = Dir("names-b");
	CHECK_COLD(RunSession(a, ""));
	Cache::Records records;
	PSM_CHECK(Cache::ReadRecords(a / "psm.journal", records));
	for (uint64_t n = 0x400; n < 0x420; n++) { // the second 16: in none of the game's files
		(void)records.Add(Cache::ShaderRecord {n, n * 16, static_cast<uint32_t>(ShaderType::Compute)});
	}
	PSM_CHECK(Cache::WriteRecords(a / "many.list", records));
	const auto begin = std::chrono::steady_clock::now();
	const auto r     = RunSession(b, "list", {"CR_LIST=" + (a / "many.list").string()});
	PSM_CHECK(std::chrono::steady_clock::now() - begin < std::chrono::seconds(20));
	CHECK_WARM(r);
	PSM_EQ(r.c.prepared, uint64_t {32});
	size_t named = 0;
	for (size_t at = 0; (at = r.text.find(": unknown here", at)) != std::string::npos; at++) named++;
	PSM_EQ(named, size_t {16});
	PSM_CHECK(r.text.find("not built (list): cs 0000000000004100: unknown here") != std::string::npos);
	PSM_CHECK(r.text.find("not built (list): pipeline 9: made up") != std::string::npos);
}

// The records of the scene's session `a`, its pipelines in two levels, the kernels and shaders in none.
static std::string ListByScene(const fs::path& a) {
	Cache::Records records, list;
	PSM_CHECK(Cache::ReadRecords(a / "psm.journal", records));
	for (const auto& s: records.shaders) (void)list.Add(s);
	for (size_t i = 0; i < records.pipelines.size(); i++) {
		(void)list.Add(records.pipelines[i]);
		list.usage[records.pipelines[i].Key()].levels = {i < 3 ? "menu" : "island"};
	}
	PSM_EQ(list.pipelines.size(), size_t {6});
	PSM_CHECK(Cache::WriteRecords(a / "scenes.list", list));
	return "CR_LIST=" + (a / "scenes.list").string();
}

// The game's first draw waits for a list, as long as this Mac has not built all of it once: after that
// it is built beside the game (Metal's cache has it).
PSM_TEST(the_first_draw_waits_for_a_list_once) {
	const auto a = Dir("hold-a"), b = Dir("hold-b"), c = Dir("hold-c");
	CHECK_COLD(RunSession(a, ""));
	const auto list = ListByScene(a);
	const auto all  = RunSession(b, "list hold no-draw", {list, "CR_SCENE=menu"}); // (by default: all of it)
	PSM_CHECK(all.text.find("FIRST 16 BUILT 16\n") != std::string::npos);
	PSM_CHECK(fs::exists(b / "psm.prepared"));
	PSM_CHECK(RunSession(b, "list hold no-draw", {list}).text.find("FIRST 0 ") != std::string::npos);
	// Another switch of the converter's, or another list: once more.
	PSM_CHECK(RunSession(b, "list hold no-draw", {list, "NPS5_PSM_PREPARE_HOLD=all", "NPS5_PSM_LOOP_BUDGET=77"}).text.find("FIRST 16 ") != std::string::npos);
	PSM_CHECK(RunSession(b, "list hold no-draw", {"CR_LIST=" + (a / "psm.journal").string(), "NPS5_PSM_PREPARE_HOLD=all"}).text.find("FIRST 16 ") !=
	          std::string::npos);
	PSM_CHECK(RunSession(c, "list hold no-draw", {list, "NPS5_PSM_PREPARE_HOLD=none"}).text.find("FIRST 0 ") != std::string::npos);
	// Code that this player's store has not yet: it is not all built, and waited for again.
	const auto e = Dir("hold-e");
	(void)RunSession(e, "list hold no-draw code-missing", {list});
	PSM_CHECK(!fs::exists(e / "psm.prepared"));
	PSM_CHECK(RunSession(e, "list hold no-draw", {list}).text.find("FIRST 16 ") != std::string::npos);
	CHECK_WARM(RunSession(Dir("hold-d"), "list hold no-wait", {list, "NPS5_PSM_PREPARE_HOLD=all"})); // a game that draws at once
}

// ps5audit 2026-12-20 (the PS4 runtime's prepared.abi): a store pruned or deleted after the list was built here is noticed at the
// next start, and the list is built again before the first draw instead of while the game runs. NPS5_PSM_PREPARED_STORE_CHECK=0:
// the marker alone, as before (negative control).
PSM_TEST(a_pruned_store_is_built_again_before_the_first_draw) {
	const auto a = Dir("prune-a"), b = Dir("prune-b");
	CHECK_COLD(RunSession(a, ""));
	const auto list = ListByScene(a);
	PSM_CHECK(RunSession(b, "list hold no-draw", {list}).text.find("FIRST 16 BUILT 16\n") != std::string::npos);
	std::ifstream marker(b / "psm.prepared");
	std::string   first, second;
	PSM_CHECK(std::getline(marker, first) && std::getline(marker, second));
	PSM_CHECK(second.rfind("store texts=", 0) == 0);
	PSM_CHECK(RunSession(b, "list hold no-draw", {list}).text.find("FIRST 0 ") != std::string::npos); // whole: no wait
	const auto prune = [&] {
		for (const auto& f: fs::directory_iterator(b / "store" / "text")) fs::remove(f.path());
	};
	prune();
	const auto again = RunSession(b, "list hold no-draw", {list});
	PSM_CHECK(again.text.find("(pruned or deleted?): it is built again before the first draw") != std::string::npos);
	PSM_CHECK(again.text.find("FIRST 16 ") != std::string::npos);
	PSM_CHECK(RunSession(b, "list hold no-draw", {list}).text.find("FIRST 0 ") != std::string::npos); // (rebuilt and marked again)
	prune();
	const auto off = RunSession(b, "list hold no-draw", {list, "NPS5_PSM_PREPARED_STORE_CHECK=0"});
	PSM_CHECK(off.text.find("pruned or deleted") == std::string::npos);
	PSM_CHECK(off.text.find("FIRST 0 ") != std::string::npos);
}

// DRR load stall: the list loader holds the first draw's wait; a loader that does not come back and shows no progress for
// NPS5_PSM_PREPARE_LOADER_STALL_S lets the first draw go on, the list is built behind it, and the stages name where it was.
PSM_TEST(a_loader_that_hangs_does_not_hold_the_first_draw_forever) {
	const auto a = Dir("hang-a"), b = Dir("hang-b"), c = Dir("hang-c");
	CHECK_COLD(RunSession(a, ""));
	const auto list = ListByScene(a);
	const auto r    = RunSession(b, "list hold no-draw hang-load", {list, "NPS5_PSM_PREPARE_LOADER_STALL_S=1", "NPS5_PSM_PREPARE_BEAT_S=1", "CR_LOAD_SLEEP_MS=4000"});
	PSM_CHECK(r.text.find("the list loader holds the first draw (stage list-load) and nothing has progressed for 1 s") != std::string::npos);
	PSM_CHECK(r.text.find("start stage start-tuning") != std::string::npos || r.text.find("start stage journal-order") != std::string::npos);
	PSM_CHECK(r.text.find("loader stage list-load: still in it after") != std::string::npos);
	PSM_CHECK(r.text.find("loader stage list-load done in") != std::string::npos);
	PSM_CHECK(r.text.find("loader stage list-add done in") != std::string::npos);
	PSM_CHECK(r.text.find("waiting: first_left") != std::string::npos);
	// the list is still built, behind the game
	PSM_CHECK(r.text.find("cache: prepared") != std::string::npos);
	// a loader that comes back in time (default limit 30 s): no give-up, the first draw waits as before
	const auto ok = RunSession(c, "list hold no-draw hang-load", {list, "CR_LOAD_SLEEP_MS=1500"});
	PSM_CHECK(ok.text.find("nothing has progressed") == std::string::npos);
	PSM_CHECK(ok.text.find("FIRST 16 BUILT 16\n") != std::string::npos);
	PSM_CHECK(ok.text.find("loader stage list-add done in") != std::string::npos);
	// 0: never given up
	const auto off = RunSession(Dir("hang-d"), "list hold no-draw hang-load", {list, "NPS5_PSM_PREPARE_LOADER_STALL_S=0", "CR_LOAD_SLEEP_MS=2500"});
	PSM_CHECK(off.text.find("nothing has progressed") == std::string::npos);
}

// The DRR load stall under the stall supervisor (permanent case): the list loader holds its token and does not come back
// (NPS5_STALL_INJECT=prepare), the RC5 give-up is off: the first draw's wait is named (prepare-stuck at the prepare site, nothing
// progresses) within KEEL_STALL_WORK_S, the report is written, and nothing else changes: when the hold ends, the list is built.
// With the RC5 give-up sooner than the limit, the first draw goes on before any verdict (no message).
PSM_TEST(a_loader_that_hangs_is_named_by_the_stall_watch) {
	const auto a = Dir("stall-a"), b = Dir("stall-b"), c = Dir("stall-c");
	CHECK_COLD(RunSession(a, ""));
	const auto list   = ListByScene(a);
	const auto report = (b / "stall.txt").string();
	const auto t0     = std::chrono::steady_clock::now();
	const auto r      = RunSession(b, "list hold no-draw stall", {list, "NPS5_PSM_PREPARE_LOADER_STALL_S=0", "KEEL_STALL_WATCH=1", "KEEL_STALL_WATCH_S=2",
	                                                         "KEEL_STALL_WORK_S=3", "NPS5_STALL_INJECT=prepare:0", "NPS5_STALL_INJECT_OK=1",
	                                                         "KEEL_STALL_REPORT=" + report});
	const auto wall   = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	PSM_CHECK(r.text.find("NPS5_STALL_INJECT prepare") != std::string::npos);
	PSM_CHECK(r.text.find("STALL MESSAGE The game has stopped responding. / Shader preparation is not progressing.") != std::string::npos);
	PSM_CHECK(r.text.find("verdict prepare-stuck") != std::string::npos);
	const auto at = r.text.find("STALL SAID 1 at ");
	PSM_CHECK(at != std::string::npos);
	const auto ms = at != std::string::npos ? std::strtoull(r.text.c_str() + at + 16, nullptr, 10) : 0ull;
	PSM_CHECK(ms >= 3000 && ms <= 5000); // KEEL_STALL_WORK_S + one poll (+ the start of the prepare)
	std::printf("STALLCASE verdict=prepare-stuck site=prepare message_after_start_ms=%llu session_wall_s=%.1f\n", ms, wall);
	std::ifstream      in(report);
	std::ostringstream text;
	text << in.rdbuf();
	PSM_CHECK(text.str().find("verdict prepare-stuck") != std::string::npos);
	PSM_CHECK(text.str().find("prepare") != std::string::npos);
	PSM_CHECK(r.text.find("cache: prepared") != std::string::npos); // (the hold ended: the list is still built)
	// the RC5 give-up acts first: no verdict, no message
	const auto q = RunSession(c, "list hold no-draw stall", {list, "NPS5_PSM_PREPARE_LOADER_STALL_S=1", "KEEL_STALL_WATCH=1", "KEEL_STALL_WATCH_S=4",
	                                                         "KEEL_STALL_WORK_S=4", "NPS5_STALL_INJECT=prepare:0", "NPS5_STALL_INJECT_OK=1",
	                                                         "KEEL_STALL_REPORT=" + (c / "stall.txt").string()});
	PSM_CHECK(q.text.find("nothing has progressed for 1 s") != std::string::npos);
	PSM_CHECK(q.text.find("STALL MESSAGE") == std::string::npos);
	PSM_CHECK(q.text.find("[keel-stall] verdict") == std::string::npos);
}

// A shader that was not ready in time (a slow or busy Mac) leaves its items unbuilt: the list is not marked as built, and the
// next start waits for it again (else they would be built while the game runs, at every start).
PSM_TEST(what_was_not_ready_in_time_is_waited_for_again) {
	const auto a = Dir("late-a"), b = Dir("late-b");
	CHECK_COLD(RunSession(a, ""));
	const auto list = ListByScene(a);
	const auto r    = RunSession(b, "list hold no-draw slow-shader", {list, "NPS5_PSM_PREPARE_SHADER_WAIT_MS=200"});
	PSM_CHECK(r.text.find(": not built in time") != std::string::npos);
	PSM_CHECK(r.text.find("not built in time: the list is not marked as built") != std::string::npos);
	PSM_CHECK(!fs::exists(b / "psm.prepared"));
	const auto again = RunSession(b, "list hold no-draw", {list});
	PSM_CHECK(again.text.find("FIRST 16 BUILT 16\n") != std::string::npos);
	PSM_CHECK(fs::exists(b / "psm.prepared"));
}

// A prepare says where its time went (a slow one: which step), and how many builds ran at once.
PSM_TEST(a_prepare_says_where_its_time_went) {
	const auto line = Cache::FormatPrepareTimes({6, 4, 180000000000ull, 900000000000ull, 120000000000ull, 30000000000ull, 4000000000ull, 500000000ull, 9, 11, 10});
	PSM_CHECK(line == "[psm] cache: prepare time: 180.0 s, builds at once 6 while held (start 9, learned 11, final 10), 4 beside the game; added up: list programs 900.0 s, "
	                  "MSL 120.0 s, Metal libraries 30.0 s, render pipelines 4.0 s, kernels 0.5 s");
	const auto a = Dir("times-a"), b = Dir("times-b");
	CHECK_COLD(RunSession(a, ""));
	const auto r  = RunSession(b, "list hold no-draw", {ListByScene(a)});
	const auto at = r.text.rfind("[psm] cache: prepare time: ");
	PSM_CHECK(at != std::string::npos);
	double   wall = 0, programs = -1, msl = -1, libraries = -1, pipelines = -1, kernels = -1;
	unsigned held = 0, beside = 0, pstart = 0, plearned = 0, pfinal = 0;
	PSM_EQ(std::sscanf(r.text.c_str() + at,
	                   "[psm] cache: prepare time: %lf s, builds at once %u while held (start %u, learned %u, final %u), %u beside the game; added up: list programs %lf s, MSL %lf s, "
	                   "Metal libraries %lf s, render pipelines %lf s, kernels %lf s",
	                   &wall, &held, &pstart, &plearned, &pfinal, &beside, &programs, &msl, &libraries, &pipelines, &kernels),
	       11);
	PSM_CHECK(held >= 2 && beside >= 1 && pstart >= 2 && pfinal >= 2); // (the first draw waited: boosted)
	PSM_CHECK(wall >= 0 && programs >= 0 && msl >= 0 && libraries >= 0 && pipelines >= 0 && kernels >= 0);
	// (this prepare's own, not the process's since it started; 0.1 s steps)
	PSM_CHECK(msl + libraries + pipelines + kernels <= (wall + 0.1) * std::max({held, pstart, pfinal, Jobs::ActiveCores()}) + 0.5);
}

// What draws do without is built all the same, but the first one does not wait for it.
PSM_TEST(the_first_draw_does_not_wait_for_what_it_can_do_without) {
	const auto a = Dir("spare-a"), b = Dir("spare-b"), c = Dir("spare-c");
	CHECK_COLD(RunSession(a, ""));
	const auto list = ListByScene(a);
	const auto r    = RunSession(b, "list hold no-draw spare", {list});
	PSM_CHECK(r.text.find("FIRST 11 BUILT 11\n") != std::string::npos); // of 16: without a pixel stage in two forms and its 3 pipelines
	PSM_CHECK(r.text.find("prepared 16 of 16 known shaders and pipelines") != std::string::npos);
	PSM_CHECK(fs::exists(b / "psm.prepared"));
	PSM_CHECK(RunSession(b, "list hold no-draw spare", {list}).text.find("FIRST 0 ") != std::string::npos);
	CHECK_WARM(RunSession(b, "list hold spare", {list}));
	// A prepare run builds it too.
	const auto run = RunSession(c, "list hold spare", {list, "KYTY_PIPELINE_LIST_PREPARE=1"});
	PSM_CHECK(run.text.find(" shaders=6 pipelines=6 known=0 compute=4\n") != std::string::npos);
}

// A pipeline that a draw does without: nil until it is built, and then it counts as built ahead.
PSM_TEST(a_spare_pipeline_is_no_live_build) {
	const auto r = RunSession(Dir("spare-d"), "spare-pipeline");
	PSM_CHECK(r.text.find("SPARE first=nil then=there pipelines live=6\n") != std::string::npos);
}

// Of a list that says where its pipelines are used: those of the scene the game starts in.
PSM_TEST(the_first_draw_waits_for_the_scene_of_a_list) {
	const auto a = Dir("scene-a");
	CHECK_COLD(RunSession(a, ""));
	const auto list  = ListByScene(a);
	const auto first = [&](const char* dir, std::vector<std::string> words) {
		words.push_back(list);
		words.push_back("NPS5_PSM_PREPARE_HOLD=scene");
		const auto r  = RunSession(Dir(dir), "list hold no-draw", words);
		const auto at = r.text.find("FIRST ");
		return at != std::string::npos ? std::atoi(r.text.c_str() + at + 6) : -1;
	};
	// 4 kernels; a level has 3 pipelines and their vertex and pixel stage (with the missing input: the record's own).
	const int menu = first("scene-b", {"CR_SCENE=menu"});
	PSM_EQ(menu, 4 + 3 + 2);
	PSM_EQ(first("scene-c", {"CR_SCENE=island"}), 4 + 3 + 2);
	PSM_EQ(first("scene-d", {"CR_SCENE=menu", "NPS5_PSM_PREPARE_SCENES=x,island"}), 4 + 6 + 4);
	PSM_EQ(first("scene-e", {"CR_SCENE=somewhere"}), menu); // (none of the list's: its first one)
	PSM_EQ(first("scene-f", {}), menu);
}

// What the scene the game enters needs of a list comes before the rest of it.
PSM_TEST(a_list_follows_the_game) {
	const auto a = Dir("follow-a");
	CHECK_COLD(RunSession(a, ""));
	const auto r = RunSession(Dir("follow-b"), "list follow", {ListByScene(a), "CR_SCENE=island", "NPS5_PSM_PREPARE_HOLD=none", "NPS5_PSM_JOB_THREADS=1"});
	CHECK_WARM(r);
	PSM_CHECK(r.text.find("scene island: 3 of the list's pipelines before the others") != std::string::npos);
}

// A prepare run builds everything and ends.
PSM_TEST(a_prepare_run) {
	const auto a = Dir("run-a"), b = Dir("run-b");
	CHECK_COLD(RunSession(a, ""));
	const auto list = ListByScene(a);
	const auto r    = RunSession(b, "list hold", {list, "KYTY_PIPELINE_LIST_PREPARE=1"});
	PSM_CHECK(WIFEXITED(r.status) && WEXITSTATUS(r.status) == 0 && r.text.find("RESULT") == std::string::npos);
	PSM_CHECK(r.text.find("KYTY_EVENT: prepare-done ") != std::string::npos);
	// the program cache is saved after prepare-done and before the _exit (EndPrepareRun)
	PSM_CHECK(r.text.find("TEST program cache flushed") != std::string::npos &&
	          r.text.find("TEST program cache flushed") > r.text.find("KYTY_EVENT: prepare-done "));
	PSM_CHECK(r.text.find(" shaders=6 pipelines=6 known=0 compute=4\n") != std::string::npos);
	CHECK_WARM(RunSession(b, "list hold", {list}));
}

// A list's mesh stages: one that puts out more than Metal's 32 KiB is refused and named, the same one
// under the name of its smaller groups is built.
PSM_TEST(a_lists_mesh_stages) {
	const auto     a = Dir("mesh-a"), b = Dir("mesh-b");
	Cache::Records records;
	for (const uint64_t guest: {0x500, 0x501}) {
		const Cache::ShaderRecord mesh {guest, guest * 16, static_cast<uint32_t>(ShaderType::Mesh)};
		(void)records.Add(mesh);
		PipelineKey key {};
		key.mesh         = 1;
		key.depth_format = static_cast<uint32_t>(MTLPixelFormatDepth32Float);
		Cache::PipelineRecord pipeline;
		pipeline.vertex = mesh.Key();
		pipeline.state  = Cache::EncodeState(key);
		(void)records.Add(pipeline);
	}
	PSM_CHECK(Cache::WriteRecords(a / "mesh.list", records));
	const auto r = RunSession(b, "list", {"CR_LIST=" + (a / "mesh.list").string()});
	PSM_CHECK(r.ok);
	PSM_CHECK(r.text.find("mesh size") != std::string::npos);
	Expect(__LINE__, "prepared", r.c.prepared, 3, r);
	PSM_CHECK(r.text.find("not built (list): pipeline vs 0000000000005000 ps 0000000000000000: refused by Metal") != std::string::npos);
	PSM_CHECK(r.text.find("not built (list): pipeline vs 0000000000005010") == std::string::npos);
}

// The same, killed meanwhile, and with a game that asks for the same at the same time.
PSM_TEST(a_list_is_interrupted) {
	const auto a = Dir("cut-a"), b = Dir("cut-b"), c = Dir("cut-c");
	CHECK_COLD(RunSession(a, ""));
	const std::vector<std::string> list {"CR_LIST=" + (a / "psm.journal").string()};
	const auto                     killed = RunSession(b, "list no-wait kill", list);
	PSM_CHECK(WIFSIGNALED(killed.status) && killed.ok && killed.modules == 8 && killed.made == 10);
	CHECK_WARM(RunSession(b, "list", list));
	for (int i = 0; i < 4; i++) {
		const auto r = RunSession(c, "list no-wait", list);
		PSM_CHECK(r.ok && r.modules == 8 && r.made == 10);
		PSM_EQ(r.c.shaders.store + r.c.shaders.live, uint64_t {10});
		PSM_EQ(r.c.shaders.failed + r.c.pipelines.failed + r.c.kernels.failed, uint64_t {0});
	}
	const auto q = RunSession(Dir("cut-d"), "list no-wait quit-while-compiling", {list[0], "NPS5_PSM_JOB_THREADS=1"});
	PSM_CHECK(q.ok && WIFEXITED(q.status) && WEXITSTATUS(q.status) == 0);
	// A list that is not there is none.
	CHECK_COLD(RunSession(Dir("cut-e"), "list", {"CR_LIST=/nonexistent"}));
}

// Records whose text is gone (another converter version): the list makes it again.
PSM_TEST(a_list_makes_the_journals_lost_texts) {
	const auto dir = Dir("lost"), a = Dir("lost-a");
	CHECK_COLD(RunSession(a, ""));
	fs::copy(a / "psm.journal", dir / "psm.journal");
	const auto r = RunSession(dir, "list", {"CR_LIST=" + (a / "psm.journal").string()});
	PSM_EQ(r.c.known, uint64_t {16});
	CHECK_WARM(r);
}

// Sessions that each add pipelines to the archive, of those macOS 27.2 cannot add to one that was
// read from its file ("expecting 'fragment' stage in pipeline no. .."): it holds everything.
PSM_TEST(the_archive_grows_over_sessions) {
	const auto                     dir = Dir("archive-grows");
	const std::vector<std::string> on {"NPS5_PSM_ARCHIVE=1"};
	for (uint32_t i = 0; i < 3; i++) {
		const auto r = RunSession(dir, "depth-only many-states-" + std::to_string(i), on);
		PSM_CHECK(r.ok && r.text.find("archive not written") == std::string::npos);
		PSM_EQ(r.archive_hits, i == 0 ? 0u : 8u + 60u * i); // (a session's own 60 are built)
		PSM_EQ(r.c.pipelines.live, uint64_t {i == 0 ? 8u + 60u : 60u});
	}
	const auto last = RunSession(dir, "depth-only many-states-2", on);
	PSM_EQ(last.archive_hits, 8u + 180u);
	PSM_EQ(last.c.pipelines.live, uint64_t {0});
}

PSM_TEST(a_draw_with_a_new_state_is_the_only_live_build) {
	const auto dir = Dir("state");
	CHECK_COLD(RunSession(dir, ""));
	const auto r = RunSession(dir, "more-states", {"NPS5_PSM_DIAG_LIVE_KEYS=1"});
	PSM_EQ(r.c.shaders.live, uint64_t {0});
	PSM_EQ(r.c.pipelines.live, uint64_t {2});
	PSM_CHECK(r.text.find("live key (pipeline)") != std::string::npos);
	PSM_CHECK(r.text.find("depthFormat=252 (known: 0)") != std::string::npos);
	const auto again = RunSession(dir, "more-states");
	PSM_EQ(again.c.pipelines.live, uint64_t {0});
	PSM_EQ(again.c.pipelines.store, uint64_t {8});
}

// A shader on the deny list is not brought back from the store.
PSM_TEST(a_denied_shader_stays_denied) {
	const auto dir = Dir("denied");
	CHECK_COLD(RunSession(dir, ""));
	const auto r = RunSession(dir, "", {"NPS5_PSM_SHADER_DENY=1020"}); // guest 0x102 * 16
	PSM_CHECK(r.ok);
	PSM_EQ(r.modules, 7u);
	PSM_CHECK(r.text.find("is on the deny list") != std::string::npos);
	CHECK_WARM(RunSession(dir, ""));
}

// The pipeline archive is in memory while it is needed only: to build ahead, and to add to it.
PSM_TEST(the_archive_is_released_after_preparing) {
	const auto                     dir = Dir("archive");
	const std::vector<std::string> on {"NPS5_PSM_ARCHIVE=1"};
	CHECK_COLD(RunSession(dir, "", on));
	auto r = RunSession(dir, "more-states", on); // two new ones, built after the release
	PSM_EQ(r.archive_hits, 6u);
	for (int i = 0; i < 3 && r.archive_open != 0; i++) { // (released behind WaitPrepared)
		r = RunSession(dir, "more-states", on);
	}
	PSM_EQ(r.archive_open, 0u);
	r = RunSession(dir, "more-states", on);
	PSM_EQ(r.archive_hits, 8u); // they went into the file
	PSM_EQ(r.c.pipelines.live, uint64_t {0});
	for (const auto& f: fs::directory_iterator(dir)) { // a whole file, and nothing left behind
		PSM_CHECK(f.path().string().find(".tmp") == std::string::npos);
	}
}

// By default there is none: it would cost three times its size in memory.
PSM_TEST(no_archive_by_default) {
	const auto dir = Dir("no-archive");
	CHECK_COLD(RunSession(dir, ""));
	const auto r = RunSession(dir, "");
	CHECK_WARM(r);
	PSM_EQ(r.archive_hits + r.archive_open, 0u);
	for (const auto& f: fs::directory_iterator(dir)) {
		PSM_CHECK(f.path().extension() != ".metalar");
	}
}

PSM_TEST(preparing_off_still_records) {
	const auto dir = Dir("off");
	CHECK_COLD(RunSession(dir, "", {"NPS5_PSM_PREPARE=0"}));
	const auto r = RunSession(dir, "no-prepare");
	PSM_CHECK(r.ok && r.made == 10);
	PSM_EQ(r.c.prepared, uint64_t {0});
	CHECK_WARM(RunSession(dir, ""));
}

// A game that does not wait for it meets the preparing threads at the same shaders.
PSM_TEST(preparing_while_the_game_draws) {
	const auto dir = Dir("race");
	CHECK_COLD(RunSession(dir, ""));
	for (int i = 0; i < 4; i++) {
		const auto r = RunSession(dir, "no-wait");
		PSM_CHECK(r.ok && r.modules == 8 && r.made == 10);
		PSM_EQ(r.c.shaders.store + r.c.shaders.live, uint64_t {10});
		PSM_EQ(r.c.pipelines.store + r.c.pipelines.live, uint64_t {6});
	}
}

// Two titles in one cache dir: a journal each, one store.
PSM_TEST(a_journal_per_title) {
	const auto dir = Dir("titles");
	CHECK_COLD(RunSession(dir, "", {"ASTROHYBRID_CACHE_TITLE_ID=PPSA00001"}));
	PSM_CHECK(fs::exists(dir / "PPSA00001.journal"));
	PSM_CHECK(!fs::exists(dir / "psm.journal"));
	CHECK_WARM(RunSession(dir, "", {"ASTROHYBRID_CACHE_TITLE_ID=PPSA00001"}));
	const auto other = RunSession(dir, "", {"ASTROHYBRID_CACHE_TITLE_ID=PPSA00002"});
	PSM_CHECK(other.ok);
	PSM_EQ(other.c.known, uint64_t {0}); // not the first title's pipelines
	PSM_CHECK(fs::exists(dir / "PPSA00002.journal"));
	CHECK_COLD(RunSession(dir, "", {"ASTROHYBRID_CACHE_TITLE_ID=../x"})); // a name, not a path
	PSM_CHECK(fs::exists(dir / "x.journal"));
}

PSM_TEST(records_carry_the_scene) {
	const auto dir = Dir("scene");
	CHECK_COLD(RunSession(dir, "", {"CR_SCENE=hub_level"}));
	(void)RunSession(dir, "more-states", {"CR_SCENE=sky level"}); // (a name ends at a blank)
	Cache::Records records;
	PSM_CHECK(Cache::ReadRecords(dir / "psm.journal", records));
	PSM_EQ(records.pipelines.size(), size_t {8});
	PSM_CHECK(records.usage[records.shaders[0].Key()].levels == std::vector<std::string> {"hub_level"});
	PSM_CHECK(records.usage[records.pipelines[5].Key()].levels == std::vector<std::string> {"hub_level"});
	PSM_CHECK(records.usage[records.pipelines[7].Key()].levels == std::vector<std::string> {"sky"});
}

// The first draw waits for the scene the game starts in; what later scenes use is built behind it.
PSM_TEST(the_first_scene_comes_first) {
	const auto dir = Dir("first");
	CHECK_COLD(RunSession(dir, "", {"CR_SCENE=menu"}));
	(void)RunSession(dir, "more-states", {"CR_SCENE=island"}); // two pipelines more
	const auto r = RunSession(dir, "more-states wait-all", {"CR_SCENE=menu"});
	PSM_CHECK(r.text.find("FIRST 16\n") != std::string::npos);
	PSM_EQ(r.c.prepared, uint64_t {18});
	PSM_EQ(r.c.pipelines.live, uint64_t {0});
	PSM_EQ(r.c.pipelines.store, uint64_t {8});
	const auto all = RunSession(dir, "more-states", {"NPS5_PSM_PREPARE_ALL=1"});
	PSM_CHECK(all.text.find("FIRST 18\n") != std::string::npos);
	PSM_EQ(all.c.prepared, uint64_t {18});
	PSM_EQ(all.c.pipelines.live, uint64_t {0});
	CHECK_COLD(RunSession(Dir("no-scene"), "")); // nobody names scenes: everything is the first's
	PSM_CHECK(RunSession(Dir("no-scene", false), "").text.find("FIRST 16\n") != std::string::npos);
}

PSM_TEST(use_counts_and_order_are_kept) {
	const auto dir = Dir("uses");
	CHECK_COLD(RunSession(dir, ""));
	Cache::Records records;
	PSM_CHECK(Cache::ReadRecords(dir / "psm.journal", records));
	PSM_EQ(records.shaders.size(), size_t {10});
	PSM_EQ(records.pipelines.size(), size_t {6});
	PSM_EQ(records.shaders[0].guest, uint64_t {0x100});
	PSM_EQ(records.shaders[4].guest, uint64_t {0x200});
	for (const auto& p: records.pipelines) {
		PSM_CHECK(records.usage[p.Key()].uses >= 6); // 5 draws and the twin's
	}
}

// What a second start finds on disk: Metal's cache folder of the app, and the bytes under a folder.
PSM_TEST(the_disk_of_the_next_start_is_counted) {
	PSM_CHECK(Cache::MetalCacheFolder("/c/", "com.x.y") == fs::path("/c/com.x.y/com.apple.metal"));
	PSM_CHECK(Cache::MetalCacheFolder("/c", "").empty());   // (a tool without a bundle)
	PSM_CHECK(Cache::MetalCacheFolder("", "com.x.y").empty());
	PSM_CHECK(Cache::MetalCacheFolder("/c", "../x").empty() && Cache::MetalCacheFolder("/c", "..").empty()); // (never outside the cache folder)
	const auto dir = fs::temp_directory_path() / ("psm-disk-" + std::to_string(getpid()));
	fs::create_directories(dir / "a" / "b");
	std::ofstream(dir / "one", std::ios::binary) << std::string(1000, 'x');
	std::ofstream(dir / "a" / "b" / "two", std::ios::binary) << std::string(24, 'y');
	PSM_CHECK(Cache::FolderBytes(dir) == 1024);
	PSM_CHECK(Cache::FolderBytes(dir / "a") == 24);
	PSM_CHECK(Cache::FolderBytes(dir / "none") == 0);
	PSM_CHECK(Cache::FolderBytes({}) == 0);
	PSM_CHECK(Cache::FolderBytes(dir / "one") == 0); // (a file is no folder)
	fs::remove_all(dir);
}

int main(int argc, char** argv) {
	if (argc > 1 && std::strcmp(argv[1], "--session") == 0) {
		@autoreleasepool {
			return Session();
		}
	}
	return PsmTest::Main(argc, argv);
}
