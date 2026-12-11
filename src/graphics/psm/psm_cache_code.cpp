// psm: a pipeline list's code from the game's packed shader library (psm_cache_code.h).

#include "graphics/psm/psm_cache_code.h"

#include "graphics/host_gpu/renderer/pipeline/ue5CodeWarm.h"

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <thread>

namespace Libs::Graphics::Psm::Cache {

namespace {

namespace Warm = Ue5CodeWarm;

// No list | one is being read | it lacks code | that is being fetched | nothing more to wait for.
enum class Phase : uint8_t { None, Expected, Wanted, Running, Done };

struct State {
	std::mutex                      mutex; // all of these
	std::condition_variable         changed;
	Phase                           phase = Phase::None;
	std::unique_ptr<Warm::ListWarm> warm; // (its store is written by whoever runs: GuestReady)
};

State& S() {
	static auto* state = new State; // never destroyed: the threads may outlive main()
	return *state;
}

void Log(const std::string& line) {
	std::fprintf(stderr, "[psm] cache: %s\n", line.c_str());
}

void Set(Phase phase) {
	auto& s = S();
	{
		std::scoped_lock lock(s.mutex);
		s.phase = phase;
	}
	s.changed.notify_all();
}

} // namespace

void ExpectListCode() {
	const auto config = Warm::ParseEnv([](const char* name) { return std::getenv(name); });
	if (!config.store_path.empty() && Warm::OffReason(config, Warm::HostHasReader()).empty()) {
		Set(Phase::Expected);
	}
}

void ListCodeDecided() {
	auto& s = S();
	{
		std::scoped_lock lock(s.mutex);
		if (s.phase != Phase::Expected) {
			return;
		}
		s.phase = Phase::Done;
	}
	s.changed.notify_all();
}

bool FetchListCode(const PipelineList::File& list, const std::array<uint32_t, 3>& sizes, PipelineList::ReadCodeFn read,
                   const std::function<bool()>& stopped) {
	auto& s = S();
	{
		std::scoped_lock lock(s.mutex);
		if (s.phase != Phase::Expected) {
			return false;
		}
	}
	auto            file = std::make_unique<PipelineList::File>(list); // (kept as long as it is fetched for)
	Warm::CtorInput in;
	in.file            = file.get();
	in.sizes           = sizes;
	in.read            = std::move(read);
	in.read_image      = [](PipelineList::CodeFile) { return std::vector<uint8_t> {}; };
	in.title_id        = list.info.title_id;
	const char* version = std::getenv("KYTY_PIPELINE_LIST_APP_VER"); // (the game's; the Vulkan renderer's stamp too)
	in.version          = version != nullptr && *version != 0 ? std::string(version) : list.info.app_version;
	in.host_has_reader = Warm::HostHasReader();
	in.getenv          = [](const char* name) { return std::getenv(name); };
	in.log             = Log;
	auto ctor          = Warm::ResolveAtCtor(in);
	if (!ctor.defer) {
		ListCodeDecided();
		return false;
	}
	ctor.warm->file_holder           = std::move(file);
	ctor.warm->cfg.wait_before_entry = false; // (the first draw waits)
	Warm::ArmDeferred(*ctor.warm, Log);
	std::unique_lock lock(s.mutex);
	s.warm  = std::move(ctor.warm);
	s.phase = Phase::Wanted;
	s.changed.notify_all();
	// Until the game is loaded and the library read. (Who reads it ends by itself: KYTY_UE5_CODE_MAX_S.)
	const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(120);
	while (s.phase != Phase::Done) {
		s.changed.wait_for(lock, std::chrono::milliseconds(100));
		if (s.phase == Phase::Wanted && (stopped() || std::chrono::steady_clock::now() > until)) {
			s.phase = Phase::Done; // nobody came
			Warm::g_deferred.store(false, std::memory_order_release);
			Log("UE5 code: the game was never ready: its shader library is not read");
			s.warm.reset();
			return false;
		}
	}
	s.warm.reset(); // closes the store
	return true;
}

void GuestReady(bool never) {
	auto&            s = S();
	Warm::ListWarm*  warm = nullptr;
	{
		std::unique_lock lock(s.mutex);
		if (!never) { // the list is being read: what does it lack?
			s.changed.wait_for(lock, std::chrono::seconds(60), [&] { return s.phase != Phase::Expected; });
		}
		if (s.phase != Phase::Wanted) {
			return;
		}
		s.phase = Phase::Running;
		warm    = s.warm.get();
	}
	Warm::LaunchOps ops;
	ops.log             = Log;
	ops.build_list      = [](PipelineList::Resolved&&, const PipelineList::ResolveStats&) {}; // (the loader reads the store)
	ops.drop_list       = [](const PipelineList::ResolveStats&) {};
	ops.start_consumers = [] {};
	ops.run_prepare     = [] {};
	ops.wait_entry      = [] {};
	ops.release         = [] {};
	ops.park            = [] { // The window was closed: the game must not start while the process ends (bounded).
		for (int i = 0; i < 600; i++) {
			std::this_thread::sleep_for(std::chrono::milliseconds(100));
		}
	};
	(void)Warm::RunLaunch(warm, warm->cfg, never, /*prepare=*/false, ops);
	Warm::g_deferred.store(false, std::memory_order_release);
	Set(Phase::Done);
}

} // namespace Libs::Graphics::Psm::Cache

// The front end's two calls of the Vulkan renderer's pipeline cache (hybrid/kytyGpuBridge.cpp, libs/agc.cpp).
namespace Libs::Graphics {
void PipelineCacheGuestReady();
void PipelineCacheUe5AtCreate();

void PipelineCacheGuestReady() {
	Psm::Cache::GuestReady(false);
}
void PipelineCacheUe5AtCreate() {
	Psm::Cache::GuestReady(true);
}
} // namespace Libs::Graphics
