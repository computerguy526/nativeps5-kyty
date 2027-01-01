#include "graphics/presentation/videoOut.h"

#include "common/abi.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/cpuPlacement.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/flightRec.h"
#include "common/guestAddress.h"
#include "common/guestWords.h"
#include "common/hangTrace.h"
#include "common/hleWaitStats.h"
#include "common/latTrace.h"
#include "common/limiter.h"
#include "common/liveSwitch.h"
#include "common/logging/log.h"
#include "common/paceLog.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "common/timer.h"
#include "graphics/guest_gpu/command_processor/passCensus.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/renderer/eopTimestamps.h"
#include "graphics/host_gpu/renderer/gpuOpProfiler.h"
#include "graphics/host_gpu/renderer/gpuTiming.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"
#include "graphics/host_gpu/renderer/passTrace.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/loadCard.h"
#include "graphics/presentation/autoCap.h"
#include "graphics/presentation/pacer.h"
#include "graphics/presentation/performanceOverlay.h"
#include "graphics/presentation/presenter.h"
#include "graphics/presentation/renderDoc.h"
#include "graphics/presentation/window/lowLatency.h"
#include "kernel/eventQueueFilters.h"
#include "kernel/pthread.h"
#include "libs/controller.h"
#include "libs/errno.h"
#include "libs/hmd2.h"
#include "libs/libs.h"
#include "loader/systemContent.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_vm.h>
#endif
#include <fmt/format.h>
#include <list>
#include <thread>
#include <vector>

namespace Libs::Graphics {
struct GraphicContext;
} // namespace Libs::Graphics

namespace Libs::VideoOut {

LIB_NAME("VideoOut", "VideoOut");

namespace EventQueue = LibKernel::EventQueue;

constexpr int      VIDEO_OUT_EVENT_FLIP                                 = 0;
constexpr int      VIDEO_OUT_EVENT_VBLANK                               = 1;
constexpr int      VIDEO_OUT_EVENT_PRE_VBLANK_START                     = 2;
constexpr int      VIDEO_OUT_EVENT_SET_MODE                             = 8;
constexpr int      VIDEO_OUT_TRUE                                       = 1;
constexpr int      VIDEO_OUT_FALSE                                      = 0;
constexpr int      VIDEO_OUT_BUS_TYPE_MAIN                              = 0;
constexpr int      VIDEO_OUT_BUS_TYPE_OVERLAY                           = 1;
constexpr int      VIDEO_OUT_BUS_TYPE_SUB                               = 2;
constexpr int      VIDEO_OUT_BUS_TYPE_HMD2_MAIN                          = 32;
constexpr int      VIDEO_OUT_FLIP_MODE_VSYNC                            = 1;
constexpr int      VIDEO_OUT_FLIP_MODE_VSYNC_MULTI                      = 4;
constexpr int      VIDEO_OUT_FLIP_MODE_SLAVE                            = 8;
constexpr int      VIDEO_OUT_FLIP_MODE_MASTER                           = 9;
constexpr int      VIDEO_OUT_BUFFER_INDEX_BLACK                         = -2;
constexpr int      VIDEO_OUT_BUFFER_INDEX_BLANK                         = -1;
constexpr int      VIDEO_OUT_BUFFER_NUM_MAX                             = 16;
constexpr size_t   VIDEO_OUT_FLIP_QUEUE_CAPACITY                        = 16;
constexpr int      VIDEO_OUT_BUFFER_ATTRIBUTE_NUM_MAX                   = 4;
constexpr uint64_t VIDEO_OUT_OUTPUT_MODE_DEFAULT                        = 0x0000000000000001ULL;
constexpr uint64_t VIDEO_OUT_OUTPUT_MODE_119_88HZ                       = 0x000000000000000FULL;
constexpr uint64_t VIDEO_OUT_REFRESH_RATE_59_94HZ                       = 3;
constexpr uint64_t VIDEO_OUT_REFRESH_RATE_119_88HZ                      = 13;
constexpr int      VIDEO_OUT_BUFFER_ATTRIBUTE_CATEGORY_UNCOMPRESSED     = 0;
constexpr int      VIDEO_OUT_BUFFER_ATTRIBUTE_CATEGORY_COMPRESSED       = 1;
constexpr int      VIDEO_OUT_BUFFER_ATTRIBUTE_CATEGORY_HMD2              = 0x10;
constexpr uint64_t VIDEO_OUT_BUFFER_ATTRIBUTE_OPTION_STRICT_COLORIMETRY = 8;
constexpr uint64_t VIDEO_OUT_BUFFER_ATTRIBUTE_OPTION_ALPHA_PREMULTIPLIED = 32;

enum class VideoOutEventKind : uintptr_t {
	Flip           = VIDEO_OUT_EVENT_FLIP,
	Vblank         = VIDEO_OUT_EVENT_VBLANK,
	PreVblankStart = VIDEO_OUT_EVENT_PRE_VBLANK_START,
	OutputMode     = VIDEO_OUT_EVENT_SET_MODE,
};

enum class FlipRequestSource { Cpu, GpuEop };

struct VideoOutEventState;

struct VideoOutEventRegistration {
	EventQueue::KernelEqueue            handle = EventQueue::KERNEL_EQUEUE_INVALID;
	std::shared_ptr<VideoOutEventState> state;
	VideoOutEventKind                   kind = VideoOutEventKind::Flip;
};

using VideoOutEventRegistrationRef = std::shared_ptr<VideoOutEventRegistration>;
using VideoOutEventQueues          = std::vector<VideoOutEventRegistrationRef>;

struct VideoOutEventState {
	Common::Mutex       mutex;
	VideoOutEventQueues flip;
	VideoOutEventQueues pre_vblank;
	VideoOutEventQueues vblank;
	VideoOutEventQueues output_mode;
};

struct VideoOutBufferAttribute2 {
	uint32_t reserved0;
	uint32_t tiling_mode;
	uint32_t aspect_ratio;
	uint32_t width;
	uint32_t height;
	uint32_t pitch_in_pixel;
	uint64_t option;
	uint64_t pixel_format;
	uint64_t dcc_cb_register_clear_color;
	uint32_t dcc_control;
	uint32_t pad0;
	uint64_t reserved1[3];
};

// PS5 layout
struct VideoOutFlipStatus {
	uint64_t count                    = 0;
	uint64_t processTime              = 0;
	uint64_t reserved0                = 0;
	int64_t  flipArg                  = 0;
	uint64_t reserved1                = 0;
	uint64_t processTimeCounter       = 0;
	int32_t  gcQueueNum               = 0;
	int32_t  flipPendingNum           = 0;
	int32_t  currentBuffer            = 0;
	uint32_t reserved2                = 0;
	uint64_t submitProcessTimeCounter = 0;
	uint64_t reserved3[7]             = {};
};

// PS5 layout
struct VideoOutVblankStatus {
	uint64_t count              = 0;
	uint64_t processTime        = 0;
	uint64_t reserved           = 0;
	uint64_t processTimeCounter = 0;
	uint8_t  flags              = 0;
	uint8_t  phase              = 0;
	uint8_t  pad1[6]            = {};
};

struct VideoOutOutputStatus {
	uint32_t resolution   = 0;
	uint32_t dynamicRange = 0;
	uint64_t refreshRate  = 0;
	uint64_t flags        = 0;
	uint64_t reserved[3]  = {};
};
static_assert(sizeof(VideoOutOutputStatus) == 0x30); // Also used by VideoOutVrrStatus.

struct VideoOutOutputOptions {
	uint32_t internalData[16] = {};
};

struct VideoOutColorSettings {
	float    gamma       = 1.0f;
	uint32_t reserved[3] = {};
};

struct VideoOutBuffers {
	const void* data;
	const void* metadata;
	const void* reserved[2];
};

struct VideoOutBuffer {
	int      group_index      = -1;
	uint64_t data_address     = 0;
	uint64_t metadata_address = 0;

	[[nodiscard]] bool Occupied() const noexcept { return group_index >= 0; }
};

struct BufferAttributeGroup {
	VideoOutBufferAttribute2 attribute {};
	int                      category = VIDEO_OUT_BUFFER_ATTRIBUTE_CATEGORY_UNCOMPRESSED;
	bool                     occupied = false;

	[[nodiscard]] Graphics::ImageInfo ImageInfo(const VideoOutBuffer& buffer) const;
};

struct VideoOutConfig {
	Common::Mutex                       mutex;
	Common::CondVar                     vblank_cond;
	std::shared_ptr<VideoOutEventState> events      = std::make_shared<VideoOutEventState>();
	uint64_t                            generation  = 0; // Bumped on every open and close.
	bool                                opened      = false;
	int                                 bus         = 0;
	VideoOutConfig*                     master      = nullptr;
	uint32_t                            slave_count = 0;
	int                                 flip_rate   = 0;
	uint64_t                            output_mode = VIDEO_OUT_OUTPUT_MODE_DEFAULT;
	uint64_t                            pre_vblanks = 0;
	uint64_t                            flip_vblank = 0; // vblank_status.count at the last flip.
	VideoOutFlipStatus                  flip_status;
	VideoOutVblankStatus                vblank_status;
	std::array<VideoOutBuffer, VIDEO_OUT_BUFFER_NUM_MAX>                 buffers;
	std::array<BufferAttributeGroup, VIDEO_OUT_BUFFER_ATTRIBUTE_NUM_MAX> groups;
};

// Frame work time (GPU service time: ready - max(submit, previous ready)) accumulated by
// FlipQueue::Complete, drained by AutoCapTick. Lets autocap see headroom of a capped game (the
// presented interval saturates at the cap).
static std::atomic<uint64_t> g_autocap_work_ticks {0};
static std::atomic<uint32_t> g_autocap_work_count {0};
static std::atomic<uint64_t> g_autocap_prev_ready {0};

// nps5 pacer (KYTY_PACER, pacer.h): per-frame cost samples (ready tick, cost in ticks), one writer
// (FlipQueue::Complete under its mutex), drained by PacerTick on the vblank thread.
static std::atomic<uint64_t> g_pacer_last_present {0};
static std::atomic<bool>     g_pacer_on_flag {false}; // KYTY_PACER on (mirrors the live switch)
static constexpr uint64_t    kPacerRing = 256;
static std::atomic<uint64_t> g_pacer_ring_ready[kPacerRing];
static std::atomic<uint64_t> g_pacer_ring_cost[kPacerRing];
static std::atomic<uint64_t> g_pacer_ring_head {0};

class FlipQueue {
public:
	FlipQueue(Graphics::Presenter& presenter, uint32_t width, uint32_t height)
	    : m_presenter(presenter), m_width(width), m_height(height) {}
	~FlipQueue();
	KYTY_CLASS_NO_COPY(FlipQueue);

	bool Reserve(VideoOutConfig& cfg, int index, int64_t flip_arg, FlipRequestSource source,
	             uint64_t& request_id);
	void Cancel(VideoOutConfig& cfg);
	void Prepare(uint64_t request_id, Graphics::CommandBuffer& buffer);
	void Complete(uint64_t request_id);
	void WaitForSubmitSlot(VideoOutConfig& cfg);
	bool     Flip();
	void     Wait(VideoOutConfig& cfg, int index, uint64_t before);
	bool     IsPending(VideoOutConfig& cfg, int index, uint64_t before);
	uint64_t NextRequestId() {
		Common::LockGuard lock(m_mutex);
		return m_next_request_id;
	}

private:
	enum class RequestState { Reserved, Ready, Presenting };

	struct Request {
		uint64_t                    id;
		uint64_t                    group;
		VideoOutConfig*             cfg;
		VideoOutConfig*             master;
		uint64_t                    generation;
		int                         index;
		int64_t                     flip_arg;
		uint64_t                    submit_ptc;
		FlipRequestSource           source;
		RequestState                state;
		Graphics::Presenter::Frame* frame;
		bool                        premultiplied_alpha;
		uint64_t                    latency_frame; // ASTROHYBRID_LOW_LATENCY frame number
		// KYTY_HOLD_SKIPPED_DRAWS: the main display keeps the frame it shows (TakeFrameHold).
		bool     hold = false;
		uint64_t ready_tick;  // nps5 frame pacing: QPC when the frame became Ready
		uint64_t submit_tick; // nps5 autocap: QPC when the request was created
	};

	Graphics::Presenter& m_presenter;
	const uint32_t       m_width;
	const uint32_t       m_height;
	Common::Mutex        m_mutex;
	Common::CondVar      m_submit_slot_cond_var;
	Common::CondVar      m_done_cond_var;
	std::list<Request>   m_requests;
	std::list<Request>   m_cpu_requests;
	std::list<Request>   m_cancelled_requests;
	uint64_t             m_next_request_id = 1;

public:
	// nps5 ryfence F5: the wait service (VideoOutDriver::SetFlipWaitService).
	std::atomic<void (*)(void*)> m_wait_service {nullptr};
	std::atomic<void*>           m_wait_service_user {nullptr};
	// Waits on `cv` until `done()`; with a service, in 1 ms steps, calling it unlocked in between.
	template <typename Done>
	void ServicedWait(Common::CondVar& cv, Done&& done) {
		while (!done()) {
			auto* service = m_wait_service.load(std::memory_order_acquire);
			if (service == nullptr) {
				cv.Wait(&m_mutex);
				continue;
			}
			m_mutex.Unlock();
			service(m_wait_service_user.load(std::memory_order_acquire));
			m_mutex.Lock();
			if (done()) {
				break;
			}
			(void)cv.WaitFor(&m_mutex, 1000);
		}
	}
};

struct VideoOutDriver::Impl {
public:
	static constexpr std::array VIDEO_OUT_BUSES {VIDEO_OUT_BUS_TYPE_MAIN,
	                                             VIDEO_OUT_BUS_TYPE_OVERLAY, VIDEO_OUT_BUS_TYPE_SUB,
	                                             VIDEO_OUT_BUS_TYPE_HMD2_MAIN};
	static constexpr int VIDEO_OUT_NUM_MAX = VIDEO_OUT_BUSES.size() + 1;

	Impl(uint32_t width, uint32_t height, Graphics::Presenter& presenter)
	    : width(width), height(height), m_renderer(presenter.Renderer()), m_presenter(presenter),
	      m_flip_queue(presenter, width, height) {
		EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
		m_present_thread = std::jthread([this](std::stop_token token) { PresentThread(token); });
	}
	~Impl();
	KYTY_CLASS_NO_COPY(Impl);

	int             Open(int bus_type, int index);
	bool            Close(int handle);
	VideoOutConfig* Get(int handle);
	int             SetFlipMaster(int slave_handle, int master_handle);

	FlipQueue&               GetFlipQueue() { return m_flip_queue; }
	Graphics::RenderContext& Renderer() const noexcept { return m_renderer; }
	bool                     IsHdrSupported() const noexcept { return m_presenter.IsHdrSupported(); }

	void VblankBegin();
	void VblankEnd();
	void PresentThread(std::stop_token token);

	const uint32_t width; // The output size of every port.
	const uint32_t height;

private:
	[[nodiscard]] bool IsOpenedLocked(int handle) const {
		return handle > 0 && handle < VIDEO_OUT_NUM_MAX && m_video_out_ctx[handle].opened;
	}

	Common::Mutex            m_mutex;
	VideoOutConfig           m_video_out_ctx[VIDEO_OUT_NUM_MAX];
	Graphics::RenderContext& m_renderer;
	Graphics::Presenter&     m_presenter;
	FlipQueue                m_flip_queue;
	std::jthread             m_present_thread;
};

static std::unique_ptr<VideoOutDriver> g_video_out_driver;

static VideoOutDriver::Impl& DriverState() {
	EXIT_IF(g_video_out_driver == nullptr);
	return g_video_out_driver->State();
}

static uintptr_t VideoOutEventId(VideoOutEventKind kind) {
	return static_cast<uintptr_t>(kind);
}

static VideoOutEventQueues& VideoOutEventQueuesFor(VideoOutEventState& state,
                                                   VideoOutEventKind   kind) {
	switch (kind) {
		case VideoOutEventKind::Flip: return state.flip;
		case VideoOutEventKind::Vblank: return state.vblank;
		case VideoOutEventKind::PreVblankStart: return state.pre_vblank;
		case VideoOutEventKind::OutputMode: return state.output_mode;
	}
	EXIT("unsupported video-out event kind\n");
	return state.flip;
}

static intptr_t MakeVideoOutEventData(intptr_t current_data, void* trigger_data) {
	return EventQueue::VideoOutEventData(
	    current_data, static_cast<uint64_t>(reinterpret_cast<intptr_t>(trigger_data)),
	    LibKernel::KernelReadTsc());
}

static void ResetVideoOutEvent(EventQueue::KernelEqueueEvent* event) {
	EXIT_IF(event == nullptr);
	event->triggered    = false;
	event->event.fflags = 0;
	event->event.data   = 0;
}

// Occurrences the guest has not consumed yet merge into the pending event: the counter
// (sceVideoOutGetEventCount) counts them and the payload is the newest one. KYTY_EQUEUE_COALESCE=0
// restores the old one-copy-per-occurrence queue.
static void TriggerVideoOutEvent(EventQueue::KernelEqueueEvent* event, void* trigger_data) {
	EXIT_IF(event == nullptr);

	EventQueue::KernelEqueueApplyTrigger(
	    event, EventQueue::VideoOutNextState(
	               event->event, static_cast<uint64_t>(reinterpret_cast<intptr_t>(trigger_data)),
	               LibKernel::KernelReadTsc()));
}

static void RemoveVideoOutEventQueue(EventQueue::KernelEqueue       eq,
                                     EventQueue::KernelEqueueEvent* event) {
	if (event == nullptr || event->filter.data == nullptr) {
		return;
	}

	auto* registration = static_cast<VideoOutEventRegistration*>(event->filter.data);
	auto  state        = registration->state;
	if (registration->handle != eq || !state) {
		return;
	}
	auto&             queues = VideoOutEventQueuesFor(*state, registration->kind);
	Common::LockGuard lock(state->mutex);
	const auto        entry =
	    std::find_if(queues.begin(), queues.end(), [registration](const auto& candidate) {
		    return candidate.get() == registration;
	    });
	if (entry != queues.end()) {
		queues.erase(entry);
	}
}

static void TriggerVideoOutEvents(VideoOutConfig& video_out, VideoOutEventKind kind,
                                  void* trigger_data) {
	VideoOutEventQueues queues;
	{
		Common::LockGuard lock(video_out.events->mutex);
		queues = VideoOutEventQueuesFor(*video_out.events, kind);
	}
	for (const auto& registration: queues) {
		const auto result =
		    EventQueue::KernelTriggerEvent(registration->handle, VideoOutEventId(kind),
		                                   EventQueue::KERNEL_EVFILT_VIDEO_OUT, trigger_data);
		EXIT_NOT_IMPLEMENTED(result != OK && result != LibKernel::KERNEL_ERROR_EBADF &&
		                     result != LibKernel::KERNEL_ERROR_ENOENT);
	}
}

static void DeleteVideoOutEvents(const VideoOutEventQueues& queues, VideoOutEventKind kind) {
	for (const auto& registration: queues) {
		const auto result = EventQueue::KernelDeleteEvent(
		    registration->handle, VideoOutEventId(kind), EventQueue::KERNEL_EVFILT_VIDEO_OUT);
		EXIT_NOT_IMPLEMENTED(result != OK && result != LibKernel::KERNEL_ERROR_EBADF &&
		                     result != LibKernel::KERNEL_ERROR_ENOENT);
	}
}

static int RegisterVideoOutEvent(int handle, EventQueue::KernelEqueue eq, VideoOutEventKind kind,
                                 void* udata) {
	auto* video_out = DriverState().Get(handle);
	if (video_out == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}

	Common::LockGuard lock(video_out->mutex);
	if (!video_out->opened) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}
	if (kind == VideoOutEventKind::OutputMode) {
		LOGF("\t eq     = 0x%016" PRIx64 "\n"
		     "\t handle = %d\n"
		     "\t udata  = 0x%016" PRIx64 "\n",
		     static_cast<uint64_t>(eq), handle, reinterpret_cast<uint64_t>(udata));
	}
	if (eq == EventQueue::KERNEL_EQUEUE_INVALID) {
		return VIDEO_OUT_ERROR_INVALID_EVENT_QUEUE;
	}
	if (!EventQueue::KernelPinEqueue(eq)) {
		return VIDEO_OUT_ERROR_INVALID_EVENT_QUEUE;
	}
	auto        event_state         = video_out->events;
	auto&       queues              = VideoOutEventQueuesFor(*event_state, kind);
	const bool  initially_triggered = kind == VideoOutEventKind::OutputMode;
	void* const initial_trigger_data =
	    initially_triggered ? reinterpret_cast<void*>(video_out->output_mode) : nullptr;

	EventQueue::KernelEqueueEvent event {};
	event.triggered    = initially_triggered;
	event.event.ident  = VideoOutEventId(kind);
	event.event.filter = EventQueue::KERNEL_EVFILT_VIDEO_OUT;
	event.event.udata  = udata;
	event.event.fflags = initially_triggered ? 1u : 0u;
	event.event.data   = initially_triggered ? MakeVideoOutEventData(0, initial_trigger_data) : 0;
	event.filter.delete_event_func = RemoveVideoOutEventQueue;
	event.filter.reset_func        = ResetVideoOutEvent;
	event.filter.trigger_func      = TriggerVideoOutEvent;

	VideoOutEventRegistrationRef registration;
	bool                         add_queue = false;
	{
		Common::LockGuard event_lock(event_state->mutex);
		const auto        existing =
		    std::find_if(queues.begin(), queues.end(),
		                 [eq](const auto& candidate) { return candidate->handle == eq; });
		if (existing != queues.end()) {
			registration = *existing;
		} else {
			registration = std::make_shared<VideoOutEventRegistration>(
			    VideoOutEventRegistration {.handle = eq, .state = event_state, .kind = kind});
			queues.push_back(registration);
			add_queue = true;
		}
	}
	event.filter.data  = registration.get();
	event.filter.owner = registration;
	const int result   = EventQueue::KernelAddEvent(eq, event);
	if (result != OK && add_queue) {
		Common::LockGuard event_lock(event_state->mutex);
		const auto        added = std::find(queues.begin(), queues.end(), registration);
		if (added != queues.end()) {
			queues.erase(added);
		}
	}
	return result == LibKernel::KERNEL_ERROR_EBADF ? VIDEO_OUT_ERROR_INVALID_EVENT_QUEUE : result;
}

static int DeleteVideoOutEvent(int handle, EventQueue::KernelEqueue eq, VideoOutEventKind kind) {
	auto* video_out = DriverState().Get(handle);
	if (video_out == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}
	Common::LockGuard lock(video_out->mutex);
	if (!video_out->opened) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}
	if (!EventQueue::KernelPinEqueue(eq)) {
		return VIDEO_OUT_ERROR_INVALID_EVENT_QUEUE;
	}
	const int result = EventQueue::KernelDeleteEvent(eq, VideoOutEventId(kind),
	                                                 EventQueue::KERNEL_EVFILT_VIDEO_OUT);
	if (result == LibKernel::KERNEL_ERROR_EBADF) {
		return VIDEO_OUT_ERROR_INVALID_EVENT_QUEUE;
	}
	return result == LibKernel::KERNEL_ERROR_ENOENT ? OK : result;
}

// A flip is due once flip_rate + 1 vblanks have passed since the last flip, so a late frame flips
// at the next vblank.
static bool IsFlipDueLocked(const VideoOutConfig& cfg) {
	const auto interval = static_cast<uint64_t>(cfg.flip_rate) + 1;

	return interval <= 1 || cfg.vblank_status.count - cfg.flip_vblank >= interval;
}

static bool IsValidBufferIndex(int index) {
	return index >= VIDEO_OUT_BUFFER_INDEX_BLACK && index < VIDEO_OUT_BUFFER_NUM_MAX;
}

static bool IsSpecialBufferIndex(int index) {
	return index == VIDEO_OUT_BUFFER_INDEX_BLANK || index == VIDEO_OUT_BUFFER_INDEX_BLACK;
}

static bool IsValidFlipMode(int mode) {
	return (mode >= VIDEO_OUT_FLIP_MODE_VSYNC && mode <= VIDEO_OUT_FLIP_MODE_VSYNC_MULTI) ||
	       mode == VIDEO_OUT_FLIP_MODE_SLAVE || mode == VIDEO_OUT_FLIP_MODE_MASTER;
}

// Set once the headset port shows eye images. The window then shows them instead of the main port,
// so the picture is visible without a headset.
static std::atomic<bool> g_headset_mirror {false};

static int ReserveFlipRequest(VideoOutDriver::Impl& driver, int handle, int index, int flip_mode,
                              int64_t flip_arg, FlipRequestSource source, uint64_t& request_id) {
	auto* video_out = driver.Get(handle);
	if (video_out == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}
	if (!IsValidFlipMode(flip_mode)) {
		return VIDEO_OUT_ERROR_INVALID_FLIP_MODE;
	}
	if (!IsValidBufferIndex(index)) {
		return VIDEO_OUT_ERROR_INVALID_INDEX;
	}

	Common::LatTrace::Log("flip", flip_arg);
	Common::LockGuard lock(video_out->mutex);
	if ((video_out->master != nullptr) != (flip_mode == VIDEO_OUT_FLIP_MODE_SLAVE) ||
	    (video_out->slave_count != 0) != (flip_mode == VIDEO_OUT_FLIP_MODE_MASTER)) {
		return VIDEO_OUT_ERROR_INVALID_FLIP_MODE;
	}
	// The headset port can flip before its reprojection buffers are registered; those show blank.
	if (!video_out->opened ||
	    (!IsSpecialBufferIndex(index) && !video_out->buffers[index].Occupied() &&
	     video_out->bus != VIDEO_OUT_BUS_TYPE_HMD2_MAIN)) {
		return VIDEO_OUT_ERROR_INVALID_INDEX;
	}
	if (!driver.GetFlipQueue().Reserve(*video_out, index, flip_arg, source, request_id)) {
		return VIDEO_OUT_ERROR_FLIP_QUEUE_FULL;
	}
	return OK;
}

Graphics::ImageInfo BufferAttributeGroup::ImageInfo(const VideoOutBuffer& buffer) const {
	const auto compression = Graphics::ClassifyVideoOutCompression(
	    category == VIDEO_OUT_BUFFER_ATTRIBUTE_CATEGORY_COMPRESSED, buffer.metadata_address,
	    attribute.dcc_control, attribute.dcc_cb_register_clear_color);
	if (attribute.reserved0 != 0 || attribute.aspect_ratio != 0 || attribute.width == 0 ||
	    attribute.height == 0 || attribute.width > 16384 || attribute.height > 16384 ||
	    attribute.pitch_in_pixel != 0 ||
	    (attribute.option & ~(VIDEO_OUT_BUFFER_ATTRIBUTE_OPTION_STRICT_COLORIMETRY |
	                          VIDEO_OUT_BUFFER_ATTRIBUTE_OPTION_ALPHA_PREMULTIPLIED)) != 0 ||
	    attribute.tiling_mode != 0 || attribute.pad0 != 0 || attribute.reserved1[0] != 0 ||
	    attribute.reserved1[1] != 0 || attribute.reserved1[2] != 0 || buffer.data_address == 0 ||
	    compression == Graphics::VideoOutCompression::Unsupported) {
		EXIT("unsupported or invalid video-out surface attributes: %ux%u, DCC control 0x%08x%s, "
		     "data 0x%" PRIx64 ", metadata 0x%" PRIx64 "\n",
		     static_cast<uint32_t>(attribute.width), static_cast<uint32_t>(attribute.height),
		     static_cast<uint32_t>(attribute.dcc_control),
		     compression == Graphics::VideoOutCompression::Unsupported ? " (not supported)" : "",
		     static_cast<uint64_t>(buffer.data_address),
		     static_cast<uint64_t>(buffer.metadata_address));
	}
	Graphics::VideoOutPixelFormatInfo pixel_format {};
	if (!Graphics::DecodeVideoOutPixelFormat(attribute.pixel_format, pixel_format)) {
		EXIT("unsupported video-out pixel format: 0x%016" PRIx64 "\n", attribute.pixel_format);
	}
	const auto tile_mode = Graphics::Prospero::TileMode::kRenderTarget;
	const auto pitch =
	    Graphics::TileGetTexturePitch(pixel_format.guest_format, attribute.width, tile_mode);
	Graphics::TileSizeAlign total {};
	Graphics::TileGetTextureTotalSize(pixel_format.guest_format, attribute.width, attribute.height,
	                                  1, 1, tile_mode, false, total);
	if (total.size == 0 || total.align != 65536 ||
	    (buffer.data_address & (total.align - 1u)) != 0) {
		EXIT("invalid video-out surface footprint or alignment\n");
	}
	Graphics::ImageInfo info {};
	info.data            = {buffer.data_address, total.size};
	info.pixel_format    = pixel_format.format;
	info.guest_format    = pixel_format.guest_format;
	info.type            = Graphics::Prospero::ImageType::kColor2D;
	info.extent          = {attribute.width, attribute.height, 1};
	info.resources       = {1, 1};
	info.pitch           = pitch;
	info.bytes_per_block = pixel_format.bytes_per_element;
	info.samples         = 1;
	info.tile_mode       = tile_mode;
	info.bgra16          = pixel_format.bgra16;
	info.mip_layout[0]   = {0, total.size, pitch, attribute.height};
	if (compression != Graphics::VideoOutCompression::Uncompressed) {
		Graphics::TileSizeAlign dcc_size {};
		if (!Graphics::TileGetDccSize(attribute.width, attribute.height, 1,
		                              pixel_format.bytes_per_element, 1, tile_mode, dcc_size)) {
			EXIT("invalid video-out DCC footprint\n");
		}
		info.metadata.range       = {buffer.metadata_address, dcc_size.size};
		info.metadata.kind        = Graphics::ImageMetadataKind::Dcc;
		info.metadata.compression = compression;
	}
	Graphics::ImageOps::Validate(info);
	if (!Graphics::IsSupportedVideoOutFormat(info)) {
		EXIT("unsupported normalized video-out format\n");
	}
	return info;
}

VideoOutDriver::VideoOutDriver(uint32_t width, uint32_t height, Graphics::Presenter& presenter)
    : m_impl(std::make_unique<Impl>(width, height, presenter)) {}

VideoOutDriver::~VideoOutDriver() = default;

VideoOutDriver::Impl& VideoOutDriver::State() noexcept {
	return *m_impl;
}

VideoOutDriver& VideoOutInit(uint32_t width, uint32_t height, Graphics::Presenter& presenter) {
	EXIT_IF(g_video_out_driver != nullptr);
	g_video_out_driver = std::make_unique<VideoOutDriver>(width, height, presenter);
	return *g_video_out_driver;
}

void VideoOutShutdown() {
	g_video_out_driver.reset();
}

VideoOutDriver::Impl::~Impl() {
	if (m_present_thread.joinable()) {
		m_present_thread.request_stop();
		m_present_thread.join();
	}
	for (int handle = 1; handle < VIDEO_OUT_NUM_MAX; handle++) {
		if (m_video_out_ctx[handle].master != nullptr) {
			(void)Close(handle);
		}
	}
	for (int handle = 1; handle < VIDEO_OUT_NUM_MAX; handle++) {
		(void)Close(handle);
	}
}

int VideoOutDriver::Impl::Open(int bus_type, int index) {
	const auto bus = std::find(VIDEO_OUT_BUSES.begin(), VIDEO_OUT_BUSES.end(), bus_type);
	if (bus == VIDEO_OUT_BUSES.end()) {
		return VIDEO_OUT_ERROR_INVALID_VALUE;
	}
	EXIT_NOT_IMPLEMENTED(index != 0);
	Common::LockGuard lock(m_mutex);

	const int handle = static_cast<int>(bus - VIDEO_OUT_BUSES.begin()) + 1;
	if (m_video_out_ctx[handle].opened) {
		return VIDEO_OUT_ERROR_RESOURCE_BUSY;
	}
	auto&             config = m_video_out_ctx[handle];
	Common::LockGuard config_lock(config.mutex);

	{
		Common::LockGuard event_lock(config.events->mutex);
		EXIT_IF(!config.events->flip.empty());
		EXIT_IF(!config.events->pre_vblank.empty());
		EXIT_IF(!config.events->vblank.empty());
		EXIT_IF(!config.events->output_mode.empty());
	}
	EXIT_IF(config.flip_rate != 0);
	for (const auto& buffer: config.buffers) {
		EXIT_IF(buffer.Occupied());
	}
	for (const auto& group: config.groups) {
		EXIT_IF(group.occupied);
	}

	config.opened = true;
	config.bus    = bus_type;
	if (++config.generation == 0) {
		EXIT("video-out port generation wrapped\n");
	}
	config.output_mode               = VIDEO_OUT_OUTPUT_MODE_DEFAULT;
	config.flip_status               = VideoOutFlipStatus();
	config.flip_status.flipArg       = -1;
	config.flip_status.currentBuffer = -1;
	config.pre_vblanks               = 0;
	config.flip_vblank               = 0;
	config.vblank_status             = VideoOutVblankStatus();

	return handle;
}

bool VideoOutDriver::Impl::Close(int handle) {
	Common::LockGuard lock(m_mutex);

	if (!IsOpenedLocked(handle)) {
		return false;
	}

	auto&               config = m_video_out_ctx[handle];
	VideoOutEventQueues flip_events;
	VideoOutEventQueues pre_vblank_events;
	VideoOutEventQueues vblank_events;
	VideoOutEventQueues output_mode_events;
	VideoOutConfig* master = nullptr;
	{
		Common::LockGuard config_lock(config.mutex);
		EXIT_IF(config.slave_count != 0);
		config.opened = false;
		if (++config.generation == 0) {
			EXIT("video-out port generation wrapped\n");
		}
		{
			Common::LockGuard event_lock(config.events->mutex);
			flip_events        = std::move(config.events->flip);
			pre_vblank_events  = std::move(config.events->pre_vblank);
			vblank_events      = std::move(config.events->vblank);
			output_mode_events = std::move(config.events->output_mode);
		}
		config.flip_rate   = 0;
		master             = config.master;
		config.master      = nullptr;

		for (auto& buffer: config.buffers) {
			buffer = VideoOutBuffer {};
		}
		for (auto& group: config.groups) {
			group = BufferAttributeGroup {};
		}
		config.vblank_cond.SignalAll();
	}
	if (master != nullptr) {
		Common::LockGuard master_lock(master->mutex);
		master->slave_count--;
	}
	m_flip_queue.Cancel(config);
	if (config.bus == VIDEO_OUT_BUS_TYPE_HMD2_MAIN) {
		g_headset_mirror = false;
	}
	m_presenter.ClearLayer(config.bus);
	DeleteVideoOutEvents(flip_events, VideoOutEventKind::Flip);
	DeleteVideoOutEvents(pre_vblank_events, VideoOutEventKind::PreVblankStart);
	DeleteVideoOutEvents(vblank_events, VideoOutEventKind::Vblank);
	DeleteVideoOutEvents(output_mode_events, VideoOutEventKind::OutputMode);
	return true;
}

VideoOutConfig* VideoOutDriver::Impl::Get(int handle) {
	Common::LockGuard lock(m_mutex);

	return IsOpenedLocked(handle) ? m_video_out_ctx + handle : nullptr;
}

int VideoOutDriver::Impl::SetFlipMaster(int slave_handle, int master_handle) {
	Common::LockGuard lock(m_mutex);
	if (!IsOpenedLocked(slave_handle) || !IsOpenedLocked(master_handle)) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}
	auto& slave  = m_video_out_ctx[slave_handle];
	auto& master = m_video_out_ctx[master_handle];
	if (&slave == &master) {
		return VIDEO_OUT_ERROR_UNSUPPORTED_OPERATION;
	}
	Common::LockGuard first_lock(m_video_out_ctx[std::min(slave_handle, master_handle)].mutex);
	Common::LockGuard second_lock(m_video_out_ctx[std::max(slave_handle, master_handle)].mutex);
	if (slave.master != nullptr || slave.slave_count != 0 || master.master != nullptr) {
		return VIDEO_OUT_ERROR_UNSUPPORTED_OPERATION;
	}
	if (slave.flip_status.flipPendingNum != 0 || master.flip_status.flipPendingNum != 0) {
		return VIDEO_OUT_ERROR_RESOURCE_BUSY;
	}
	slave.master = &master;
	master.slave_count++;
	return OK;
}

void VideoOutDriver::Impl::VblankBegin() {
	Common::LockGuard lock(m_mutex);

	for (int i = 1; i < VIDEO_OUT_NUM_MAX; i++) {
		auto& ctx = m_video_out_ctx[i];
		if (ctx.opened) {
			ctx.mutex.Lock();
			TriggerVideoOutEvents(ctx, VideoOutEventKind::PreVblankStart,
			                      reinterpret_cast<void*>(++ctx.pre_vblanks));
			ctx.mutex.Unlock();
		}
	}
}

void VideoOutDriver::Impl::VblankEnd() {
	Common::LockGuard lock(m_mutex);

	for (int i = 1; i < VIDEO_OUT_NUM_MAX; i++) {
		auto& ctx = m_video_out_ctx[i];
		if (ctx.opened) {
			ctx.mutex.Lock();
			ctx.vblank_status.count++;
			ctx.vblank_status.processTime        = LibKernel::KernelGetProcessTime();
			ctx.vblank_status.reserved           = LibKernel::KernelReadTsc();
			ctx.vblank_status.processTimeCounter = LibKernel::KernelGetProcessTimeCounter();

			TriggerVideoOutEvents(ctx, VideoOutEventKind::Vblank,
			                      reinterpret_cast<void*>(ctx.vblank_status.count));
			ctx.vblank_cond.SignalAll();
			ctx.mutex.Unlock();
		}
	}
}

// KYTY_PRESENT_ABS_VBLANK=1 (live switch, upstream default off): run the virtual vblank on an
// absolute QPC timeline (deadline = origin + index * frequency / refresh, fractional ticks kept). A
// vblank that is missed is skipped instead of repaid: the default timeline carries the overrun
// forward as negative wait, so an over-budget frame is followed by back-to-back vblanks that keep
// the average rate exact (what games pacing from vblank counts rely on) but bunch guest flips
// together. In PresentMode::Immediate the switch also presents ready flips between vblanks (polling
// every
// <= 500 us) instead of only at a vblank. The timeline restarts when the switch turns on or the
// refresh rate changes. Independent of KYTY_PRESENT_PORT_UNLOCKED, which only changes
// FlipQueue::Flip. nps5: default ON in this tree (=0 restores the 60 Hz grid). Measured on Astro
// (Kyty + KosmicKrisp, in-run A/B): on the grid a 47-57 ms frame alternates between 50 and 67 ms
// (stdev 6.4-9.7 ms, mean frame-to-frame change 7-14 ms) and a finished frame waits 7-10 ms for the
// tick; presented when ready: stdev 1.1-3.6, change 1.3-3.8 ms, same fps, 8-11 ms less submission
// -> present latency.
static Live::Switch g_present_abs_vblank("KYTY_PRESENT_ABS_VBLANK", Live::ParseDefaultOn);
// ASTROHYBRID_FPS_PACING (default on; =0 off): with a frame-rate limit, presents keep a fixed
// cadence (each due time is the previous due time plus the interval) instead of restarting the
// interval at every present, which let timer overshoots accumulate (30 FPS limit measured 29.76
// FPS, uneven gaps).
static Live::Switch g_frame_limit_pacing("ASTROHYBRID_FPS_PACING", Live::ParseDefaultOn);
// nps5 KYTY_FPS_LIMIT=<10..240> (live switch, default unset = ASTROHYBRID_FPS_LIMIT / none):
// frame-rate limit that can change while the game runs (KYTY_LIVE_FILE), for same-run pacing A/Bs
// and for a governor outside the present thread. Like ASTROHYBRID_FPS_LIMIT it implies the absolute
// vblank timeline in Immediate mode (flips presented when ready, spaced by the limit's interval,
// the guest's vblank events keep their own clock).
static Live::Switch g_live_frame_limit("KYTY_FPS_LIMIT", [](const char* value) -> int64_t {
	const auto limit = value != nullptr ? std::strtol(value, nullptr, 10) : 0;
	return limit >= 10 && limit <= 240 ? limit : 0;
});

// nps5 dispsync KYTY_FPS_LIMIT_MILLI=<10.0..240.0> (live, default unset): fractional present-side
// limit in fps ("37.5" = every 2nd tick of a fixed 75 Hz display, "25" = every 3rd). Replaces the
// integer KYTY_FPS_LIMIT interval in Flip (the rest of the logic sees the rounded integer limit).
// Value stored as milli-fps.
static Live::Switch g_live_limit_milli("KYTY_FPS_LIMIT_MILLI", [](const char* value) -> int64_t {
	if (value != nullptr && std::strcmp(value, "auto") == 0) {
		return -1; // autocap: cap picked from the display the window is on (autoCap.h)
	}
	const auto v = value != nullptr ? std::strtod(value, nullptr) : 0.0;
	return v >= 10.0 && v <= 240.0 ? static_cast<int64_t>(v * 1000.0 + 0.5) : 0;
});

// KYTY_FPS_LIMIT_MILLI=auto: the cap in milli-fps in force (0 = none), from
// AutoCap::State().cap_milli (maintained by AutoCapTick on the vblank thread); a numeric value is
// returned as is.
// KYTY_PACER=off|0|1|30|60 (live, default off; pacer.h): even present cadence. An explicit
// KYTY_FPS_LIMIT_MILLI (number or auto) wins over it.
static Live::Switch g_pacer("KYTY_PACER",
                            [](const char* v) -> int64_t { return Pacer::ParseSwitchValue(v); });
// Pacer target interval in QPC ticks (0 = unpaced), written by PacerTick.
static std::atomic<uint64_t> g_pacer_ticks {0};

static uint32_t LimitMilli() {
	const auto v = g_live_limit_milli.Get();
	// nps5 rayreview: one load (the check and the division used to load it twice: a 0 stored in
	// between, by PacerTick or any later writer, would divide by zero).
	if (const auto pace = g_pacer_ticks.load(std::memory_order_relaxed); v == 0 && pace != 0) {
		// the exact interval travels in g_pacer_ticks; this is the (rounded) fps for the limit key
		const auto f = Common::Timer::QueryPerformanceFrequency();
		return static_cast<uint32_t>(f * 1000ull / pace);
	}
	return v < 0 ? AutoCap::State().cap_milli.load(std::memory_order_relaxed)
	             : static_cast<uint32_t>(v);
}

static double AutoCapFloor() {
	const char*  v = std::getenv("KYTY_FPS_AUTOCAP_MIN");
	const double f = v != nullptr ? std::strtod(v, nullptr) : 0.0;
	return f >= 1.0 && f <= 240.0 ? f : AutoCap::kDefaultFloorFps;
}

// KYTY_FPS_AUTOCAP_MAX=<10..240> (default unset = none): KYTY_FPS_LIMIT_MILLI=auto never goes
// above it (autoCap.h; promotion mode too). A title's profile may set it (60).
static double AutoCapMax() {
	const char*  v = std::getenv("KYTY_FPS_AUTOCAP_MAX");
	const double f = v != nullptr ? std::strtod(v, nullptr) : 0.0;
	return f >= 10.0 && f <= 240.0 ? f : 0.0;
}

struct AutoCapRun {
	AutoCap::Controller    controller {AutoCapFloor(), AutoCapMax()};
	AutoCap::Estimator     estimator; // vblank thread only
	AutoCap::WorkEstimator work;
	AutoCap::PromoCap      promo; // KYTY_FPS_AUTOCAP=promotion, adaptive (ProMotion) screens
	bool                   promo_on = false;
	uint32_t               seen_seq = 0;
	bool                   active   = false;
};
static AutoCapRun g_autocap;

// Vblank thread, once per loop pass: applies a screen change published by the window thread, steps
// the controller and logs every cap change. enabled=false (a numeric limit or none) leaves
// cap_milli alone.
static void AutoCapTick(AutoCapRun& r, bool enabled) {
	if (!enabled) {
		r.active = false;
		return;
	}
	auto&      st  = AutoCap::State();
	const auto now = static_cast<double>(Common::Timer::QueryPerformanceCounter()) /
	                 static_cast<double>(Common::Timer::QueryPerformanceFrequency());
	const auto seq = st.seq.load();
	bool       log = false;
	if (!r.active || seq != r.seen_seq) {
		r.active   = true;
		r.seen_seq = seq;
		if (seq == 0) {
			return; // no screen published yet: no cap
		}
		const auto screen = AutoCap::Snapshot();
		r.controller.SetScreen(screen, now);
		r.estimator.Reset();
		r.work.Reset();
		r.promo_on = screen.adaptive && screen.refresh_hz >= 48.0 && AutoCap::PromotionEnabled();
		if (r.promo_on) r.promo.SetRefresh(screen.refresh_hz, now);
		log = true;
	} else if (seq != 0) {
		if (const auto cnt = g_autocap_work_count.exchange(0, std::memory_order_relaxed);
		    cnt != 0) {
			const auto ticks = g_autocap_work_ticks.exchange(0, std::memory_order_relaxed);
			const auto w     = static_cast<double>(ticks) / cnt /
			                   static_cast<double>(Common::Timer::QueryPerformanceFrequency());
			r.work.OnWork(w);
			if (r.promo_on) r.promo.OnWork(now, w);
		}
		if (r.promo_on) {
			r.promo.Tick(now);
			log = r.promo.Changed();
		} else {
			r.controller.Tick(now, r.estimator.Fps(), r.work.Fps());
			log = r.controller.Changed();
		}
	}
	double cap = r.promo_on ? r.promo.Cap() : r.controller.Cap();
	if (static const double ceiling = AutoCapMax(); r.promo_on && ceiling > 0.0 && (cap <= 0.0 || cap > ceiling)) {
		cap = ceiling;
	}
	const auto cap_milli = static_cast<uint32_t>(cap * 1000.0 + 0.5);
	st.cap_milli.store(cap_milli, std::memory_order_relaxed);
	if (log && r.promo_on) {
		const auto& s = r.controller.Current();
		std::fprintf(
		    stderr,
		    "[autocap] %.4g Hz -> %.4g (n=%d, p90 interval %.1f ms, p90 work %.1f ms, screen %s, "
		    "promotion)\n",
		    s.refresh_hz, cap_milli / 1000.0, r.promo.N(), r.promo.LastP90Interval() * 1000.0,
		    r.promo.LastP90Work() * 1000.0, s.name.c_str());
	} else if (log) {
		const auto& s = r.controller.Current();
		std::fprintf(stderr,
		             "[autocap] screen %s %.4g Hz %s -> %s %.4g fps (present %.1f fps, work %.1f "
		             "fps, floor %.4g)\n",
		             s.name.c_str(), s.refresh_hz, s.adaptive ? "adaptive" : "fixed",
		             cap_milli != 0 ? "cap" : "uncapped", cap_milli / 1000.0, r.estimator.Fps(),
		             r.work.Fps(), AutoCapFloor());
	}
}

// ---- KYTY_PACER (pacer.h): vblank thread only, except the atomics above
// --------------------------
struct PacerRun {
	Pacer::Controller ctl;
	Pacer::Stats      stats;
	int64_t           seen_value    = 0;
	uint64_t          ring_tail     = 0;
	uint32_t          seen_seq      = 0;
	double            due_s         = 0.0; // due time the next flip is held to (0 = none)
	double            last_logged_t = -1.0;
	void*             movie_fn      = nullptr;
	double            next_movie    = 0.0;
	bool              movie_tried   = false;
};
static PacerRun g_pacer_run;

static double PacerNowS() {
	return static_cast<double>(Common::Timer::QueryPerformanceCounter()) /
	       static_cast<double>(Common::Timer::QueryPerformanceFrequency());
}

static double PacerFloor() {
	const char*  v = std::getenv("KYTY_PACER_MIN");
	const double f = v != nullptr ? std::strtod(v, nullptr) : 0.0;
	return f >= 1.0 && f <= 240.0 ? f : Pacer::kDefaultFloorFps;
}

static const char* PacerModeName(const Pacer::Mode& m, char* buf, size_t n) {
	if (m.kind == Pacer::Kind::Auto) return "auto";
	if (m.kind == Pacer::Kind::Fixed) {
		std::snprintf(buf, n, "%g", m.fixed_fps);
		return buf;
	}
	return "off";
}

// Movie hint: nps5_host_movie_state() (bit 0 = a full-screen movie plays), exported by the recomp
// runtime's vp9 shim when present; a missing symbol means no hint.
static bool PacerMovieHint(PacerRun& r, double now) {
	if (r.movie_fn == nullptr) {
		if (now < r.next_movie) return false;
		r.next_movie = now + 2.0;
		r.movie_fn   = dlsym(RTLD_DEFAULT, "nps5_host_movie_state");
		if (r.movie_fn == nullptr) return false;
	}
	return (reinterpret_cast<uint64_t (*)()>(r.movie_fn)() & 1u) != 0;
}

static void PacerTick(PacerRun& r) {
	const int64_t value          = g_pacer.Get();
	const double  now            = PacerNowS();
	const bool    explicit_limit = g_live_limit_milli.Get() != 0;
	if (value != r.seen_value) {
		r.seen_value = value;
		r.ctl.SetMode(Pacer::ModeFromValue(value), now);
		r.stats.Take(now, 0.0);
		r.due_s     = 0.0;
		r.ring_tail = g_pacer_ring_head.load(std::memory_order_acquire);
	}
	g_pacer_on_flag.store(value != 0 && !explicit_limit, std::memory_order_relaxed);
	if (value == 0 || explicit_limit) {
		g_pacer_ticks.store(0, std::memory_order_relaxed);
		return;
	}
	const auto freq = static_cast<double>(Common::Timer::QueryPerformanceFrequency());
	const auto seq  = AutoCap::State().seq.load();
	if (seq != 0) {
		r.ctl.SetRefresh(Pacer::RefreshOf(AutoCap::Snapshot()), now);
	} else {
		r.ctl.SetRefresh(static_cast<double>(std::max(Config::GetVblankFrequency(), 1u)), now);
	}
	// cost samples
	const auto head = g_pacer_ring_head.load(std::memory_order_acquire);
	if (head - r.ring_tail > kPacerRing) r.ring_tail = head - kPacerRing;
	for (; r.ring_tail < head; r.ring_tail++) {
		const auto i = r.ring_tail % kPacerRing;
		r.ctl.OnCost(
		    static_cast<double>(g_pacer_ring_ready[i].load(std::memory_order_relaxed)) / freq,
		    static_cast<double>(g_pacer_ring_cost[i].load(std::memory_order_relaxed)) / freq);
	}
	r.ctl.SetMovie(PacerMovieHint(r, now));
	const double T = r.ctl.Tick(now);
	g_pacer_ticks.store(T > 0.0 ? static_cast<uint64_t>(T * freq + 0.5) : 0,
	                    std::memory_order_relaxed);
	char mb[16];
	if (r.ctl.Changed()) {
		std::fprintf(stderr, "[pacer] mode=%s target %.2f ms (%.2f fps) movie=%d\n",
		             PacerModeName(r.ctl.GetMode(), mb, sizeof mb), T * 1000.0,
		             T > 0.0 ? 1.0 / T : 0.0, r.ctl.Movie() ? 1 : 0);
	}
	if (r.stats.Due(now)) {
		const auto sm = r.stats.Take(now, T);
		const auto ln = Pacer::Stats::Format(sm, PacerModeName(r.ctl.GetMode(), mb, sizeof mb),
		                                     r.ctl.Movie(), r.ctl.Steps());
		std::fprintf(stderr, "%s\n", ln.c_str());
	}
}

// nps5 frame pacing at the SOURCE. A present-side limit alone (ASTROHYBRID_FPS_LIMIT /
// KYTY_FPS_LIMIT) gives an even cadence but the guest keeps producing until every queue is full:
// two finished frames wait in the flip queue (Astro world map: guest submission -> present 116 ms
// uncapped, 203 ms at a present-side 20 fps cap, 242 ms at 17). The gate below holds the guest
// thread that ended a frame (sceAgcSuspendPoint, GuestGpu::Done) so that the next frame starts just
// in time for its present slot.
//   KYTY_FRAME_START_SLACK_MS=<1..100> (live, default unset = off; acts with a frame-rate limit in
//   Immediate mode): frame
//     starts run on the limiter's interval, phase-locked to the presents: every limited flip
//     reports how long its frame waited finished (ready -> present; minus how late the flip was
//     when the frame missed its slot), and the next start moves by a fifth of (that - SLACK):
//     frames arrive SLACK ms before their slot instead of two intervals before it. SLACK is the
//     jitter reserve (guest build + GPU time variation); too small = missed slots, too large =
//     latency. A game that cannot hold the limit is never held (it arrives after its start time)
//     and behaves as without the gate.
//   KYTY_FRAME_START_LIMIT=<5..240> (live, default unset = off): free-running start cadence without
//   a present-side limit
//     (start(n+1) = start(n) + interval, late by up to a quarter interval keeps the cadence).
//     Lowest latency, but the present cadence inherits the guest's build-time jitter (world map at
//     15-17: stdev 5 ms): measurement arm.
// Waits sleep to ~1.5 ms before the deadline and yield for the rest (macOS sleeps overshoot by ~1
// ms under load).
static Live::Switch
    g_frame_start_slack_ms("KYTY_FRAME_START_SLACK_MS", [](const char* value) -> int64_t {
	    const auto slack = value != nullptr ? std::strtol(value, nullptr, 10) : 0;
	    return slack >= 1 && slack <= 100 ? slack : 0;
    });
static Live::Switch g_frame_start_limit("KYTY_FRAME_START_LIMIT", [](const char* value) -> int64_t {
	const auto limit = value != nullptr ? std::strtol(value, nullptr, 10) : 0;
	return limit >= 5 && limit <= 240 ? limit : 0;
});
// Written by the present thread (QPC ticks), read by the gate. interval 0 = no limit in force.
static std::atomic<uint64_t> g_pace_flip_ready {0}; // ready tick of the frame being flipped
static std::atomic<uint64_t> g_pace_interval {0};
static std::atomic<int64_t>  g_pace_error {
    0}; // ready -> present wait minus lateness, of the last limited flip
static std::atomic<uint64_t> g_pace_error_seq {0};

static void PaceWaitUntil(uint64_t deadline, uint64_t frequency) {
	const uint64_t spin = frequency * 3 / 2000; // 1.5 ms
	auto           now  = Common::Timer::QueryPerformanceCounter();
	if (now + spin < deadline) {
		const auto us = ((deadline - now - spin) * 1000000u) / frequency;
		Common::Thread::SleepMicro(static_cast<uint32_t>(std::min<uint64_t>(us, 500000)));
	}
	while (Common::Timer::QueryPerformanceCounter() < deadline) {
		std::this_thread::yield();
	}
}

void PaceFrameStart() {
	static const auto            frequency = Common::Timer::QueryPerformanceFrequency();
	static std::atomic<uint64_t> next_start {0};
	static std::atomic<uint64_t> seen_seq {0};
	const auto                   slack_ms = static_cast<int64_t>(g_frame_start_slack_ms.Get());
	const auto                   limit    = static_cast<uint64_t>(g_frame_start_limit.Get());
	uint64_t interval = slack_ms != 0 ? g_pace_interval.load(std::memory_order_relaxed) : 0;
	int64_t  adjust   = 0;
	if (interval != 0) {
		const auto seq = g_pace_error_seq.load(std::memory_order_relaxed);
		if (seen_seq.exchange(seq, std::memory_order_relaxed) != seq) {
			const int64_t target = slack_ms * static_cast<int64_t>(frequency) / 1000;
			adjust =
			    std::clamp((g_pace_error.load(std::memory_order_relaxed) - target) / 5,
			               -static_cast<int64_t>(interval / 4), static_cast<int64_t>(interval / 2));
		}
	} else if (limit != 0) {
		interval = frequency / limit;
	} else {
		next_start.store(0, std::memory_order_relaxed);
		return;
	}
	const uint64_t now = Common::Timer::QueryPerformanceCounter();
	uint64_t       due = next_start.load(std::memory_order_relaxed);
	if (due != 0) {
		due = static_cast<uint64_t>(static_cast<int64_t>(due) + adjust);
	}
	uint64_t start = now;
	if (due != 0 && now < due) {
		PaceWaitUntil(std::min(due, now + frequency / 2), frequency);
		start = due;
	} else if (due != 0 && now - due <= interval / 4) {
		start = due;
	}
	next_start.store(start + interval, std::memory_order_relaxed);
}

// KYTY_PRESENT_READY_FLIPS=1 (live switch, default off; usa-ratt/KytyPS5-GT7's FlipQueue::Flip):
// guest flips are presented as soon as their GPU work is done, between vblanks, whatever the host
// present mode (the absolute vblank timeline of KYTY_PRESENT_ABS_VBLANK keeps the guest's vblank
// events on their clock). A frame that needs 25 ms is then shown at 25 ms instead of at the second
// vblank (33.3 ms): GT7's title screen and races run at the GPU/CP rate rather than at 60/n fps.
// Less exact than the console, where a vsync flip waits for the vblank; for titles that pace by
// flip completion.
static Live::Switch g_present_ready_flips("KYTY_PRESENT_READY_FLIPS", Live::ParseDefaultOff);

namespace {

constexpr uint32_t                    FRAME_LIMIT_DISABLED = UINT32_MAX;
constexpr std::array<uint32_t, 10>    FRAME_LIMITS {30, 35, 40, 45, 50, 55, 60, 90, 120, 0};
constexpr std::array<const char*, 10> FRAME_LIMIT_LABELS {"30 FPS",  "35 FPS",  "40 FPS", "45 FPS",
                                                          "50 FPS",  "55 FPS",  "60 FPS", "90 FPS",
                                                          "120 FPS", "No limit"};

// ASTROHYBRID_FPS_LIMIT: one of the listed values, or any whole number of frames per second from 10
// to 240 (the launcher's frame-generation target divides the on-screen rate by the multiplier, e.g.
// 50 on screen with 2x = 25). Ctrl+F2 then cycles the listed values as before.
constexpr uint32_t    FRAME_LIMIT_CUSTOM = 1000;
std::atomic<uint32_t> g_custom_frame_limit {0};
char                  g_custom_frame_limit_label[16] {};

std::atomic<uint32_t>& FrameLimitChoice() {
	static std::atomic<uint32_t> choice {[] {
		const char* value = std::getenv("ASTROHYBRID_FPS_LIMIT");
		if (value != nullptr) {
			constexpr std::array<const char*, 10> options {"30", "35", "40", "45",  "50",
			                                               "55", "60", "90", "120", "unlimited"};
			for (uint32_t i = 0; i < options.size(); ++i) {
				if (std::strcmp(value, options[i]) == 0) {
					return i;
				}
			}
			char*      end    = nullptr;
			const auto custom = std::strtoul(value, &end, 10);
			if (end != value && *end == '\0' && custom >= 10 && custom <= 240) {
				g_custom_frame_limit.store(static_cast<uint32_t>(custom),
				                           std::memory_order_relaxed);
				std::snprintf(g_custom_frame_limit_label, sizeof(g_custom_frame_limit_label),
				              "%lu FPS", custom);
				return FRAME_LIMIT_CUSTOM;
			}
		}
		return FRAME_LIMIT_DISABLED;
	}()};
	return choice;
}

struct GameStep {
	double*   fps   = nullptr;
	float*    dt    = nullptr;
	uint64_t* us    = nullptr;
	bool      ready = false;
	bool      dead  = false;
	double    ema   = 0.0;
	double    scale = 1.0;
	uint64_t  last  = 0;
};

// ASTROHYBRID_GAME_SPEED=1 (default off): Astro Bot advances a fixed 1/FrameRate per frame from one
// global (eboot 0x8ff0040: f64 frame rate, f32 1/rate, u64 microseconds per frame; image
// +0x400000), so below 60 FPS the game runs in slow motion (30 FPS = half speed). With the switch
// on, every present writes the measured frame rate there; ASTROHYBRID_GAME_SPEED_PERCENT (25..150,
// default 100) scales the result (90 = 10% slower). Every present writes the measured frame rate
// there (the limit itself when the cadence holds it), clamped to 20..120.
// ASTROHYBRID_GAME_STEP_ADDR overrides the address; the block is checked first.
void UpdateGameStep(GameStep& step, uint64_t now, uint64_t frequency, uint32_t limit) {
	static const bool enabled = [] {
		const char* value = std::getenv("ASTROHYBRID_GAME_SPEED");
		return value != nullptr && std::strcmp(value, "1") == 0;
	}();
	if (!enabled || step.dead) {
		return;
	}
	if (!step.ready) {
		const char* custom = std::getenv("ASTROHYBRID_GAME_STEP_ADDR");
		const auto  addr   = custom != nullptr ? std::strtoull(custom, nullptr, 0) : 0x93F0040ull;
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		MEMORY_BASIC_INFORMATION info {};
		const bool               mapped =
		    VirtualQuery(reinterpret_cast<void*>(addr), &info, sizeof(info)) == sizeof(info) &&
		    info.State == MEM_COMMIT && (info.Protect & (PAGE_READWRITE | PAGE_WRITECOPY)) != 0;
#else
		const bool mapped =
		    false; // nps5: the host runtime owns the game's clock (NPS5_ASTRO_REALTIME)
#endif
		if (!mapped) {
			step.dead = true;
			std::printf("Game speed: no frame-rate block at 0x%llx, switch ignored\n",
			            static_cast<unsigned long long>(addr));
			return;
		}
		auto* fps = reinterpret_cast<double*>(addr);
		auto* dt  = reinterpret_cast<float*>(addr + 8);
		if (!(*fps >= 10.0 && *fps <= 240.0) || std::abs(*dt * *fps - 1.0) > 1e-3) {
			step.dead = true;
			std::printf("Game speed: 0x%llx does not hold a frame rate (%g, %g), switch ignored\n",
			            static_cast<unsigned long long>(addr), *fps, static_cast<double>(*dt));
			return;
		}
		step.fps   = fps;
		step.dt    = dt;
		step.us    = reinterpret_cast<uint64_t*>(addr + 16);
		step.ready = true;
		if (const char* speed = std::getenv("ASTROHYBRID_GAME_SPEED_PERCENT"); speed != nullptr) {
			step.scale = std::clamp(std::strtod(speed, nullptr), 25.0, 150.0) / 100.0;
		}
		std::printf("Game speed: frame-rate block at 0x%llx (game rate %g), real-time step on\n",
		            static_cast<unsigned long long>(addr), *fps);
	}
	if (step.last != 0 && now > step.last) {
		const double rate = static_cast<double>(frequency) / static_cast<double>(now - step.last);
		step.ema          = step.ema == 0.0 ? rate : step.ema + (rate - step.ema) * 0.03;
	}
	step.last = now;
	if (step.ema == 0.0) {
		return;
	}
	double rate = step.ema;
	if (limit != 0 && std::abs(rate - limit) <= limit * 0.06) {
		rate = limit;
	}
	rate = std::clamp(rate, 20.0, 120.0) / step.scale;
	if (std::abs(rate - *step.fps) < 0.75) {
		return;
	}
	*step.fps = rate;
	*step.dt  = static_cast<float>(1.0 / rate);
	*step.us  = static_cast<uint64_t>(1000000.0 / rate);
}

} // namespace

const char* FrameLimitLabel() {
	const auto choice = FrameLimitChoice().load(std::memory_order_relaxed);
	return choice == FRAME_LIMIT_DISABLED ? nullptr
	       : choice == FRAME_LIMIT_CUSTOM ? g_custom_frame_limit_label
	                                      : FRAME_LIMIT_LABELS[choice];
}

bool CycleFrameLimit() {
	auto&      setting = FrameLimitChoice();
	const auto choice  = setting.load(std::memory_order_relaxed);
	if (choice == FRAME_LIMIT_DISABLED) {
		return false;
	}
	setting.store(choice == FRAME_LIMIT_CUSTOM
	                  ? 0u
	                  : (choice + 1) % static_cast<uint32_t>(FRAME_LIMITS.size()),
	              std::memory_order_relaxed);
	return true;
}

void VideoOutDriver::Impl::PresentThread(std::stop_token token) {
	// A 120 Hz timer loop that blocks between vblanks; it presents and fires the flip events the
	// guest waits for. Its only spin is the last <= 50 us of a vblank wait (SleepMicro).
	// Named, so hang reports show which thread made the present submissions (it was '').
	Profiler::SetThreadName("VideoOut present");
	Common::RaiseServiceThreadPriority();
	// Steady-clock nanoseconds (upstream 159149c50 moved time keeping to std::chrono and dropped
	// Common::Timer::QueryPerformanceCounter); the arithmetic below is in these ticks.
	constexpr uint64_t frequency = 1000000000ull;
	const auto         now_ticks = [] { return Common::SteadyNs(); };

	const auto sleep_until = [&now_ticks](uint64_t deadline) {
		const auto current = now_ticks();
		if (current >= deadline) {
			return false;
		}
		const auto remaining_us = ((deadline - current) * 1000000u + frequency - 1) / frequency;
		Common::Thread::SleepMicro(static_cast<uint32_t>(
		    std::clamp<uint64_t>(remaining_us, 1, std::numeric_limits<uint32_t>::max())));
		return true;
	};

	// Default (relative) timeline.
	int64_t total_wait = 0;
	// Absolute timeline (KYTY_PRESENT_ABS_VBLANK).
	bool     abs_active  = false;
	uint64_t abs_origin  = 0;
	uint64_t abs_index   = 0;
	uint32_t abs_refresh = 0;
	uint32_t previous_limit = FRAME_LIMIT_DISABLED;
	uint64_t next_flip      = 0;

	GameStep   game_step;
	const auto flip = [&](uint32_t limit) {
		if (limit == 0) {
			const bool flipped = m_flip_queue.Flip();
			if (flipped) {
				if (g_pacer_on_flag.load(std::memory_order_relaxed)) {
					// KYTY_PACER on but not pacing (collecting the cost, or above the floor)
					const auto n = now_ticks();
					g_pacer_run.stats.OnFlip(static_cast<double>(n) /
					                             static_cast<double>(frequency),
					                         Pacer::FlipClass());
					g_pacer_last_present.store(n, std::memory_order_relaxed);
				}
				g_pace_interval.store(0, std::memory_order_relaxed);
				UpdateGameStep(game_step, now_ticks(), frequency, 0);
			}
			return flipped;
		}
		const auto now = now_ticks();
		if (now < next_flip || !m_flip_queue.Flip()) {
			return false;
		}
		// Carry small timer overshoots forward without accumulating them. After a late frame,
		// start a fresh interval so the next frame cannot arrive in a catch-up burst.
		const bool on_cadence =
		    g_frame_limit_pacing.On() && next_flip != 0 && now - next_flip <= frequency / 1000;
		const int64_t  late  = next_flip != 0 ? static_cast<int64_t>(now - next_flip)
		                                      : 0; // >= 0: now >= next_flip here
		const auto     milli = static_cast<uint64_t>(LimitMilli());
		const auto     pace_ticks     = g_pacer_ticks.load(std::memory_order_relaxed);
		const uint64_t interval_ticks = pace_ticks != 0 ? pace_ticks
		                                : milli != 0    ? frequency * 1000u / milli
		                                                : (frequency + limit - 1) / limit;
		if (pace_ticks != 0) {
			// KYTY_PACER: classify the flip against the due time it was held to
			const auto   ready = g_pace_flip_ready.load(std::memory_order_relaxed);
			const double fq    = static_cast<double>(frequency);
			const auto   cls =
			    Pacer::Classify(static_cast<double>(now) / fq, static_cast<double>(next_flip) / fq,
			                    ready != 0 && ready <= now ? static_cast<double>(ready) / fq : 0.0,
			                    static_cast<double>(pace_ticks) / fq);
			g_pacer_run.stats.OnFlip(static_cast<double>(now) / fq, cls);
			g_pacer_run.ctl.OnFlip(static_cast<double>(now) / fq, cls.missed, cls.hitch);
			g_pacer_last_present.store(now, std::memory_order_relaxed);
		}
		next_flip = (on_cadence ? next_flip : now) + interval_ticks;
		if (const auto ready = g_pace_flip_ready.load(std::memory_order_relaxed);
		    ready != 0 && ready <= now) {
			g_pace_error.store(static_cast<int64_t>(now - ready) - late, std::memory_order_relaxed);
			g_pace_error_seq.fetch_add(1, std::memory_order_relaxed);
		}
		g_pace_interval.store(interval_ticks, std::memory_order_relaxed);
		g_autocap.estimator.OnPresent(static_cast<double>(now) / static_cast<double>(frequency));
		if (g_autocap.promo_on)
			g_autocap.promo.OnPresent(static_cast<double>(now) / static_cast<double>(frequency));
		UpdateGameStep(game_step, now, frequency, limit);
		return true;
	};

	uint32_t placement_count = 0; // placement samples (common/cpuPlacement.h), every 8th vblank
	while (!token.stop_requested()) {
		if ((++placement_count & 7u) == 0u) {
			Common::SamplePlacement(Common::ThreadRole::Host);
		}
		AutoCapTick(g_autocap, g_live_limit_milli.Get() < 0);
		PacerTick(g_pacer_run);
		const auto live_milli = LimitMilli();
		const auto live_limit = live_milli != 0 ? (live_milli + 500) / 1000
		                                        : static_cast<uint32_t>(g_live_frame_limit.Get());
		// Key of the limit in force: the live value (>= 10) shifted clear of the choice indices.
		const auto choice = live_limit != 0 ? (live_limit << 16)
		                                    : FrameLimitChoice().load(std::memory_order_relaxed);
		if (choice != previous_limit) {
			previous_limit = choice;
			next_flip      = 0;
		}
		const bool limit_enabled = choice != FRAME_LIMIT_DISABLED;
		const auto limit         = live_limit != 0 ? live_limit
		                           : limit_enabled
		                               ? (choice == FRAME_LIMIT_CUSTOM
		                                      ? g_custom_frame_limit.load(std::memory_order_relaxed)
		                                      : FRAME_LIMITS[choice])
		                               : 0u;
		const bool ready_flips   = g_present_ready_flips.On();
		const bool absolute =
		    g_present_abs_vblank.On() || ready_flips ||
		    (limit_enabled && Config::GetPresentMode() == Config::PresentMode::Immediate);
		bool       behind      = false; // a vblank deadline was missed: may present a blank frame
		uint64_t   frame_begin = 0;
		uint64_t   period      = 1;
		if (absolute) {
			const auto refresh = std::max(Config::GetVblankFrequency(), 1u);
			const auto now     = now_ticks();
			if (!abs_active || refresh != abs_refresh) {
				abs_active  = true;
				abs_origin  = now;
				abs_index   = 0;
				abs_refresh = refresh;
			}
			const auto deadline_for = [origin = abs_origin, refresh](uint64_t index) {
				return origin + (frequency / refresh) * index +
				       ((frequency % refresh) * index) / refresh;
			};
			auto deadline = deadline_for(abs_index);
			if (now > deadline) {
				// Move to the next scheduled tick; never fire back-to-back vblanks to repay it.
				behind    = true;
				abs_index = std::max(abs_index, ((now - abs_origin) * refresh) / frequency);
				deadline  = deadline_for(abs_index);
				while (deadline < now) {
					deadline = deadline_for(++abs_index);
				}
			}
			if (ready_flips || Config::GetPresentMode() == Config::PresentMode::Immediate) {
				// Present each ready flip as it arrives; the guest's vblank events keep their clock.
				while (!token.stop_requested() && now_ticks() < deadline) {
					if (flip(limit)) {
						continue;
					}
					const auto current = now_ticks();
					if (current >= deadline) {
						break;
					}
					if (limit != 0 && current < next_flip) {
						// nps5: the flip's due time is met to within the scheduler's yield (the
						// plain sleep overshot by ~1 ms on macOS: every flip left the cadence and
						// the interval grew by it).
						if (next_flip <= deadline) {
							PaceWaitUntil(next_flip, frequency);
						} else {
							sleep_until(deadline);
						}
						continue;
					}
					const auto remaining_us =
					    ((deadline - current) * 1000000u + frequency - 1) / frequency;
					Common::Thread::SleepMicro(
					    static_cast<uint32_t>(std::clamp<uint64_t>(remaining_us, 1, 500)));
				}
			}
			while (!token.stop_requested() && sleep_until(deadline)) {
			}
			if (token.stop_requested()) {
				break;
			}
			abs_index++;
		} else {
			if (abs_active) {
				abs_active = false;
				total_wait = 0;
			}
			const auto sleep_begin = now_ticks();
			if (total_wait > 0) {
				const auto remaining_us =
				    (static_cast<uint64_t>(total_wait) * 1000000u + frequency - 1) / frequency;
				Common::Thread::SleepMicro(static_cast<uint32_t>(
				    std::clamp<uint64_t>(remaining_us, 1, std::numeric_limits<uint32_t>::max())));
			}
			if (token.stop_requested()) {
				break;
			}
			frame_begin = now_ticks();
			total_wait -= static_cast<int64_t>(frame_begin - sleep_begin);

			const auto refresh = std::max(Config::GetVblankFrequency(), 1u);
			period             = std::max(frequency / refresh, uint64_t {1});
			behind             = total_wait < 0;
		}

		VblankBegin();
		bool presented = flip(limit);
		if (!presented && !Libs::Graphics::LoadCard::Active() &&
		    m_presenter.NeedsSystemOverlayRefresh()) {
			if (!m_presenter.PresentLastFrame()) {
				m_presenter.Present(m_presenter.PrepareBlankFrame(width, height, true));
			}
			presented = true;
		}
		if (!presented && behind) {
			bool any_open = false;
			{
				Common::LockGuard lock(m_mutex);
				for (int handle = 1; handle < VIDEO_OUT_NUM_MAX; handle++) {
					any_open |= m_video_out_ctx[handle].opened;
				}
			}
			if (!any_open) {
				m_presenter.Present(m_presenter.PrepareBlankFrame(width, height, true));
			}
		}
		VblankEnd();

		if (!absolute) {
			const auto frame_end = now_ticks();
			total_wait +=
			    static_cast<int64_t>(period) - static_cast<int64_t>(frame_end - frame_begin);
			if (total_wait < 0) {
				Common::DebugCounters::Add(Common::DebugCounters::Counter::LateVblanks);
			}
		}
	}
}

bool FlipQueue::Reserve(VideoOutConfig& cfg, int index, int64_t flip_arg, FlipRequestSource source,
                        uint64_t& request_id) {
	Common::LockGuard lock(m_mutex);

	// A newer slave request replaces the one not yet captured by a master flip.
	if (cfg.master != nullptr) {
		for (auto* queue: {&m_requests, &m_cpu_requests}) {
			for (auto it = queue->begin(); it != queue->end();) {
				if (it->cfg != &cfg || it->group != 0) {
					++it;
					continue;
				}
				cfg.flip_status.flipPendingNum--;
				cfg.flip_status.gcQueueNum -= it->source == FlipRequestSource::GpuEop;
				if (it->state == RequestState::Ready) {
					m_presenter.Discard(*it->frame);
					it = queue->erase(it);
				} else {
					auto cancelled = it++;
					m_cancelled_requests.splice(m_cancelled_requests.end(), *queue, cancelled);
				}
			}
		}
		m_done_cond_var.SignalAll();
	}
	if (cfg.flip_status.flipPendingNum >= VIDEO_OUT_FLIP_QUEUE_CAPACITY) {
		Common::DebugCounters::Add(Common::DebugCounters::Counter::FlipsRejected);
		return false;
	}
	auto& pending = source == FlipRequestSource::GpuEop ? m_requests : m_cpu_requests;

	Request r {};
	r.id         = m_next_request_id++;
	r.group      = cfg.master == nullptr ? r.id : 0;
	r.cfg        = &cfg;
	r.master     = cfg.master;
	r.generation = cfg.generation;
	r.index      = index;
	r.flip_arg   = flip_arg;
	r.submit_ptc = LibKernel::KernelGetProcessTimeCounter();
	r.submit_tick = Common::Timer::QueryPerformanceCounter();
	r.source     = source;
	r.state      = RequestState::Reserved;
	Graphics::PassTrace::NoteFlip();
	FlightRec::NoteFlip(static_cast<uint64_t>(index), static_cast<uint64_t>(source),
	                    static_cast<uint64_t>(flip_arg));
	r.latency_frame = source == FlipRequestSource::GpuEop
	                      ? Graphics::LowLatency::OnGpuFlipReserved()
	                      : Graphics::LowLatency::TakeCpuFlipFrame();
	if (cfg.slave_count != 0) {
		for (auto* queue: {&m_requests, &m_cpu_requests}) {
			for (auto& slave: *queue) {
				if (slave.master == &cfg && slave.group == 0) {
					slave.group = r.id;
				}
			}
		}
	}

	pending.push_back(r);
	request_id = r.id;
	PaceLog::NoteReserve(r.id);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::FlipsRequested);

	cfg.flip_status.flipPendingNum++;
	cfg.flip_status.submitProcessTimeCounter = r.submit_ptc;
	if (source == FlipRequestSource::GpuEop) {
		cfg.flip_status.gcQueueNum++;
	}

	return true;
}

FlipQueue::~FlipQueue() {
	for (auto* queue: {&m_requests, &m_cpu_requests, &m_cancelled_requests}) {
		for (auto& request: *queue) {
			if (request.frame != nullptr) {
				m_presenter.Discard(*request.frame);
			}
		}
	}
}

void FlipQueue::Cancel(VideoOutConfig& cfg) {
	std::vector<Graphics::Presenter::Frame*> frames;
	m_mutex.Lock();
	while (std::any_of(m_requests.begin(), m_requests.end(), [&cfg](const auto& r) {
		return r.cfg == &cfg && r.state == RequestState::Presenting;
	})) {
		m_done_cond_var.Wait(&m_mutex);
	}
	for (auto* queue: {&m_requests, &m_cpu_requests}) {
		for (auto it = queue->begin(); it != queue->end();) {
			if (it->cfg != &cfg) {
				++it;
				continue;
			}
			if (it->state == RequestState::Reserved) {
				auto cancelled = it++;
				m_cancelled_requests.splice(m_cancelled_requests.end(), *queue, cancelled);
				continue;
			}
			if (it->frame != nullptr) {
				frames.push_back(it->frame);
			}
			it = queue->erase(it);
		}
	}
	m_done_cond_var.SignalAll();
	m_submit_slot_cond_var.SignalAll();
	m_mutex.Unlock();
	m_presenter.Renderer().NotifyGpuProgress();
	for (auto* frame: frames) {
		m_presenter.Discard(*frame);
	}
	Common::LockGuard lock(cfg.mutex);
	cfg.flip_status.flipPendingNum = 0;
	cfg.flip_status.gcQueueNum     = 0;
}

// KYTY_HOLD_SKIPPED_DRAWS (defined below).
static bool TakeFrameHold();

void FlipQueue::Prepare(uint64_t request_id, Graphics::CommandBuffer& buffer) {
	VideoOutConfig* cfg        = nullptr;
	uint64_t        generation = 0;
	int             index      = 0;
	{
		Common::LockGuard lock(m_mutex);
		auto request = std::find_if(m_requests.begin(), m_requests.end(),
		                            [request_id](const auto& r) { return r.id == request_id; });
		if (request == m_requests.end()) {
			auto pending = std::find_if(m_cpu_requests.begin(), m_cpu_requests.end(),
			                            [request_id](const auto& r) { return r.id == request_id; });
			if (pending == m_cpu_requests.end()) {
				return; // Cancelled before recording; Complete releases it.
			}
			request = m_requests.insert(m_requests.end(), *pending);
			m_cpu_requests.erase(pending);
		}
		cfg        = request->cfg;
		generation = request->generation;
		index      = request->index;
	}

	bool                special = IsSpecialBufferIndex(index);
	Graphics::ImageInfo source_info;
	bool                current = false;
	bool                premultiplied_alpha = false;
	bool                hdr                 = false;
	bool                headset             = false;
	{
		Common::LockGuard lock(cfg->mutex);
		current = cfg->generation == generation;
		headset = cfg->bus == VIDEO_OUT_BUS_TYPE_HMD2_MAIN;
		special = special || (headset && !cfg->buffers[index].Occupied());
		if (current && !special) {
			const auto& surface = cfg->buffers[index];
			if (!surface.Occupied()) {
				EXIT("cannot prepare flip from an unregistered surface, id=%" PRIu64
				     " index=%d\n",
				     request_id, index);
			}
			const auto& group   = cfg->groups[surface.group_index];
			source_info         = group.ImageInfo(surface);
			hdr                 = Graphics::IsHdrVideoOutPixelFormat(group.attribute.pixel_format);
			premultiplied_alpha = (group.attribute.option &
			                       VIDEO_OUT_BUFFER_ATTRIBUTE_OPTION_ALPHA_PREMULTIPLIED) != 0;
		}
	}
	if (!current) {
		Common::LockGuard lock(m_mutex);
		const auto        request =
		    std::find_if(m_requests.begin(), m_requests.end(),
		                 [request_id](const auto& r) { return r.id == request_id; });
		if (request != m_requests.end()) {
			m_cancelled_requests.splice(m_cancelled_requests.end(), m_requests, request);
		}
		return;
	}
	static std::atomic_flag warned = ATOMIC_FLAG_INIT;
	if (hdr && !m_presenter.IsHdrSupported() && !warned.test_and_set(std::memory_order_relaxed)) {
		Log::WriteToConsoleAndLog(
		    "HDR output is unavailable: the game's HDR10 (PQ) video-out frames are converted to "
		    "SDR "
		    "for display (KYTY_HDR_TO_SDR=0 shows the PQ pixels unchanged).\n");
	}
	Graphics::Presenter::Frame* frame = nullptr;
	// KYTY_HOLD_SKIPPED_DRAWS: a main-display frame that left out many draws while their
	// pipelines built is not shown.
	const bool hold = !special && cfg->bus == VIDEO_OUT_BUS_TYPE_MAIN && TakeFrameHold();
	if (special) {
		frame = &m_presenter.PrepareBlankFrame(m_width, m_height,
		                                       index == VIDEO_OUT_BUFFER_INDEX_BLACK, &buffer);
	} else {
		frame = &m_presenter.PrepareFrame(buffer, source_info, hdr, headset);
		if (headset) {
			g_headset_mirror = true;
		}
	}

	Common::LockGuard lock(m_mutex);
	auto prepared = std::find_if(m_requests.begin(), m_requests.end(),
	                             [request_id](const auto& r) { return r.id == request_id; });
	if (prepared == m_requests.end()) {
		prepared = std::find_if(m_cancelled_requests.begin(), m_cancelled_requests.end(),
		                        [request_id](const auto& r) { return r.id == request_id; });
	}
	prepared->frame               = frame;
	prepared->premultiplied_alpha = premultiplied_alpha;
	prepared->hold                = hold;
}

void FlipQueue::Complete(uint64_t request_id) {
	m_mutex.Lock();
	auto request = std::find_if(m_requests.begin(), m_requests.end(),
	                            [request_id](const auto& r) { return r.id == request_id; });
	if (request != m_requests.end()) {
		request->state = RequestState::Ready;
		request->ready_tick = Common::Timer::QueryPerformanceCounter();
		{
			const auto prev =
			    g_autocap_prev_ready.exchange(request->ready_tick, std::memory_order_relaxed);
			if (g_pacer_on_flag.load(std::memory_order_relaxed) && prev != 0) {
				// Cost = ready - (the later of the previous ready and the previous present, if that
				// one is before this ready): ready-to-ready when unpaced, without the hold when
				// paced.
				const auto lp    = g_pacer_last_present.load(std::memory_order_relaxed);
				const auto begin = (lp > prev && lp < request->ready_tick) ? lp : prev;
				if (request->ready_tick > begin) {
					const auto h = g_pacer_ring_head.load(std::memory_order_relaxed);
					g_pacer_ring_ready[h % kPacerRing].store(request->ready_tick,
					                                         std::memory_order_relaxed);
					g_pacer_ring_cost[h % kPacerRing].store(request->ready_tick - begin,
					                                        std::memory_order_relaxed);
					g_pacer_ring_head.store(h + 1, std::memory_order_release);
				}
			}
			const auto start = std::max(request->submit_tick, prev);
			if (request->ready_tick > start) {
				g_autocap_work_ticks.fetch_add(request->ready_tick - start,
				                               std::memory_order_relaxed);
				g_autocap_work_count.fetch_add(1, std::memory_order_relaxed);
			}
		}
		PaceLog::NoteReady(request_id);
		m_mutex.Unlock();
		return;
	}
	auto  cancelled = std::find_if(m_cancelled_requests.begin(), m_cancelled_requests.end(),
	                               [request_id](const auto& r) { return r.id == request_id; });
	auto* frame     = cancelled->frame;
	m_cancelled_requests.erase(cancelled);
	m_done_cond_var.SignalAll();
	m_mutex.Unlock();
	if (frame != nullptr) {
		m_presenter.Discard(*frame);
	}
}

void FlipQueue::WaitForSubmitSlot(VideoOutConfig& cfg) {
	Common::LockGuard lock(m_mutex);
	auto belongs_to_port = [&cfg](const auto& request) { return request.cfg == &cfg; };
	ServicedWait(m_submit_slot_cond_var, [&] {
		if (std::count_if(m_requests.begin(), m_requests.end(), belongs_to_port) +
		        std::count_if(m_cpu_requests.begin(), m_cpu_requests.end(), belongs_to_port) <
		    VIDEO_OUT_FLIP_QUEUE_CAPACITY) {
			return true;
		}
		if (m_requests.empty()) {
			EXIT("video-out queue is saturated by CPU flips queued behind the current EOP\n");
		}
		return false;
	});
}

// `before`: only requests older than this id count (KYTY_FLIP_WATERMARK; UINT64_MAX: all). The
// adaptation of superkeka/KytyPS5-bc250 894c3e4b: a wait evaluated after the title has already
// requested the next flip of the same buffer does not wait for that newer flip.
void FlipQueue::Wait(VideoOutConfig& cfg, int index, uint64_t before) {
	Common::LockGuard lock(m_mutex);

	auto has_request = [this, &cfg, index, before] {
		auto matches = [&cfg, index, before](const auto& r) {
			return r.cfg == &cfg && r.index == index && r.id < before;
		};
		return std::any_of(m_requests.begin(), m_requests.end(), matches) ||
		       std::any_of(m_cpu_requests.begin(), m_cpu_requests.end(), matches);
	};
	ServicedWait(m_done_cond_var, [&] { return !has_request(); });
}

bool FlipQueue::IsPending(VideoOutConfig& cfg, int index, uint64_t before) {
	Common::LockGuard lock(m_mutex);
	auto              matches = [&cfg, index, before](const auto& r) {
		return r.cfg == &cfg && r.index == index && r.id < before;
	};
	return std::any_of(m_requests.begin(), m_requests.end(), matches) ||
	       std::any_of(m_cpu_requests.begin(), m_cpu_requests.end(), matches);
}

// KYTY_PRESENT_PORT_UNLOCKED (live switch, default off): see FlipQueue::Flip. (Named apart from the swapchain's
// KYTY_PRESENT_UNLOCKED, which releases the renderer's lock while presenting.)
static Live::Switch g_present_unlocked("KYTY_PRESENT_PORT_UNLOCKED", Live::ParseDefaultOff);

// KYTY_HOLD_SKIPPED_DRAWS=<n> (live, default 0 = off; the GT7 fork's round 133, usa-ratt
// 65ed4150b, 100 there): at a flip of the main display, a frame that left out n draws or more
// while their pipelines built in the background (KYTY_PIPELINE_SKIP) is released unshown and the
// frame shown before stays: at most two in a row, then eight shown before the next. A burst of
// pipeline builds (a race start) otherwise shows a frame with most of the scene missing.
static Live::Switch
    g_hold_skipped_draws("KYTY_HOLD_SKIPPED_DRAWS", [](const char* value) -> int64_t {
	    return value != nullptr ? static_cast<int64_t>(std::strtoul(value, nullptr, 10)) : 0;
    });

// KYTY_HOLD_COMPILING=1 (live, default off; Sakura 45bc441ec via usa-ratt/KytyPS5-GT7): with
// KYTY_HOLD_SKIPPED_DRAWS, frames are held in a row (one shown between runs) for up to
// KYTY_HOLD_MAX_MS (live, default 5000) instead of two at most, so while a burst of pipelines
// builds in parallel the screen shows only complete frames; one frame is shown after the cap.
static Live::Switch g_hold_compiling("KYTY_HOLD_COMPILING", Live::ParseDefaultOff);
static Live::Switch g_hold_max_ms("KYTY_HOLD_MAX_MS", [](const char* value) -> int64_t {
	return value != nullptr ? static_cast<int64_t>(std::strtoul(value, nullptr, 10)) : 5000;
});

// The thread that prepares flips, after the frame's draws: whether this main-display frame is held.
static bool TakeFrameHold() {
	const bool                                   compiling  = g_hold_compiling.On();
	const uint32_t                               MaxInARow  = compiling ? UINT32_MAX : 2u;
	const uint32_t                               ShownAfter = compiling ? 1u : 8u;
	static uint32_t                              in_a_row   = 0;
	static uint32_t                              shown      = 8;
	static uint64_t                              held       = 0;
	static std::chrono::steady_clock::time_point held_since;
	Graphics::PassCensus::Frame(); // KYTY_TRACE_PASS_CENSUS
	const uint32_t skips = Graphics::g_frame_pipeline_skips.exchange(0, std::memory_order_relaxed);
	const auto     threshold = static_cast<uint64_t>(g_hold_skipped_draws.Get());
	const auto     now       = std::chrono::steady_clock::now();
	const bool     hold      = threshold != 0 && skips >= threshold && in_a_row < MaxInARow &&
	                           (in_a_row != 0 || shown >= ShownAfter) &&
	                           (!compiling || in_a_row == 0 ||
	                            now - held_since < std::chrono::milliseconds(g_hold_max_ms.Get()));
	if (hold) {
		if (in_a_row == 0) {
			held_since = now;
		}
		in_a_row++;
		shown = 0;
		held++;
		if (held <= 16 || (held & 63u) == 0) {
			LOGF("Frame hold: a frame that left out %u draws while their pipelines built is not "
			     "shown (%" PRIu64 " so far, KYTY_HOLD_SKIPPED_DRAWS=%" PRIu64 ")\n",
			     skips, held, threshold);
		}
	} else {
		in_a_row = 0;
		shown    = std::min(shown + 1u, 8u);
	}
	return hold;
}

bool FlipQueue::Flip() {
	KYTY_PROFILER_BLOCK("FlipQueue::Flip");

	const uint64_t pace_tick = PaceLog::Enabled() ? PaceLog::NowNs() : 0;
	m_mutex.Lock();
	const auto owner = std::find_if(m_requests.begin(), m_requests.end(),
	                               [](const auto& r) { return r.group == r.id; });
	if (owner == m_requests.end()) {
		m_mutex.Unlock();
		return false;
	}
	const uint64_t group = owner->id;
	if (std::any_of(m_cpu_requests.begin(), m_cpu_requests.end(),
	                [group](const auto& r) { return r.group == group; }) ||
	    std::any_of(m_requests.begin(), m_requests.end(), [group](const auto& r) {
		    return r.group == group && r.state != RequestState::Ready;
	    })) {
		m_mutex.Unlock();
		return false;
	}
	std::array<Request, VideoOutDriver::Impl::VIDEO_OUT_BUSES.size()> requests {};
	size_t count = 0;
	const bool limiter_on = Common::Limiter::Enabled();
	uint64_t   hold_ns    = 0;
	for (auto& request: m_requests) {
		if (request.group == group) {
			EXIT_IF(count == requests.size());
			request.state = RequestState::Presenting;
			requests[count++] = request;
			g_pace_flip_ready.store(request.ready_tick, std::memory_order_relaxed);
			if (limiter_on && request.ready_tick != 0) {
				// KYTY_LIMITER: how long the ready frame waited for the vblank grid / a frame
				// limit.
				const auto freq = Common::Timer::QueryPerformanceFrequency();
				const auto now  = Common::Timer::QueryPerformanceCounter();
				if (freq != 0 && now > request.ready_tick) {
					hold_ns = std::max(hold_ns, static_cast<uint64_t>(
					                                static_cast<double>(now - request.ready_tick) *
					                                1e9 / static_cast<double>(freq)));
				}
			}
		}
	}
	m_mutex.Unlock();
	if (hold_ns != 0) {
		Common::Limiter::NoteHold(hold_ns);
	}

	// Lock each port in bus order, then present and complete the whole group at one Vblank.
	// KYTY_PRESENT_PORT_UNLOCKED=1 (default off): present without the port locks (the frames belong to
	// the presenter, and a GPU flip of the command processor waits for a port lock while a present
	// can take milliseconds), then lock the ports again to complete the group. A port closed
	// meanwhile keeps its requests for Cancel, which waits for this flip.
	const bool present_unlocked = g_present_unlocked.Get() != 0;
	std::sort(requests.begin(), requests.begin() + count,
	          [](const auto& a, const auto& b) { return a.cfg->bus < b.cfg->bus; });
	const auto lock_ports = [&] {
		bool current = true;
		for (size_t i = 0; i < count; i++) {
			auto& r = requests[i];
			r.cfg->mutex.Lock();
			current &= r.cfg->generation == r.generation; // bumped on every open and close
		}
		return current;
	};
	bool due = lock_ports();
	uint64_t pace_cost = 0;
	std::array<Graphics::Presenter::Layer, VideoOutDriver::Impl::VIDEO_OUT_BUSES.size()> layers {};
	uint64_t pace_vblank = 0;
	size_t                      layer_count = 0;
	Graphics::Presenter::Frame* hidden      = nullptr; // The main port behind the headset image.
	for (size_t i = 0; i < count; i++) {
		auto& r = requests[i];
		if (r.id == group) {
			due &= IsFlipDueLocked(*r.cfg);
			pace_vblank = r.cfg->vblank_status.count;
		}
		if (r.cfg->bus == VIDEO_OUT_BUS_TYPE_MAIN &&
		    g_headset_mirror.load(std::memory_order_relaxed)) {
			hidden = r.frame;
		} else {
			const bool headset    = r.cfg->bus == VIDEO_OUT_BUS_TYPE_HMD2_MAIN;
			layers[layer_count++] = {r.frame, headset ? VIDEO_OUT_BUS_TYPE_MAIN : r.cfg->bus,
			                         r.premultiplied_alpha, r.hold};
		}
	}
	if (due) {
		if (requests[0].cfg->bus == 0) {
			Graphics::PerformanceOverlayRecordFlip(m_width, m_height);
		}
		if (present_unlocked) {
			for (size_t i = count; i != 0; i--) {
				requests[i - 1].cfg->mutex.Unlock();
			}
		}
		const uint64_t present_begin = pace_tick != 0 ? PaceLog::NowNs() : 0;
		if (hidden != nullptr) {
			m_presenter.Discard(*hidden);
		}
		if (layer_count != 0) {
			for (size_t i = 0; i < count; i++) {
				if (requests[i].cfg->bus == VIDEO_OUT_BUS_TYPE_MAIN) {
					Graphics::LowLatency::SetNextPresentFrame(requests[i].latency_frame);
				}
			}
			m_presenter.Present(std::span(layers.data(), layer_count));
		}
		pace_cost = pace_tick != 0 ? PaceLog::NowNs() - present_begin : 0;
		if (present_unlocked) {
			due = lock_ports();
		}
	}

	// The ports are still locked here (lock_ports above); upstream 937b3766e locks them only now.
	m_mutex.Lock();
	for (auto it = m_requests.begin(); it != m_requests.end();) {
		if (it->group != group) {
			++it;
			continue;
		}
		if (!due) {
			it++->state = RequestState::Ready;
			continue;
		}
		auto& r = *it;
		r.cfg->flip_vblank = r.cfg->vblank_status.count;
		r.cfg->flip_status.count++;
		r.cfg->flip_status.processTime              = LibKernel::KernelGetProcessTime();
		r.cfg->flip_status.processTimeCounter       = LibKernel::KernelGetProcessTimeCounter();
		r.cfg->flip_status.submitProcessTimeCounter = r.submit_ptc;
		r.cfg->flip_status.flipArg                  = r.flip_arg;
		r.cfg->flip_status.currentBuffer            = r.index;
		r.cfg->flip_status.flipPendingNum--;
		r.cfg->flip_status.gcQueueNum -= r.source == FlipRequestSource::GpuEop;
		TriggerVideoOutEvents(*r.cfg, VideoOutEventKind::Flip, reinterpret_cast<void*>(r.flip_arg));
		it = m_requests.erase(it);
	}
	m_done_cond_var.SignalAll();
	m_submit_slot_cond_var.SignalAll();
	m_mutex.Unlock();
	for (size_t i = count; i != 0; i--) {
		requests[i - 1].cfg->mutex.Unlock();
	}
	if (due) {
		// A guest queue may be suspended in WAIT_FLIP_DONE on this buffer.
		m_presenter.Renderer().NotifyGpuProgress();

		Graphics::RenderDocOnGuestFlip(m_presenter.Renderer());
		// KYTY_DRAW_PEEK (renderDraw.cpp): a frame and steady-clock marker per guest flip.
		static const bool draw_peek = [] {
			const auto* value = std::getenv("KYTY_DRAW_PEEK");
			return value != nullptr && value[0] != '\0' && value[0] != '0';
		}();
		if (draw_peek) [[unlikely]] {
			LOGF("DrawPeekFlip: frame=%d buffer=%d t=%llu\n",
			     m_presenter.Renderer().GetGpu().GetFrameNum(), requests[0].index,
			     static_cast<unsigned long long>(
			         std::chrono::duration_cast<std::chrono::nanoseconds>(
			             std::chrono::steady_clock::now().time_since_epoch())
			             .count()));
		}
		Controller::OnGuestFlip();
		// A completed guest flip (one per presented layer group), not the polling iterations of
		// FlipQueue::Flip. This is a CPU presentation marker; it does not measure GPU execution
		// time.
		if (tracy::ProfilerAvailable()) {
			FrameMarkNamed("Guest flip completed");
		}
		// KYTY_GPU_TIMING: fold command buffers completed since the previous flip into this flip's
		// GPU busy/idle totals before the aggregate snapshot below is published.
		Graphics::GpuOpProfiler::OnGuestFlip();
		Graphics::GpuTiming::OnGuestFlip();
		if (pace_tick != 0) {
			PaceLog::NotePresent(group, pace_vblank, pace_tick, pace_cost);
		}
		// With the hang trace: guest timestamp rewrites, timer-ring deltas and the DRS state.
		Graphics::EopTimestamps::OnGuestFlip();
		Profiler::PublishFrameWork();
		HangTrace::RecordFlip();
		Common::Limiter::NotePresented(); // KYTY_LIMITER present interval
		m_presenter.Renderer().GetTextureCache().AdvanceFrame();
		m_presenter.Renderer().GetBufferCache().AdvanceFrame();

		if (Config::GraphicsDebugDumpEnabled() &&
		    Config::GetPrintfDirection() != Config::LogDirection::Silent) {
			LOGF("Flip done: %d\n", requests[0].index);
		}
	}
	return due;
}

KYTY_SYSV_ABI int VideoOutSetFlipMaster(int slave_handle, int master_handle) {
	PRINT_NAME();
	return DriverState().SetFlipMaster(slave_handle, master_handle);
}

KYTY_SYSV_ABI void VideoOutAddBufferAttributeOption(VideoOutBufferAttribute2* attribute,
                                                   uint64_t option) {
	PRINT_NAME();
	EXIT_IF(attribute == nullptr);
	attribute->option |= option;
}

// nps5: KYTY_GUEST_WORDS (common/guestWords.h), once, before the title's renderer starts. A word must be on a mapped,
// writable guest page (vm_region), so a wrong address is refused, not a crash.
static void ApplyGuestWords() {
	static bool done = false;
	if (done) {
		return;
	}
	done = true;
	std::vector<GuestWords::Word> words;
	const char*                   text = std::getenv("KYTY_GUEST_WORDS");
	if (!GuestWords::Parse(text, words)) {
		if (text != nullptr && *text != '\0') {
			std::fprintf(stderr, "[guest-words] KYTY_GUEST_WORDS='%s': not <address>=<old>:<new>[,...]; nothing written\n", text);
		}
		return;
	}
	const auto lookup = [](uint64_t guest) -> uint32_t* {
		auto* host = Guest::Ptr<uint32_t>(guest);
#if defined(__APPLE__)
		mach_vm_address_t       at   = reinterpret_cast<mach_vm_address_t>(host);
		mach_vm_size_t          size = 0;
		vm_region_basic_info_data_64_t info {};
		mach_msg_type_number_t  count  = VM_REGION_BASIC_INFO_COUNT_64;
		mach_port_t             object = MACH_PORT_NULL;
		if (mach_vm_region(mach_task_self(), &at, &size, VM_REGION_BASIC_INFO_64, reinterpret_cast<vm_region_info_t>(&info), &count,
		                   &object) != KERN_SUCCESS ||
		    at > reinterpret_cast<mach_vm_address_t>(host) || (info.protection & (VM_PROT_READ | VM_PROT_WRITE)) != (VM_PROT_READ | VM_PROT_WRITE)) {
			return nullptr;
		}
#endif
		return host;
	};
	const auto r = GuestWords::Apply(words, lookup);
	if (r.refused) {
		std::fprintf(stderr,
		             "[guest-words] refused: guest 0x%" PRIx64 " holds %" PRIu32 " (0x%" PRIx32 "), not %" PRIu32 " or %" PRIu32
		             " (or is not writable); nothing written\n",
		             r.bad.address, r.bad_found, r.bad_found, r.bad.old_value, r.bad.new_value);
#if defined(__APPLE__)
		// KYTY_GUEST_WORDS_SCAN=1 (diagnosis): where the list's old words (in address order) are in the first 4 GiB of the
		// guest space, so a wrong address can be corrected.
		if (const char* scan = std::getenv("KYTY_GUEST_WORDS_SCAN"); scan != nullptr && scan[0] == '1') {
			std::vector<uint32_t> needle;
			for (const auto& w: words) needle.push_back(w.old_value);
			const auto* bytes = reinterpret_cast<const unsigned char*>(needle.data());
			const size_t n     = needle.size() * 4;
			int          hits  = 0;
			for (mach_vm_address_t at = Guest::Bias(); at < Guest::Bias() + (1ull << 32) && hits < 16;) {
				mach_vm_size_t                 size = 0;
				vm_region_basic_info_data_64_t info {};
				mach_msg_type_number_t         count  = VM_REGION_BASIC_INFO_COUNT_64;
				mach_port_t                    object = MACH_PORT_NULL;
				if (mach_vm_region(mach_task_self(), &at, &size, VM_REGION_BASIC_INFO_64, reinterpret_cast<vm_region_info_t>(&info),
				                   &count, &object) != KERN_SUCCESS) {
					break;
				}
				if ((info.protection & VM_PROT_READ) != 0 && size < (1ull << 31)) {
					const auto* lo = reinterpret_cast<const unsigned char*>(at);
					for (const unsigned char* p = lo; hits < 16;) {
						const auto* f = static_cast<const unsigned char*>(memmem(p, lo + size - p, bytes, n));
						if (f == nullptr) break;
						if ((reinterpret_cast<uintptr_t>(f) & 3u) == 0) {
							std::fprintf(stderr, "[guest-words] scan: the old words are at guest 0x%" PRIx64 "\n", Guest::Addr(f));
							hits++;
						}
						p = f + 1;
					}
				}
				at += size;
			}
			std::fprintf(stderr, "[guest-words] scan: %d place(s)\n", hits);
		}
#endif
	} else {
		std::fprintf(stderr, "[guest-words] %d word(s) written, %d already set (first guest 0x%" PRIx64 ": %" PRIu32 " -> %" PRIu32 ")\n",
		             r.written, r.already, words[0].address, words[0].old_value, words[0].new_value);
	}
}

KYTY_SYSV_ABI int VideoOutOpen(int user_id, int bus_type, int index, const void* param) {
	PRINT_NAME();
	ApplyGuestWords();

	EXIT_NOT_IMPLEMENTED(user_id != 255 && user_id != 0);
	LOGF("\t param = 0x%016" PRIx64 "\n", reinterpret_cast<uint64_t>(param));

	return DriverState().Open(bus_type, index);
}

KYTY_SYSV_ABI int VideoOutClose(int handle) {
	PRINT_NAME();

	return DriverState().Close(handle) ? OK : VIDEO_OUT_ERROR_INVALID_HANDLE;
}

KYTY_SYSV_ABI void VideoOutSetBufferAttribute2(VideoOutBufferAttribute2* attribute,
                                               uint64_t pixel_format, uint32_t tiling_mode,
                                               uint32_t width, uint32_t height, uint64_t option,
                                               uint32_t dcc_control,
                                               uint64_t dcc_cb_register_clear_color) {
	PRINT_NAME();

	EXIT_NOT_IMPLEMENTED(attribute == nullptr);

	LOGF("\t pixel_format                = %016" PRIx64 "\n"
	     "\t tiling_mode                 = %" PRIu32 "\n"
	     "\t width                       = %" PRIu32 "\n"
	     "\t height                      = %" PRIu32 "\n"
	     "\t option                      = %016" PRIx64 "\n"
	     "\t dcc_control                 = %08" PRIx32 "\n"
	     "\t dcc_cb_register_clear_color = %016" PRIx64 "\n",
	     pixel_format, tiling_mode, width, height, option, dcc_control,
	     dcc_cb_register_clear_color);

	if (std::getenv("KYTY_CLEAR_TRACE") != nullptr) { // nps5 diagnostic
		std::fprintf(stderr,
		             "VideoOutSetBufferAttribute2: format 0x%016" PRIx64
		             " tiling %u %ux%u option 0x%" PRIx64
		             " dcc_control 0x%08x dcc_clear_color 0x%016" PRIx64 "\n",
		             pixel_format, tiling_mode, width, height, option, dcc_control,
		             dcc_cb_register_clear_color);
	}
	memset(attribute, 0, sizeof(VideoOutBufferAttribute2));

	attribute->tiling_mode                 = tiling_mode;
	attribute->aspect_ratio                = 0;
	attribute->width                       = width;
	attribute->height                      = height;
	attribute->pitch_in_pixel              = 0;
	attribute->option                      = option;
	attribute->pixel_format                = pixel_format;
	attribute->dcc_cb_register_clear_color = dcc_cb_register_clear_color;
	attribute->dcc_control                 = dcc_control;
}

KYTY_SYSV_ABI int VideoOutSetFlipRate(int handle, int rate) {
	PRINT_NAME();

	LOGF("\trate = %d\n", rate);

	auto* ctx = DriverState().Get(handle);
	if (ctx == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}

	if (rate < 0 || rate > 2) {
		return VIDEO_OUT_ERROR_INVALID_VALUE;
	}

	Common::LockGuard lock(ctx->mutex);
	ctx->flip_rate = rate;

	return OK;
}

KYTY_SYSV_ABI int VideoOutDeleteFlipEvent(EventQueue::KernelEqueue eq, int handle) {
	PRINT_NAME();
	return DeleteVideoOutEvent(handle, eq, VideoOutEventKind::Flip);
}

KYTY_SYSV_ABI int VideoOutAddFlipEvent(EventQueue::KernelEqueue eq, int handle, void* udata) {
	PRINT_NAME();
	return RegisterVideoOutEvent(handle, eq, VideoOutEventKind::Flip, udata);
}

KYTY_SYSV_ABI int VideoOutDeleteVblankEvent(EventQueue::KernelEqueue eq, int handle) {
	PRINT_NAME();
	return DeleteVideoOutEvent(handle, eq, VideoOutEventKind::Vblank);
}

KYTY_SYSV_ABI int VideoOutDeletePreVblankStartEvent(EventQueue::KernelEqueue eq, int handle) {
	PRINT_NAME();
	return DeleteVideoOutEvent(handle, eq, VideoOutEventKind::PreVblankStart);
}

KYTY_SYSV_ABI int VideoOutAddVblankEvent(LibKernel::EventQueue::KernelEqueue eq, int handle,
                                         void* udata) {
	PRINT_NAME();
	return RegisterVideoOutEvent(handle, eq, VideoOutEventKind::Vblank, udata);
}

KYTY_SYSV_ABI int VideoOutAddPreVblankStartEvent(LibKernel::EventQueue::KernelEqueue eq, int handle,
                                                 void* udata) {
	PRINT_NAME();
	return RegisterVideoOutEvent(handle, eq, VideoOutEventKind::PreVblankStart, udata);
}

KYTY_SYSV_ABI int VideoOutAddOutputModeEvent(LibKernel::EventQueue::KernelEqueue eq, int handle,
                                             void* udata) {
	PRINT_NAME();
	return RegisterVideoOutEvent(handle, eq, VideoOutEventKind::OutputMode, udata);
}

KYTY_SYSV_ABI int VideoOutRegisterBuffers2(int handle, int set_index, int buffer_index_start,
                                           const VideoOutBuffers* buffers, int buffer_num,
                                           const VideoOutBufferAttribute2* attribute, int category,
                                           void* option) {
	PRINT_NAME();

	auto* ctx = DriverState().Get(handle);
	if (ctx == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}

	if (buffers == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_ADDRESS;
	}

	if (attribute == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_OPTION;
	}

	if (set_index < 0 || set_index >= VIDEO_OUT_BUFFER_ATTRIBUTE_NUM_MAX ||
	    buffer_index_start < 0 || buffer_index_start >= VIDEO_OUT_BUFFER_NUM_MAX ||
	    buffer_num < 1 || buffer_num > VIDEO_OUT_BUFFER_NUM_MAX ||
	    buffer_index_start + buffer_num > VIDEO_OUT_BUFFER_NUM_MAX) {
		return VIDEO_OUT_ERROR_INVALID_VALUE;
	}

	LOGF("\t start_index    = %d\n"
	     "\t buffer_num     = %d\n"
	     "\t set_index      = %d\n"
	     "\t pixel_format   = 0x%016" PRIx64 "\n"
	     "\t tiling_mode    = %" PRIu32 "\n"
	     "\t aspect_ratio   = %" PRIu32 "\n"
	     "\t width          = %" PRIu32 "\n"
	     "\t height         = %" PRIu32 "\n"
	     "\t pitch_in_pixel = %" PRIu32 "\n"
	     "\t option         = %" PRIu64 "\n"
	     "\t category       = %d\n",
	     buffer_index_start, buffer_num, set_index, attribute->pixel_format, attribute->tiling_mode,
	     attribute->aspect_ratio, attribute->width, attribute->height, attribute->pitch_in_pixel,
	     attribute->option, category);

	if (option != nullptr) {
		return VIDEO_OUT_ERROR_INVALID_OPTION;
	}
	// The headset port takes reprojection buffers with a zeroed attribute. Each names its eye
	// texture, which is registered and flipped like a regular surface.
	const bool headset = ctx->bus == VIDEO_OUT_BUS_TYPE_HMD2_MAIN;
	if (headset != (category == VIDEO_OUT_BUFFER_ATTRIBUTE_CATEGORY_HMD2)) {
		return VIDEO_OUT_ERROR_INVALID_CATEGORY;
	}
	VideoOutBufferAttribute2                              headset_attribute {};
	std::array<VideoOutBuffers, VIDEO_OUT_BUFFER_NUM_MAX> headset_buffers {};
	if (headset) {
		for (int i = 0; i < buffer_num; i++) {
			Hmd2::ReprojectionSurface surface {};
			if (buffers[i].metadata != nullptr ||
			    !Hmd2::GetReprojectionSurface(buffers[i].data, surface) ||
			    (i != 0 && (surface.width != headset_attribute.width ||
			                surface.height != headset_attribute.height ||
			                surface.pixel_format != headset_attribute.pixel_format))) {
				return VIDEO_OUT_ERROR_INVALID_VALUE;
			}
			headset_attribute.pixel_format = surface.pixel_format;
			headset_attribute.width        = surface.width;
			headset_attribute.height       = surface.height;
			headset_buffers[i].data        = reinterpret_cast<const void*>(surface.address);
		}
		attribute = &headset_attribute;
		buffers   = headset_buffers.data();
		category  = VIDEO_OUT_BUFFER_ATTRIBUTE_CATEGORY_UNCOMPRESSED;
	}
	if (category != VIDEO_OUT_BUFFER_ATTRIBUTE_CATEGORY_UNCOMPRESSED &&
	    category != VIDEO_OUT_BUFFER_ATTRIBUTE_CATEGORY_COMPRESSED) {
		return VIDEO_OUT_ERROR_INVALID_CATEGORY;
	}

	BufferAttributeGroup group {
	    .attribute = *attribute,
	    .category  = category,
	    .occupied  = true,
	};
	std::vector<VideoOutBuffer> registrations;
	registrations.reserve(static_cast<size_t>(buffer_num));

	for (int i = 0; i < buffer_num; i++) {
		LOGF("\t buffers[%d]: data=%p metadata=%p\n", i, buffers[i].data, buffers[i].metadata);
		if (buffers[i].reserved[0] != nullptr || buffers[i].reserved[1] != nullptr) {
			LOGF("\t buffers[%d]: ignoring reserved fields {%p, %p}\n", i, buffers[i].reserved[0],
			     buffers[i].reserved[1]);
		}
		const auto data_address     = reinterpret_cast<uint64_t>(buffers[i].data);
		const auto metadata_address = reinterpret_cast<uint64_t>(buffers[i].metadata);
		registrations.push_back({
		    .group_index      = set_index,
		    .data_address     = data_address,
		    .metadata_address = metadata_address,
		});
		(void)group.ImageInfo(registrations.back());
	}

	Common::LockGuard lock(ctx->mutex);
	if (!ctx->opened) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}
	if (ctx->groups[set_index].occupied) {
		return VIDEO_OUT_ERROR_INVALID_INDEX;
	}
	for (int i = 0; i < buffer_num; i++) {
		if (ctx->buffers[buffer_index_start + i].Occupied()) {
			return VIDEO_OUT_ERROR_SLOT_OCCUPIED;
		}
	}

	ctx->groups[set_index] = group;
	for (int i = 0; i < buffer_num; i++) {
		ctx->buffers[buffer_index_start + i] = registrations[static_cast<size_t>(i)];
		const auto& buffer                   = registrations[static_cast<size_t>(i)];
		LOGF("\tbuffers[%d] = %016" PRIx64 " metadata = %016" PRIx64 " dcc = %08" PRIx32 "\n",
		     buffer_index_start + i, buffer.data_address, buffer.metadata_address,
		     attribute->dcc_control);
		if (std::getenv("KYTY_CLEAR_TRACE") != nullptr) { // nps5 diagnostic
			std::fprintf(stderr,
			             "VideoOutRegisterBuffers2: buffers[%d] = 0x%" PRIx64
			             " metadata = 0x%" PRIx64 "\n",
			             buffer_index_start + i, buffer.data_address, buffer.metadata_address);
		}
	}

	return OK;
}

KYTY_SYSV_ABI int VideoOutSubmitChangeBufferAttribute2(int handle, int set_index,
                                                       const VideoOutBufferAttribute2* attribute,
                                                       void*                           option) {
	PRINT_NAME();

	auto* ctx = DriverState().Get(handle);
	if (ctx == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}

	if (attribute == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_OPTION;
	}
	if (set_index < 0 || set_index >= VIDEO_OUT_BUFFER_ATTRIBUTE_NUM_MAX) {
		return VIDEO_OUT_ERROR_INVALID_INDEX;
	}

	if (option != nullptr) {
		return VIDEO_OUT_ERROR_INVALID_OPTION;
	}

	Common::LockGuard lock(ctx->mutex);
	const auto&       current = ctx->groups[set_index];
	if (!ctx->opened || !current.occupied) {
		return VIDEO_OUT_ERROR_INVALID_INDEX;
	}

	BufferAttributeGroup replacement {
	    .attribute = *attribute,
	    .category  = current.category,
	    .occupied  = true,
	};
	for (const auto& buffer: ctx->buffers) {
		if (buffer.group_index == set_index) {
			(void)replacement.ImageInfo(buffer);
		}
	}
	ctx->groups[set_index] = replacement;

	return OK;
}

KYTY_SYSV_ABI int VideoOutUnregisterBuffers(int handle, int set_index) {
	PRINT_NAME();

	auto* ctx = DriverState().Get(handle);
	if (ctx == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}
	if (set_index < 0 || set_index >= VIDEO_OUT_BUFFER_ATTRIBUTE_NUM_MAX) {
		return VIDEO_OUT_ERROR_INVALID_INDEX;
	}

	Common::LockGuard lock(ctx->mutex);
	if (!ctx->opened) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}
	if (!ctx->groups[set_index].occupied) {
		return VIDEO_OUT_ERROR_INVALID_INDEX;
	}
	ctx->groups[set_index] = BufferAttributeGroup {};
	for (auto& buffer: ctx->buffers) {
		if (buffer.group_index == set_index) {
			buffer = VideoOutBuffer {};
		}
	}

	return OK;
}

KYTY_SYSV_ABI int VideoOutSubmitFlip(int handle, int index, int flip_mode, int64_t flip_arg) {
	HleWait::Scope hle_wait_scope(HleWait::FlipSubmit); // wholecp measurement (KYTY_HLE_WAIT_STATS)
	PRINT_NAME();

	auto&      driver        = DriverState();
	uint64_t   request_id    = 0;
	const auto latency_frame = Graphics::LowLatency::BeginCpuFlip();
	const int  result        = ReserveFlipRequest(driver, handle, index, flip_mode, flip_arg,
	                                              FlipRequestSource::Cpu, request_id);
	if (result == VIDEO_OUT_ERROR_INVALID_FLIP_MODE) {
		LOGF("\t unsupported flip_mode = %d\n", flip_mode);
	}
	if (result != OK) {
		return result;
	}
	driver.Renderer().GetGpu().SubmitFlipPreparation(request_id);
	Graphics::LowLatency::EndCpuFlip(latency_frame);

	return OK;
}

int VideoOutDriver::SubmitFlipFromGpu(Graphics::CommandBuffer& buffer, int handle, int index,
                                      int flip_mode, int64_t flip_arg, uint64_t& request_id) {
	EXIT_IF(buffer.IsInvalid());

	const int result = ReserveFlipRequest(*m_impl, handle, index, flip_mode, flip_arg,
	                                      FlipRequestSource::GpuEop, request_id);
	if (result != OK) {
		return result;
	}
	m_impl->GetFlipQueue().Prepare(request_id, buffer);

	return OK;
}

void VideoOutDriver::PrepareFlip(uint64_t request_id, Graphics::CommandBuffer& buffer) {
	m_impl->GetFlipQueue().Prepare(request_id, buffer);
}

void VideoOutDriver::CompleteFlip(uint64_t request_id) {
	m_impl->GetFlipQueue().Complete(request_id);
}

void VideoOutDriver::SetFlipWaitService(void (*service)(void*), void* user) {
	auto& queue = m_impl->GetFlipQueue();
	queue.m_wait_service_user.store(user, std::memory_order_release);
	queue.m_wait_service.store(service, std::memory_order_release);
}

void VideoOutDriver::WaitForSubmitSlot(int handle) {
	auto* cfg = m_impl->Get(handle);
	EXIT_IF(cfg == nullptr);
	m_impl->GetFlipQueue().WaitForSubmitSlot(*cfg);
}

bool VideoOutDriver::IsFlipPending(int handle, int index, uint64_t before) {
	auto* ctx = m_impl->Get(handle);
	EXIT_IF(ctx == nullptr);

	EXIT_NOT_IMPLEMENTED(!IsValidBufferIndex(index));
	return m_impl->GetFlipQueue().IsPending(*ctx, index, before);
}

void VideoOutDriver::WaitFlipDone(int handle, int index, uint64_t before) {
	auto* ctx = m_impl->Get(handle);
	EXIT_IF(ctx == nullptr);

	EXIT_NOT_IMPLEMENTED(!IsValidBufferIndex(index));
	m_impl->GetFlipQueue().Wait(*ctx, index, before);
}

uint64_t VideoOutDriver::NextFlipRequestId() {
	return m_impl->GetFlipQueue().NextRequestId();
}

KYTY_SYSV_ABI int VideoOutGetFlipStatus(int handle, VideoOutFlipStatus* status) {
	PRINT_NAME();

	if (status == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_ADDRESS;
	}

	auto* ctx = DriverState().Get(handle);
	if (ctx == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}

	ctx->mutex.Lock();
	*status = ctx->flip_status;
	ctx->mutex.Unlock();

	LOGF("\t count = %" PRIu64 "\n"
	     "\t processTime = %" PRIu64 "\n"
	     "\t processTimeCounter = %" PRIu64 "\n"
	     "\t submitProcessTimeCounter = %" PRIu64 "\n"
	     "\t flipArg = %" PRId64 "\n"
	     "\t gcQueueNum = %d\n"
	     "\t flipPendingNum = %d\n"
	     "\t currentBuffer = %d\n",
	     status->count, status->processTime, status->processTimeCounter,
	     status->submitProcessTimeCounter, status->flipArg, status->gcQueueNum,
	     status->flipPendingNum, status->currentBuffer);

	return OK;
}

KYTY_SYSV_ABI int VideoOutIsFlipPending(int handle) {
	PRINT_NAME();

	auto* ctx = DriverState().Get(handle);
	if (ctx == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}

	ctx->mutex.Lock();
	const int pending = ctx->flip_status.flipPendingNum;
	ctx->mutex.Unlock();

	if (Config::GraphicsDebugDumpEnabled()) {
		LOGF("\t flipPendingNum = %d\n", pending);
	}

	return pending;
}

KYTY_SYSV_ABI int VideoOutGetVblankStatus(int handle, VideoOutVblankStatus* status) {
	PRINT_NAME();

	if (status == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_ADDRESS;
	}

	auto* ctx = DriverState().Get(handle);
	if (ctx == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}

	ctx->mutex.Lock();
	*status = ctx->vblank_status;
	ctx->mutex.Unlock();

	LOGF("\t count = %" PRIu64 "\n"
	     "\t processTime = %" PRIu64 "\n"
	     "\t processTimeCounter = %" PRIu64 "\n",
	     status->count, status->processTime, status->processTimeCounter);

	return OK;
}

KYTY_SYSV_ABI int VideoOutGetEventId(const EventQueue::KernelEvent* ev) {
	PRINT_NAME();

	if (ev == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_ADDRESS;
	}

	if (ev->filter != EventQueue::KERNEL_EVFILT_VIDEO_OUT) {
		return VIDEO_OUT_ERROR_INVALID_EVENT;
	}

	switch (ev->ident) {
		case VIDEO_OUT_EVENT_FLIP:
		case VIDEO_OUT_EVENT_VBLANK:
		case VIDEO_OUT_EVENT_PRE_VBLANK_START:
		case VIDEO_OUT_EVENT_SET_MODE: return static_cast<int>(ev->ident);
		default: return VIDEO_OUT_ERROR_INVALID_EVENT;
	}
}

KYTY_SYSV_ABI int VideoOutGetEventData(const EventQueue::KernelEvent* ev, int64_t* data) {
	PRINT_NAME();

	if (ev == nullptr || data == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_ADDRESS;
	}

	if (ev->filter != EventQueue::KERNEL_EVFILT_VIDEO_OUT) {
		return VIDEO_OUT_ERROR_INVALID_EVENT;
	}

	uint64_t event_data = static_cast<uint64_t>(ev->data) >> 16u;
	if (ev->ident == VIDEO_OUT_EVENT_FLIP &&
	    (static_cast<uint64_t>(ev->data) & 0x8000000000000000ULL) != 0) {
		event_data |= 0xffff000000000000ULL;
	}

	*data = static_cast<int64_t>(event_data);

	return OK;
}

KYTY_SYSV_ABI int VideoOutGetEventCount(const EventQueue::KernelEvent* ev) {
	PRINT_NAME();

	if (ev == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_ADDRESS;
	}

	if (ev->filter != EventQueue::KERNEL_EVFILT_VIDEO_OUT) {
		return VIDEO_OUT_ERROR_INVALID_EVENT;
	}

	return static_cast<int>((static_cast<uint64_t>(ev->data) >> 12u) & 0xfu);
}

KYTY_SYSV_ABI int VideoOutWaitVblank(int handle) {
	PRINT_NAME();

	auto* ctx = DriverState().Get(handle);
	if (ctx == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}

	Common::LockGuard lock(ctx->mutex);
	const auto        count = ctx->vblank_status.count;
	while (ctx->opened && ctx->vblank_status.count == count) {
		ctx->vblank_cond.Wait(&ctx->mutex);
	}

	return OK;
}

KYTY_SYSV_ABI int VideoOutGetOutputStatus(int handle, VideoOutOutputStatus* status) {
	PRINT_NAME();

	if (status == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_ADDRESS;
	}

	auto& driver = DriverState();
	auto* ctx    = driver.Get(handle);
	if (ctx == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}

	int32_t attribute3 = 0;
	Loader::SystemContentParamSfoGetInt("ATTRIBUTE3", &attribute3);
	int32_t attribute = 0;
	const bool hdr_allowed = !Loader::SystemContentParamSfoGetInt("ATTRIBUTE", &attribute) ||
	                         (attribute & 0x20000000) != 0;
	ctx->mutex.Lock();
	// Primary output reports 4K unless param.json Video-out Info enables resolution detection.
	status->resolution =
	    ((attribute3 & 4) != 0 && driver.width < 3840 && driver.height < 2160 ? 1u : 2u);
	status->dynamicRange = hdr_allowed && driver.IsHdrSupported() ? 2u : 1u;
	status->refreshRate =
	    (ctx->output_mode == VIDEO_OUT_OUTPUT_MODE_119_88HZ || Config::GetVblankFrequency() >= 119
	         ? VIDEO_OUT_REFRESH_RATE_119_88HZ
	         : VIDEO_OUT_REFRESH_RATE_59_94HZ);
	// nps5: KYTY_GPU_OUTPUT_STATUS=1080p reports a 1080p SDR output (what the host's own VideoOut
	// reports), whatever the window size.
	static const bool report_1080p = [] {
		const char* value = std::getenv("KYTY_GPU_OUTPUT_STATUS");
		return value != nullptr && std::strcmp(value, "1080p") == 0;
	}();
	if (report_1080p) {
		status->resolution   = 1u;
		status->dynamicRange = 1u;
	}
	status->flags       = 0;
	status->reserved[0] = 0;
	status->reserved[1] = 0;
	status->reserved[2] = 0;
	ctx->mutex.Unlock();

	return OK;
}

KYTY_SYSV_ABI int VideoOutAllowOutputResolutionWqhdDetection(int handle) {
	if (DriverState().Get(handle) == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}
	return OK;
}

KYTY_SYSV_ABI int VideoOutVrrPegToFixedRate(int handle, uint64_t arg1, uint64_t arg2) {
	PRINT_NAME();

	static std::atomic_bool logged {false};
	if (!logged.exchange(true, std::memory_order_relaxed)) {
		LOGF("\t handle = %d\n"
		     "\t arg1   = 0x%016" PRIx64 "\n"
		     "\t arg2   = 0x%016" PRIx64 "\n",
		     handle, arg1, arg2);
	}

	return OK;
}

KYTY_SYSV_ABI int VideoOutVrrUnpegFromFixedRate(int handle) {
	PRINT_NAME();

	static std::atomic_bool logged {false};
	if (!logged.exchange(true, std::memory_order_relaxed)) {
		LOGF("\t handle = %d\n", handle);
	}

	return OK;
}

static int ValidateOutputConfig(int handle, uint64_t mode, const VideoOutOutputOptions* options,
                                void* reserved_ptr, uint64_t reserved) {
	if (DriverState().Get(handle) == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}

	if (reserved_ptr != nullptr || reserved != 0) {
		return VIDEO_OUT_ERROR_INVALID_VALUE;
	}

	if (options != nullptr) {
		for (auto v: options->internalData) {
			if (v != 0) {
				return VIDEO_OUT_ERROR_INVALID_OPTION;
			}
		}
	}

	if (mode != VIDEO_OUT_OUTPUT_MODE_DEFAULT && mode != VIDEO_OUT_OUTPUT_MODE_119_88HZ &&
	    mode != Hmd2::OUTPUT_MODE_89_91HZ && mode != Hmd2::OUTPUT_MODE_119_88HZ) {
		return VIDEO_OUT_ERROR_UNSUPPORTED_OUTPUT_MODE;
	}

	return OK;
}

KYTY_SYSV_ABI int VideoOutInitializeOutputOptions(VideoOutOutputOptions* options) {
	PRINT_NAME();

	if (options == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_ADDRESS;
	}

	memset(options, 0, sizeof(VideoOutOutputOptions));

	return OK;
}

KYTY_SYSV_ABI int VideoOutIsOutputSupported(int handle, uint64_t mode,
                                            const VideoOutOutputOptions* options,
                                            void* reserved_ptr, uint64_t reserved) {
	PRINT_NAME();

	LOGF("\t mode = 0x%016" PRIx64 "\n", mode);

	int result = ValidateOutputConfig(handle, mode, options, reserved_ptr, reserved);
	if (result != OK) {
		return result;
	}

	if (mode == VIDEO_OUT_OUTPUT_MODE_119_88HZ) {
		return (Config::GetVblankFrequency() >= 119 ? VIDEO_OUT_TRUE : VIDEO_OUT_FALSE);
	}

	return VIDEO_OUT_TRUE;
}

KYTY_SYSV_ABI int VideoOutConfigureOutput(int handle, uint64_t mode,
                                          const VideoOutOutputOptions* options, void* reserved_ptr,
                                          uint64_t reserved) {
	PRINT_NAME();

	LOGF("\t mode = 0x%016" PRIx64 "\n", mode);

	int result = VideoOutIsOutputSupported(handle, mode, options, reserved_ptr, reserved);
	if (result < 0) {
		return result;
	}
	if (result == VIDEO_OUT_FALSE) {
		return VIDEO_OUT_ERROR_UNAVAILABLE_OUTPUT_MODE;
	}

	auto* ctx = DriverState().Get(handle);
	if (ctx == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}

	ctx->mutex.Lock();
	ctx->output_mode = mode;
	TriggerVideoOutEvents(*ctx, VideoOutEventKind::OutputMode,
	                      reinterpret_cast<void*>(ctx->output_mode));
	ctx->mutex.Unlock();

	return OK;
}

KYTY_SYSV_ABI int VideoOutSetWindowModeMargins(int handle, int top, int bottom) {
	PRINT_NAME();

	[[maybe_unused]] auto* ctx = DriverState().Get(handle);
	if (ctx == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}

	LOGF("\t top    = %d\n"
	     "\t bottom = %d\n",
	     top, bottom);

	return OK;
}

KYTY_SYSV_ABI int VideoOutLatencyControlWaitBeforeInput(int handle) {
	PRINT_NAME();

	[[maybe_unused]] auto* ctx = DriverState().Get(handle);
	if (ctx == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}

	return OK;
}

KYTY_SYSV_ABI int VideoOutLatencyMeasureSetStartPoint(int handle, uint32_t point) {
	PRINT_NAME();

	[[maybe_unused]] auto* ctx = DriverState().Get(handle);
	if (ctx == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_HANDLE;
	}

	LOGF("\t point = %" PRIu32 "\n", point);

	return OK;
}

KYTY_SYSV_ABI int VideoOutColorSettingsSetGamma(VideoOutColorSettings* settings, float gamma) {
	PRINT_NAME();

	if (settings == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_ADDRESS;
	}

	if (gamma < 0.1f || gamma > 2.0f) {
		return VIDEO_OUT_ERROR_INVALID_VALUE;
	}

	settings->gamma = gamma;
	return OK;
}

KYTY_SYSV_ABI int VideoOutAdjustColor(int handle, const VideoOutColorSettings* settings) {
	PRINT_NAME();

	if (settings == nullptr) {
		return VIDEO_OUT_ERROR_INVALID_ADDRESS;
	}

	return DriverState().Get(handle) == nullptr ? VIDEO_OUT_ERROR_INVALID_HANDLE : OK;
}

} // namespace Libs::VideoOut
