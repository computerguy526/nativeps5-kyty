// psmetal seam: the host_gpu classes the kept front end (guest_gpu, videoOut, window, kernel) talks
// to, defined on top of the psm packages. The real host_gpu headers are used (same layouts as the
// front end's objects); their Vulkan-backed members are never constructed: the stubs in
// psm_seam_stubs.S stand in for every constructor/method not defined here and count their calls.
#if defined(KEEL_GPU)
#include "keel/cp.h"
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <shared_mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#import <AppKit/AppKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/CADisplayLink.h>
#import <QuartzCore/CAMetalLayer.h>

#include <SDL3/SDL.h>

#define private public
#define protected public
#include "graphics/guest_gpu/graphicsRun.h"
#include "keel/stall.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/eopTimestamps.h"
#include "graphics/host_gpu/renderer/gpuTiming.h"
#include "graphics/host_gpu/renderer/nativeRayTracing.h"
#include "graphics/host_gpu/renderer/gpuOpProfiler.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/sync.h"
#include "graphics/presentation/presenter.h"
#include "graphics/presentation/videoOut.h"
#include "graphics/presentation/window/windowInternal.h"
#include "keel/host.h"
#include "keel/host/layer.h"
#include "keel/host/link.h"
#include "kernel/memory.h"
#undef private
#undef protected

#if defined(KEEL_GPU)
#include "keel/front_convert.h"
#include "keel/render.h"
#endif
#include "graphics/psm/psm_blank.h"
#include "graphics/psm/psm_compute.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_draw.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_pass.h"
#include "graphics/psm/psm_stubs.h"
#include "graphics/psm/psm_sync.h"
#include "graphics/psm/psm_target.h"
#include "graphics/psm/psm_texture.h"

// ---- stub accounting (psm_seam_stubs.S) -----------------------------------------------------------
static std::atomic<uint64_t> g_missing_functions {0}, g_missing_calls {0}; // stubs that psm_stubs.h has no row for

extern "C" void psm_stub_hit(const char* name) {
	struct Hits {
		uint64_t count = 0;
		bool     missing = false;
	};
	static std::mutex                             mutex;
	static std::unordered_map<const char*, Hits>* hits = nullptr;
	static const bool trace = Libs::Graphics::Psm::EnvBool("NPS5_PSM_STUB_TRACE", false);
	std::lock_guard                               lock(mutex);
	if (hits == nullptr) {
		hits = new std::unordered_map<const char*, Hits>();
	}
	auto& hit = (*hits)[name];
	if (++hit.count == 1 || trace) {
		std::fprintf(stderr, "[psm] unsupported: stub %s\n", name);
	}
	if (hit.count == 1 && Libs::Graphics::Psm::Stubs::WhyAllowed(name) == nullptr) {
		hit.missing = true;
		g_missing_functions.fetch_add(1, std::memory_order_relaxed);
		std::fprintf(stderr,
		             "[psm] *** MISSING: the game needs %s, which this renderer does not have: it did nothing, and the picture "
		             "(or the game) may be wrong from here on ***\n",
		             name);
	}
	if (hit.missing) {
		g_missing_calls.fetch_add(1, std::memory_order_relaxed);
	}
}

Libs::Graphics::Psm::Stubs::Counts Libs::Graphics::Psm::Stubs::GetCounts() noexcept {
	return {g_missing_functions.load(std::memory_order_relaxed), g_missing_calls.load(std::memory_order_relaxed)};
}

namespace Libs::Graphics::Psm {
void SetLayerSize(double width, double height, double scale); // psm_device.mm
} // namespace Libs::Graphics::Psm

// The view of the game's picture: says how large it is when that changes (another window size, fullscreen, another
// display). The main thread.
// KEEL_PACE=link: the display link's callback (main thread run loop) feeds the process-wide LinkClock.
@interface KeelLinkTarget : NSObject
- (void)tick:(CADisplayLink*)link API_AVAILABLE(macos(14.0));
@end
@implementation KeelLinkTarget
- (void)tick:(CADisplayLink*)link API_AVAILABLE(macos(14.0)) {
	auto& clock = Keel::Host::LinkClock::Get();
	clock.Feed(link.timestamp, link.targetTimestamp, link.duration);
	// KEEL_PACE=adaptive: the rate the interval in force needs, asked of the panel (debounced in rate.h).
	Keel::Host::FrameRange range;
	if (Keel::Host::AdaptiveEnabled() && clock.Control(link.timestamp, &range)) {
		link.preferredFrameRateRange = range.set ? CAFrameRateRangeMake(range.min, range.max, range.preferred) : CAFrameRateRangeDefault;
		std::fprintf(stderr, "[psm] keel-link: panel rate request %s %.1f fps\n", range.set ? "pinned to" : "released,", range.set ? range.preferred : 0.0f);
	}
}
@end

@interface PsmGameView : NSView
@end
@implementation PsmGameView
- (void)saySize {
	if (self.window != nil) {
		Libs::Graphics::Psm::SetLayerSize(self.bounds.size.width, self.bounds.size.height, self.window.backingScaleFactor);
	}
}
- (void)setFrameSize:(NSSize)size {
	[super setFrameSize:size];
	[self saySize];
}
- (void)viewDidChangeBackingProperties {
	[super viewDidChangeBackingProperties];
	[self saySize];
}
@end

namespace Libs::Graphics {

namespace Psm {
void SetLayer(CAMetalLayer* layer); // psm_device.mm
void SetupCodegen();               // psm_seam_codegen.cpp (psmdraw)
void AddEncodeNs(uint64_t ns);
namespace {
uint64_t NowNs() {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                 std::chrono::steady_clock::now().time_since_epoch())
	                                 .count());
}
} // namespace
} // namespace Psm

// ---- GpuOpProfiler data the inline scopes read ------------------------------------------------------
namespace GpuOpProfiler::Detail {
bool                         g_active = false;
constinit thread_local Site* t_site  = nullptr;
constinit thread_local Site* t_scope = nullptr;
} // namespace GpuOpProfiler::Detail

#if defined(KEEL_GPU)
namespace {
// KEEL_GPU: the front end reaches the renderer through keel/render.h (psm_keel.mm fills the table).
Keel::Regs KeelRegs(Libs::Graphics::CommandBuffer& buffer) {
	return Keel::Regs {buffer.m_registers, buffer.m_user_config, buffer.m_shaders};
}
const Keel::Renderer& KR() { return *Keel::Current(); }
} // namespace
#endif

// ---- RenderExecutor: draws and dispatches -------------------------------------------------------------
namespace {
struct EncodeTimer {
	uint64_t start = Psm::NowNs();
	~EncodeTimer() { Psm::AddEncodeNs(Psm::NowNs() - start); }
};
} // namespace

void RenderExecutor::DrawIndex(uint64_t submit_id, CommandBuffer& buffer, const DrawIndexArgs& args) {
#if defined(KEEL_GPU)
	KR().draw_index(submit_id, KeelRegs(buffer), Keel::Front::MakeDrawIndex(args, DrawOffsetSource::IndirectArgs));
	return;
#endif
	Psm::DrawArgs draw {};
	draw.kind              = Psm::DrawArgs::Kind::Indexed;
	draw.index_count       = args.index_count;
	draw.instance_count    = args.instance_count;
	draw.index_addr        = reinterpret_cast<uint64_t>(args.index_addr);
	draw.base_vertex       = args.base_vertex;
	draw.first_instance    = args.first_instance;
	draw.offsets_from_args = args.offset_source == DrawOffsetSource::IndirectArgs;
	draw.render_target_slice_offset = args.render_target_slice_offset;
	draw.gpu_instance_address       = args.gpu_instance_address;
	draw.index_type                 = args.index_type_and_size & 3u;
	(void)Psm::Draw(buffer.GetRegisters(), buffer.GetUserConfig(), buffer.GetShaders(), draw);
}

void RenderExecutor::DrawAuto(uint64_t submit_id, CommandBuffer& buffer, const DrawAutoArgs& args) {
#if defined(KEEL_GPU)
	KR().draw_auto(submit_id, KeelRegs(buffer), Keel::Front::MakeDrawAuto(args, DrawOffsetSource::IndirectArgs));
	return;
#endif
	Psm::DrawArgs draw {};
	draw.kind              = Psm::DrawArgs::Kind::Auto;
	draw.index_count       = args.vertex_count;
	draw.instance_count    = args.instance_count;
	draw.first_vertex      = args.first_vertex;
	draw.first_instance    = args.first_instance;
	draw.offsets_from_args = args.offset_source == DrawOffsetSource::IndirectArgs;
	draw.render_target_slice_offset = args.render_target_slice_offset;
	draw.gpu_instance_address       = args.gpu_instance_address;
	(void)Psm::Draw(buffer.GetRegisters(), buffer.GetUserConfig(), buffer.GetShaders(), draw);
}

bool RenderExecutor::DrawIndirectNative(uint64_t submit_id, CommandBuffer& buffer,
                                        const DrawIndirectSource& source) {
#if defined(KEEL_GPU)
	return KR().draw_indirect(submit_id, KeelRegs(buffer), Keel::Front::MakeDrawIndirect(source));
#endif
	static const bool native = Psm::EnvBool("NPS5_PSM_NATIVE_INDIRECT", true);
	if (!native) {
		return false;
	}
	Psm::DrawArgs draw {};
	draw.kind = source.indexed ? Psm::DrawArgs::Kind::IndexedIndirect
	                           : Psm::DrawArgs::Kind::AutoIndirect;
	draw.args_addr         = source.args_addr;
	draw.stride            = source.stride;
	draw.max_count         = source.max_count;
	draw.count_addr        = source.count_addr;
	draw.index_base_addr   = source.index_base_addr;
	draw.index_buffer_size = source.index_buffer_size;
	draw.index_type        = source.index_type_and_size & 3u;
	return Psm::Draw(buffer.GetRegisters(), buffer.GetUserConfig(), buffer.GetShaders(), draw);
}

void RenderExecutor::DispatchDirect(uint64_t submit_id, CommandBuffer& buffer, uint32_t x,
                                    uint32_t y, uint32_t z, uint32_t mode, bool async_compute) {
	EncodeTimer                 timer;
#if defined(KEEL_GPU)
	KR().dispatch(submit_id, KeelRegs(buffer), Keel::Front::MakeDispatchDirect(x, y, z, mode, async_compute));
	return;
#endif
	Psm::Compute::DispatchArgs args {};
	args.groups[0] = x;
	args.groups[1] = y;
	args.groups[2] = z;
	args.mode      = mode;
	args.async     = async_compute;
	args.submit_id = submit_id;
	Psm::Compute::Dispatch(*buffer.m_registers, *buffer.m_shaders, args);
}

// NPS5_PSM_INDIRECT_THREADS (psm_compute.h): thread-count indirect dispatches come here as indirect (the command processor
// does not read their arguments).
bool RenderExecutor::IndirectThreadsOnGpu() {
	return Psm::Compute::IndirectThreadsOnGpu();
}

void RenderExecutor::DispatchIndirect(uint64_t submit_id, CommandBuffer& buffer,
                                      uint64_t args_addr, uint32_t mode, bool async_compute) {
	EncodeTimer                 timer;
#if defined(KEEL_GPU)
	KR().dispatch(submit_id, KeelRegs(buffer), Keel::Front::MakeDispatchIndirect(args_addr, mode, async_compute));
	return;
#endif
	Psm::Compute::DispatchArgs args {};
	args.mode      = mode;
	args.indirect  = args_addr;
	args.async     = async_compute;
	args.submit_id = submit_id;
	Psm::Compute::Dispatch(*buffer.m_registers, *buffer.m_shaders, args);
}

// ---- RenderContext ---------------------------------------------------------------------------------------
RenderContext::RenderContext(GraphicContext& graphics)
    : m_graphics(graphics), m_render_executor(*this),
      m_command_scheduler(*this, graphics, CommandScheduler::Role::Guest),
      m_descriptor_heap(graphics, m_command_scheduler.GetMasterSemaphore()),
      m_pipeline_cache(graphics), m_sampler_cache(graphics),
      m_buffer_cache(graphics, m_command_scheduler, m_page_manager, m_texture_cache),
      m_texture_cache(graphics, m_command_scheduler, m_page_manager, m_buffer_cache),
      m_occlusion_counter(*this), m_lod_stats(*this),
      m_bindless_table(graphics, m_command_scheduler, m_page_manager) {
	// The GDS buffer object the front end reads through GetGdsBuffer()->Mapped().
	m_buffer_cache.m_gds_buffer.m_mapped =
	    std::span<uint8_t>(Psm::Sync::GdsData(), Psm::Sync::GdsBytes);
}
RenderContext::~RenderContext() {}

void RenderContext::InitializeGpu(VideoOut::VideoOutDriver* video_out) {
	m_video_out = video_out;
	m_gpu       = std::make_unique<GuestGpu>(*this);
	std::unique_lock lock(m_gpu_notify_mutex);
	m_gpu_notify = m_gpu.get();
}
void RenderContext::NotifyGpuProgress() {
#if defined(KEEL_GPU)
	// KEEL_CP=1 + KEEL_CP_WAKE_PARITY: a present frees the buffer a queue suspended in WAIT_FLIP_DONE waits for. Kyty's GuestGpu
	// is woken here; with Keel's CP the guest queues are Keel's, so wake its scheduler too (else it parks until its timeout).
	if (Keel::Cp::Running()) Keel::Cp::NotifyPresent();
#endif
	std::shared_lock lock(m_gpu_notify_mutex);
	if (m_gpu_notify != nullptr) {
		m_gpu_notify->NotifyProgress();
	}
}
void RenderContext::ShutdownGpu() {
	// The stall monitor still runs (it stops in the device shutdown below): its label-debt question reads this GuestGpu, which is
	// destroyed next. Take the question away first; this returns once no call of it is running.
	Keel::Stall::ClearDebtProvider(1, nullptr);
	{
		std::unique_lock lock(m_gpu_notify_mutex);
		m_gpu_notify = nullptr;
	}
	if (m_gpu != nullptr) {
		m_gpu->Shutdown();
		m_gpu.reset();
	}
#if defined(KEEL_GPU)
	KR().shutdown();
#else
	Psm::ShutdownDevice();
#endif
}
GuestGpu&                 RenderContext::GetGpu() const { return *m_gpu; }
VideoOut::VideoOutDriver& RenderContext::GetVideoOut() const { return *m_video_out; }

bool RenderContext::HandleFault(PageFaultAccess access, uint64_t fault_vaddr) noexcept {
#if defined(KEEL_GPU)
	return KR().handle_fault(fault_vaddr, access == PageFaultAccess::Write);
#else
	return Psm::Memory::HandleFault(fault_vaddr, access == PageFaultAccess::Write);
#endif
}
bool RenderContext::IsStoreInPlaceCandidate(uint64_t) noexcept { return false; }
bool RenderContext::TryStoreInPlace(uint64_t, uint64_t, uint64_t, const void*, uint64_t) noexcept {
	return false;
}
bool RenderContext::InvalidateMemory(uint64_t vaddr, uint64_t size) {
#if defined(KEEL_GPU)
	(void)KR().note_cpu_write(vaddr, size);
#else
	Psm::Memory::NoteCpuWrite(vaddr, size);
#endif
	return true;
}
bool RenderContext::PrepareHostOverwrite(uint64_t vaddr, uint64_t size) {
#if defined(KEEL_GPU)
	(void)KR().note_cpu_write(vaddr, size);
#else
	Psm::Memory::NoteCpuWrite(vaddr, size);
#endif
	return true;
}
bool RenderContext::DiscardForHostOverwrite(uint64_t vaddr, uint64_t size) {
#if defined(KEEL_GPU)
	(void)KR().note_cpu_write(vaddr, size);
#else
	Psm::Memory::NoteCpuWrite(vaddr, size);
#endif
	return true;
}
bool RenderContext::IsMapped(uint64_t vaddr, uint64_t size) const noexcept {
#if defined(KEEL_GPU)
	return KR().is_mapped(vaddr, size);
#else
	return Psm::Memory::IsMapped(vaddr, size);
#endif
}
bool RenderContext::SynchronizeGpuBackingForRead(uint64_t vaddr, uint64_t size) {
#if defined(KEEL_GPU)
	(void)KR().on_cpu_read(vaddr, size);
#else
	(void)Psm::Sync::OnCpuRead(vaddr, size);
#endif
	return true;
}
std::string RenderContext::DescribeGpuBackingForRead(uint64_t, uint64_t) { return "psm"; }
void        RenderContext::MapMemory(uint64_t vaddr, uint64_t size) {
#if defined(KEEL_GPU)
	KR().on_map(vaddr, size);
#else
	Psm::Memory::OnMap(vaddr, size);
#endif
}
void RenderContext::UnmapMemory(uint64_t vaddr, uint64_t size) {
#if defined(KEEL_GPU)
	KR().on_unmap(vaddr, size);
#else
	Psm::TextureUnmap(vaddr, size);
	Psm::Memory::OnUnmap(vaddr, size);
#endif
}
void RenderContext::RunGarbageCollector() {}
void RenderContext::NoteGuestProtection(uint64_t, uint64_t, bool, bool) noexcept {}

void RenderContext::AddInterruptEq(LibKernel::EventQueue::KernelEqueue eq, int event_id) {
	Common::LockGuard lock(m_interrupt_mutex);
	for (const auto& entry: m_interrupt_eqs) {
		if (entry.eq == eq && entry.event_id == event_id) {
			return;
		}
	}
	m_interrupt_eqs.push_back({eq, event_id});
}
void RenderContext::DeleteInterruptEq(LibKernel::EventQueue::KernelEqueue eq, int event_id) {
	Common::LockGuard lock(m_interrupt_mutex);
	auto it = std::find_if(m_interrupt_eqs.begin(), m_interrupt_eqs.end(),
	                       [eq, event_id](const auto& entry) {
		                       return entry.eq == eq && entry.event_id == event_id;
	                       });
	if (it != m_interrupt_eqs.end()) {
		m_interrupt_eqs.erase(it);
	}
}
void RenderContext::TriggerInterrupt(int event_id, uint32_t context_id) {
	std::vector<InterruptEqRegistration> registrations;
	{
		Common::LockGuard lock(m_interrupt_mutex);
		for (const auto& registration: m_interrupt_eqs) {
			if (registration.event_id == event_id) {
				registrations.push_back(registration);
			}
		}
	}
	for (const auto& registration: registrations) {
		const auto result = LibKernel::EventQueue::KernelTriggerEvent(
		    registration.eq, static_cast<uintptr_t>(registration.event_id),
		    LibKernel::EventQueue::KERNEL_EVFILT_GRAPHICS,
		    reinterpret_cast<void*>(static_cast<uintptr_t>(context_id)));
		if (result != 0) {
			DeleteInterruptEq(registration.eq, registration.event_id);
		}
	}
}

// ---- window + presenter ------------------------------------------------------------------------------------
struct Presenter::Frame {
	uint64_t address = 0;
	uint32_t width = 0, height = 0, pitch = 0, format = 0;
	bool     blank = false;
};
struct Presenter::Impl {
	WindowContext*                  window = nullptr;
	std::array<Presenter::Frame, 16> frames {};
	uint32_t                        next = 0;
	Presenter::Frame&               Take() { return frames[next++ % frames.size()]; }
};

Presenter::Presenter(WindowContext& window): m_impl(std::make_unique<Impl>()) {
	m_impl->window = &window;
}
Presenter::~Presenter() = default;

// Recording (GPU) thread, at the flip packet: the frame is shown right here.
Presenter::Frame& Presenter::PrepareFrame(CommandBuffer&, const ImageInfo& info, bool hdr, bool) {
#if !defined(KEEL_GPU)
	Psm::Sync::NoteFlip();
#endif
	auto& frame   = m_impl->Take();
	frame.address = info.data.address;
	frame.width   = info.extent.width;
	frame.height  = info.extent.height;
	frame.pitch   = info.pitch;
	frame.format  = static_cast<uint32_t>(info.guest_format);
	frame.blank   = false;
	const bool swap = info.pixel_format == vk::Format::eB8G8R8A8Srgb ||
	                  info.pixel_format == vk::Format::eA2R10G10B10UnormPack32 || info.bgra16;
#if defined(KEEL_GPU)
	// Psm::Sync::NoteFlip before the present and again when it committed the frame: ApiPresent (psm_keel.mm).
	KR().present(Keel::PresentInfo {frame.address, frame.width, frame.height, frame.pitch, frame.format, swap, hdr});
#else
	Psm::PresentGuestBuffer(frame.address, frame.width, frame.height, frame.pitch, frame.format,
	                        swap, hdr);
	// That committed the frame: the tick that will tell the game of the flip is the one after it.
	if (Psm::Sync::FlipNow()) {
		Psm::Sync::NoteFlip();
	}
#endif
	m_impl->window->loop.presented_frames.fetch_add(1, std::memory_order_relaxed);
	return frame;
}
// Blank / black flips (psm_blank.h): the old path clears the frame to black and presents it.
namespace {
Psm::Blank::Counts       g_blank;
std::atomic<bool>        g_blank_other_bus {false};
std::atomic<int>         g_blank_last {-1};
} // namespace

Presenter::Frame& Presenter::PrepareBlankFrame(uint32_t width, uint32_t height, bool opaque,
                                               CommandBuffer* producer) {
	static const bool word = Psm::EnvBool("NPS5_PSM_BLANK_FLIPS", true);
	const auto verdict = Psm::Blank::Decide(word, producer != nullptr,
	                                        Psm::GetCounters().presents.load(std::memory_order_relaxed),
	                                        g_blank_other_bus.load(std::memory_order_relaxed));
	const auto total   = g_blank.Note(verdict, opaque);
	const bool changed = g_blank_last.exchange(static_cast<int>(verdict)) != static_cast<int>(verdict);
	if (Psm::Blank::LineDue(total, changed)) {
		char text[256];
		(void)g_blank.Text(text, sizeof(text));
		PSM_LOG("blank flip %s %ux%u at present %llu: %s; blank flips %s", opaque ? "black" : "blank", width, height,
		        static_cast<unsigned long long>(Psm::GetCounters().presents.load(std::memory_order_relaxed)),
		        Psm::Blank::Name(verdict), text);
	}
	Psm::Sync::NoteFlip(); // (as before, either thread)
	auto& frame  = m_impl->Take();
	frame        = {};
	frame.width  = width;
	frame.height = height;
	frame.blank  = true;
	if (verdict == Psm::Blank::Verdict::Show) {
		// As PrepareFrame: shown here, at the flip packet (a cleared drawable, nothing drawn on it).
		Psm::PresentTexture(nil);
		if (Psm::Sync::FlipNow()) {
			Psm::Sync::NoteFlip();
		}
		m_impl->window->loop.presented_frames.fetch_add(1, std::memory_order_relaxed);
	}
	return frame;
}
bool           Presenter::PresentLastFrame() { return true; }
bool           Presenter::IsHdrSupported() const noexcept { return false; }
bool           Presenter::NeedsSystemOverlayRefresh() const noexcept { return false; }
RenderContext& Presenter::Renderer() const noexcept { return *m_impl->window->render_context; }
void           Presenter::Present(Frame&) {}
void           Presenter::Present(std::span<const Layer> layers) {
	// (vblank thread) psm shows one bus: a blank frame on another one stops blank flips being shown.
	for (const auto& layer: layers) {
		if (layer.frame != nullptr && layer.frame->blank && layer.bus != 0 &&
		    !g_blank_other_bus.exchange(true, std::memory_order_relaxed)) {
			PSM_LOG("blank flip on bus %d: blank flips are no longer shown (psm shows one bus)", layer.bus);
		}
	}
}
void           Presenter::ClearLayer(int) {}
void           Presenter::Discard(Frame&) {}

WindowContext::WindowContext() {}
WindowContext::~WindowContext() {
	presenter.reset();
	LibKernel::Memory::InstallGpuResources(nullptr);
	// The render context is left alive: process exit follows.
	(void)render_context.release();
}

void WindowContext::CreateVulkan() {
	// Zero-copy guest memory: a label must not become visible before the GPU finished the work
	// it closes (record-time/split labels let the game reuse memory the GPU still reads).
	// NPS5_PSM_LABELS=auto|split|completion (psm_labels.h): auto runs on the split machinery with
	// record-time resets and the writer classes; it goes before NPS5_PSM_LABEL_MODE.
	if (const char* labels = std::getenv("NPS5_PSM_LABELS"); labels != nullptr && *labels != 0) {
		setenv("KYTY_LABEL_MODE", std::strcmp(labels, "completion") == 0 ? "completion" : "split", 1);
		std::printf("[psm] labels: NPS5_PSM_LABELS=%s -> KYTY_LABEL_MODE=%s\n", labels,
		            std::getenv("KYTY_LABEL_MODE"));
	} else if (const char* mode = std::getenv("NPS5_PSM_LABEL_MODE"); mode != nullptr && *mode != 0) {
		setenv("KYTY_LABEL_MODE", mode, 1);
	} else {
		setenv("KYTY_LABEL_MODE", "completion", 1);
	}
	// kernel/memory.cpp caches "this range is clean, the CPU may read it" (cleanVerdictCache.h) and
	// the Vulkan renderer invalidates that on GPU writes; psm does not, so the cache is off: a
	// CPU read of a GPU-written record (indirect arguments) must wait for its tick every time.
	if (std::getenv("NPS5_PSM_CLEAN_VERDICT_CACHE") == nullptr) {
		setenv("KYTY_CLEAN_VERDICT_CACHE", "0", 1);
	}
	Psm::InitDevice();
	Psm::SetupCodegen();
	// A Metal layer on the game window (the window itself comes from window.cpp / SDL).
	NSWindow* ns_window = (__bridge NSWindow*)SDL_GetPointerProperty(
	    SDL_GetWindowProperties(window), SDL_PROP_WINDOW_COCOA_WINDOW_POINTER, nullptr);
	if (ns_window != nil) {
		NSView* content = ns_window.contentView;
		NSView* view    = [[PsmGameView alloc] initWithFrame:content.bounds];
		view.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
		CAMetalLayer* layer   = [CAMetalLayer layer];
		view.wantsLayer       = YES;
		view.layer            = layer;
		layer.contentsScale   = ns_window.backingScaleFactor;
		const NSSize size     = content.bounds.size;
		layer.drawableSize    = CGSizeMake(size.width * ns_window.backingScaleFactor,
		                                   size.height * ns_window.backingScaleFactor);
		[content addSubview:view];
		if (Keel::Host::Selected() == Keel::Host::Impl::Keel) {
			// KEEL_HOST=1: the layer's numbers come from keel/host/layer.h and the window is published for start(const HostWindow*).
			const auto settings = Keel::Host::MakeLayerSettings(size.width, size.height, ns_window.backingScaleFactor,
			                                                    Keel::Host::CurrentPlan().drawables, std::getenv("NPS5_PSM_VSYNC"),
			                                                    std::getenv("NPS5_PSM_DRAWABLES"));
			layer.pixelFormat              = MTLPixelFormatBGRA8Unorm;
			layer.framebufferOnly          = settings.framebuffer_only;
			layer.contentsScale            = settings.scale;
			layer.drawableSize             = CGSizeMake(settings.pixel_w, settings.pixel_h);
			layer.maximumDrawableCount     = static_cast<NSUInteger>(settings.drawables);
			layer.displaySyncEnabled       = settings.display_sync;
			layer.allowsNextDrawableTimeout = settings.drawable_timeout;
			NSScreen* screen               = ns_window.screen;
			const double max_fps           = screen != nil ? static_cast<double>(screen.maximumFramesPerSecond) : 0.0;
			const bool   adaptive          = screen != nil && screen.minimumRefreshInterval < screen.maximumRefreshInterval;
			Keel::Host::PublishWindow(Keel::Host::MakeHostWindow((__bridge void*)ns_window, (__bridge void*)layer, settings, max_fps, adaptive));
			PSM_LOG("keel-host: layer %ux%u scale %.1f drawables %d vsync %d refresh %.0f%s", settings.pixel_w, settings.pixel_h,
			        settings.scale, settings.drawables, settings.display_sync ? 1 : 0, max_fps, adaptive ? " adaptive" : "");
		}
		if (Keel::Host::LinkEnabled()) {
			if (@available(macOS 14.0, *)) {
				static KeelLinkTarget* target = [KeelLinkTarget new];
				CADisplayLink* link           = [content displayLinkWithTarget:target selector:@selector(tick:)];
				[link addToRunLoop:[NSRunLoop mainRunLoop] forMode:NSRunLoopCommonModes];
				NSScreen* screen = ns_window.screen;
				const bool adaptive_panel = screen != nil && screen.minimumRefreshInterval < screen.maximumRefreshInterval;
				// link: an adaptive panel has no grid (falls back). adaptive: the rate is ours to pin, so the grid is the pinned rate's.
				Keel::Host::LinkClock::Get().SetAdaptive(adaptive_panel && !Keel::Host::AdaptiveEnabled());
				if (adaptive_panel && screen.minimumRefreshInterval > 0.0 && screen.maximumRefreshInterval > 0.0) {
					Keel::Host::LinkClock::Get().SetPanel({1.0 / screen.maximumRefreshInterval, 1.0 / screen.minimumRefreshInterval});
				}
				PSM_LOG("keel-host: KEEL_PACE=%s, display link running (%s)", Keel::Host::AdaptiveEnabled() ? "adaptive" : "link",
				        adaptive_panel ? (Keel::Host::AdaptiveEnabled() ? "adaptive screen: rate requested from the interval" : "adaptive screen: no grid, falls back") : "fixed refresh");
			} else {
				PSM_LOG("keel-host: KEEL_PACE=link needs macOS 14, off");
			}
		}
		Psm::SetLayer(layer);
		PSM_LOG("window: Metal layer %.0fx%.0f", layer.drawableSize.width,
		        layer.drawableSize.height);
	} else {
		PSM_LOG("window: no NSWindow, running without presentation");
	}
	void* memory = std::calloc(1, sizeof(RenderContext));
	render_context.reset(new (memory) RenderContext(graphic_ctx));
	LibKernel::Memory::InstallGpuResources(render_context.get());
	presenter = std::make_unique<Presenter>(*this);
	PSM_LOG("seam: render context ready");
}
void WindowContext::RecreateSurface() {}
void WindowContext::RefreshSurfaceCapabilities() {}

} // namespace Libs::Graphics
