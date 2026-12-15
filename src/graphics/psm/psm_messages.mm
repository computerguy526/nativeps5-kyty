// psmetal: the settings keys' messages (psm_messages.h).

#include "graphics/psm/psm_messages.h"

#include "graphics/psm/psm.h"
#include "graphics/psm/psm_device.h"
#include "graphics/presentation/videoOut.h"
#include "libs/dialog.h"

#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mach/mach.h>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <utility>

union SDL_Event;
struct SDL_Window;

namespace Libs::Graphics::Psm::Messages {

namespace {

NSString* const Name = @"psm message";

constexpr double TrophySeconds = 6.0;

struct State {
	std::atomic<bool> speed {false}, details {false};
	std::mutex        mutex; // the trophy
	std::string       trophy;
	double            trophy_until = 0;
	int32_t           trophy_grade = 0;
	uint64_t          trophy_number = 0;
	NSData*           trophy_png = nil;
	std::string       stall[3]; // under mutex
};
State& S() {
	static auto* state = new State;
	return *state;
}

double Now() {
	return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

NSColor* Colour(SceneSkip::PanelKind kind) {
	using K         = SceneSkip::PanelKind;
	const auto rgb  = [](int r, int g, int b) {
		return [NSColor colorWithSRGBRed:r / 255.0 green:g / 255.0 blue:b / 255.0 alpha:1];
	};
	switch (kind) {
		case K::Title: return rgb(255, 255, 255);
		case K::Heading: return rgb(190, 200, 215);
		case K::On: return rgb(120, 220, 140);
		case K::Off: return rgb(255, 199, 51);
		case K::Note: return rgb(150, 190, 255);
		default: return rgb(130, 136, 146);
	}
}

// A box of text lines; the first one is at the top.
// icon: a picture in front of them, as high as they are.
CALayer* Box(NSArray<NSAttributedString*>* lines, CGFloat pad, CGFloat scale, float alpha, NSImage* icon = nil) {
	CGFloat w = 0, h = 2 * pad;
	for (NSAttributedString* line in lines) {
		w = std::max(w, std::ceil(line.size.width));
		h += std::ceil(line.size.height);
	}
	const CGFloat picture = icon != nil ? h - 2 * pad : 0, left = pad + (icon != nil ? picture + pad : 0);
	auto* box           = [CALayer layer];
	box.name            = Name;
	box.zPosition       = 1001;
	box.cornerRadius    = 8;
	box.backgroundColor = [NSColor colorWithSRGBRed:0.06 green:0.07 blue:0.09 alpha:0.9].CGColor;
	box.opacity         = alpha;
	box.bounds          = CGRectMake(0, 0, left + w + pad, h);
	box.anchorPoint     = CGPointMake(0, 0);
	CGFloat y           = h - pad;
	for (NSAttributedString* line in lines) {
		auto* text         = [CATextLayer layer];
		text.contentsScale = scale;
		text.string        = line;
		y -= std::ceil(line.size.height);
		text.frame = CGRectMake(left, y, w + 1, std::ceil(line.size.height));
		[box addSublayer:text];
	}
	if (icon != nil) {
		auto* layer           = [CALayer layer];
		layer.contents        = icon;
		layer.contentsGravity = kCAGravityResizeAspect;
		layer.frame           = CGRectMake(pad, pad, picture, picture);
		[box addSublayer:layer];
	}
	return box;
}

NSAttributedString* Line(const char* text, CGFloat size, NSColor* colour) {
	NSString* s = [NSString stringWithUTF8String:text];
	return [[NSAttributedString alloc] initWithString:s != nil ? s : @""
	                                       attributes:@{
		                                       NSFontAttributeName : [NSFont systemFontOfSize:size],
		                                       NSForegroundColorAttributeName : colour
	                                       }];
}

// The process's memory, as the memory guard counts it.
uint64_t Footprint() {
	task_vm_info_data_t    info {};
	mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
	return task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS ? info.phys_footprint : 0;
}

void Tick() {
	View view;
	DialogView(view, Now());
	CAMetalLayer* over = Layer();
	if (over == nil) {
		return;
	}
	static bool shown = false;
	if (SceneSkip::ToastWanted() && !SceneSkip::ToastView(view.toast[0], sizeof(view.toast[0]), view.toast[1],
	                                                      sizeof(view.toast[1]), view.toast_alpha)) {
		view.toast_alpha = 0;
	}
	if (SceneSkip::PanelWanted()) {
		view.panel_lines = SceneSkip::PanelView(view.panel, SceneSkip::kPanelMaxLines, view.panel_alpha);
	}
	auto&         state = S();
	static Speed  speed;
	if (state.speed.load(std::memory_order_relaxed)) {
		const auto& counters = GetCounters();
		(void)speed.Update(counters.presents.load(std::memory_order_relaxed), Now(), counters.gpu_busy_ns.load(std::memory_order_relaxed));
		static const auto limit = static_cast<uint64_t>(std::max<int64_t>(EnvInt("NPS5_SELF_MEM_LIMIT_MB", 0), 0)) << 20u;
		Numbers           numbers;
		numbers.fps     = speed.fps;
		numbers.gpu_ms  = speed.gpu_ms;
		numbers.memory  = Footprint();
		numbers.limit   = limit;
		numbers.picture = counters.picture.load(std::memory_order_relaxed);
		numbers.frame_limit = Libs::VideoOut::FrameLimitLabel();
		numbers.window  = static_cast<uint64_t>(over.drawableSize.width) << 32u | static_cast<uint64_t>(over.drawableSize.height);
		SpeedText(view, numbers, state.details.load(std::memory_order_relaxed));
	} else {
		speed.Reset();
	}
	static NSImage* icon    = nil; // of the trophy with this number
	static uint64_t icon_of = 0;
	{
		std::scoped_lock lock(state.mutex);
		if (!state.trophy.empty() && Now() < state.trophy_until) {
			static constexpr const char* grades[] = {"Trophy earned", "Platinum trophy earned", "Gold trophy earned", "Silver trophy earned",
			                                         "Bronze trophy earned"};
			const auto grade = state.trophy_grade > 0 && state.trophy_grade < 5 ? state.trophy_grade : 0;
			std::snprintf(view.trophy[0], sizeof(view.trophy[0]), "%s", grades[grade]);
			std::snprintf(view.trophy[1], sizeof(view.trophy[1]), "%s", state.trophy.c_str());
			if (std::exchange(icon_of, state.trophy_number) != state.trophy_number) {
				icon = state.trophy_png != nil ? [[NSImage alloc] initWithData:state.trophy_png] : nil;
			}
			view.trophy_icon = (__bridge const void*)icon;
		} else {
			state.trophy.clear();
			state.trophy_png = nil;
		}
	}
	{
		std::scoped_lock lock(state.mutex);
		for (int i = 0; i < 3; i++) std::snprintf(view.stall[i], sizeof(view.stall[i]), "%s", state.stall[i].c_str());
	}
	const bool any = view.toast_alpha > 0 || view.panel_lines != 0 || view.speed[0][0] != 0 || view.trophy[0][0] != 0 || view.dialog[0][0] != 0 ||
	                 view.stall[0][0] != 0;
	if (any || std::exchange(shown, any)) {
		shown = any;
		Show(over, view);
	}
}

} // namespace

void SpeedText(View& view, const Numbers& n, bool details) {
	auto& out = view.speed;
	if (!(n.fps > 0)) {
		std::snprintf(out[0], sizeof(out[0]), "Waiting for frames");
		return;
	}
	std::snprintf(out[0], sizeof(out[0]), "%.1f fps   %.1f ms", n.fps, 1000.0 / n.fps);
	if (n.frame_limit != nullptr && n.frame_limit[0] != 0) { // Ctrl+F2 changes it; the player sees what it is now
		const auto used = std::strlen(out[0]);
		std::snprintf(out[0] + used, sizeof(out[0]) - used, "   limit %s", n.frame_limit);
	}
	if (!details) {
		return;
	}
	std::snprintf(out[1], sizeof(out[1]), "GPU %.1f ms a frame, busy %.0f %%", n.gpu_ms, std::min(n.gpu_ms * n.fps / 10.0, 100.0));
	const auto gb = [](uint64_t bytes) { return static_cast<double>(bytes) / 1073741824.0; };
	if (n.limit != 0) {
		std::snprintf(out[2], sizeof(out[2]), "Memory %.1f of %.1f GB", gb(n.memory), gb(n.limit));
	} else {
		std::snprintf(out[2], sizeof(out[2]), "Memory %.1f GB", gb(n.memory));
	}
	const auto w = [](uint64_t size) { return static_cast<unsigned>(size >> 32u); };
	const auto h = [](uint64_t size) { return static_cast<unsigned>(size & 0xffffffffu); };
	std::snprintf(out[3], sizeof(out[3]), "Picture %ux%u, window %ux%u", w(n.picture), h(n.picture), w(n.window), h(n.window));
	std::snprintf(out[4], sizeof(out[4]), "Direct Metal");
}

void DialogView(View& view, double seconds) {
	namespace Dialogs = Libs::Dialog::SystemDialog;
	constexpr double      Shown      = 5.0;
	static uint64_t       generation = 0;
	static double         since      = 0;
	Dialogs::HostSnapshot dialog {};
	if (!Dialogs::GetHostSnapshot(&dialog)) {
		return;
	}
	if (std::exchange(generation, dialog.generation) != dialog.generation) {
		since = seconds;
		PSM_LOG("the game shows a system window (%s, 0x%08x)", dialog.kind == Dialogs::Kind::Signin ? "sign-in" : "error",
		        static_cast<uint32_t>(dialog.error_code));
	}
	if (dialog.kind == Dialogs::Kind::Signin) {
		std::snprintf(view.dialog[0], sizeof(view.dialog[0]), "PlayStation Network sign-in is unavailable.");
		std::snprintf(view.dialog[1], sizeof(view.dialog[1]), "The game goes on in a moment.");
	} else {
		std::snprintf(view.dialog[0], sizeof(view.dialog[0]), "The game reports an error.");
		std::snprintf(view.dialog[1], sizeof(view.dialog[1]), "Error code 0x%08X. The game goes on in a moment.", static_cast<uint32_t>(dialog.error_code));
	}
	if (seconds - since >= Shown) {
		(void)Dialogs::HostClose(dialog.generation);
	}
}

void Show(CALayer* root, const View& view) {
	[CATransaction begin];
	[CATransaction setDisableActions:YES];
	for (CALayer* layer in [root.sublayers copy]) {
		if ([layer.name isEqualToString:Name]) {
			[layer removeFromSuperlayer];
		}
	}
	const auto size  = root.bounds.size;
	const auto scale = root.contentsScale;
	const auto f     = std::max(0.5, size.height / 720.0);
	if (view.toast_alpha > 0) { // at the top, in the middle
		auto* lines = [NSMutableArray arrayWithObject:Line(view.toast[0], 22 * f, NSColor.whiteColor)];
		if (view.toast[1][0] != 0) {
			[lines addObject:Line(view.toast[1], 15 * f, Colour(SceneSkip::PanelKind::Off))];
		}
		auto* box    = Box(lines, 12 * f, scale, view.toast_alpha);
		box.position = CGPointMake((size.width - box.bounds.size.width) / 2,
		                           size.height - box.bounds.size.height - 16 * f);
		[root addSublayer:box];
	}
	if (view.panel_lines != 0) { // top left
		auto* lines = [NSMutableArray array];
		for (size_t i = 0; i < view.panel_lines; i++) {
			const auto kind = static_cast<SceneSkip::PanelKind>(view.panel[i].kind);
			[lines addObject:Line(view.panel[i].text, (kind == SceneSkip::PanelKind::Title ? 20 : 16) * f,
			                      Colour(kind))];
		}
		auto* box    = Box(lines, 14 * f, scale, view.panel_alpha);
		box.position = CGPointMake(16 * f, size.height - box.bounds.size.height - 16 * f);
		[root addSublayer:box];
	}
	CGFloat top = size.height - 16 * f; // top right, one below the other
	struct Part {
		std::span<const char[96]> text;
		const void*               icon;
	};
	for (const auto& part: {Part {view.speed, nullptr}, Part {view.trophy, view.trophy_icon}}) {
		if (part.text[0][0] == 0) {
			continue;
		}
		auto* lines = [NSMutableArray arrayWithObject:Line(part.text[0], 18 * f, NSColor.whiteColor)];
		for (size_t i = 1; i < part.text.size() && part.text[i][0] != 0; i++) {
			[lines addObject:Line(part.text[i], 15 * f, Colour(SceneSkip::PanelKind::Heading))];
		}
		auto* box    = Box(lines, 10 * f, scale, 1.0f, (__bridge NSImage*)part.icon);
		box.position = CGPointMake(size.width - box.bounds.size.width - 16 * f, top - box.bounds.size.height);
		top          = box.position.y - 8 * f;
		[root addSublayer:box];
	}
	if (view.stall[0][0] != 0) { // in the middle, above a system window's
		auto* lines = [NSMutableArray arrayWithObject:Line(view.stall[0], 24 * f, NSColor.whiteColor)];
		for (int i = 1; i < 3; i++) {
			if (view.stall[i][0] != 0) [lines addObject:Line(view.stall[i], 16 * f, Colour(i == 1 ? SceneSkip::PanelKind::Off : SceneSkip::PanelKind::Heading))];
		}
		auto* box    = Box(lines, 20 * f, scale, 1.0f);
		box.position = CGPointMake((size.width - box.bounds.size.width) / 2, (size.height - box.bounds.size.height) / 2 + 80 * f);
		[root addSublayer:box];
	}
	if (view.dialog[0][0] != 0) { // in the middle
		auto* box    = Box(@[ Line(view.dialog[0], 22 * f, NSColor.whiteColor), Line(view.dialog[1], 16 * f, Colour(SceneSkip::PanelKind::Heading)) ],
		                   20 * f, scale, 1.0f);
		box.position = CGPointMake((size.width - box.bounds.size.width) / 2, (size.height - box.bounds.size.height) / 2);
		[root addSublayer:box];
	}
	[CATransaction commit];
}

static void Start() {
	static const bool started = [] {
		dispatch_async(dispatch_get_main_queue(), ^{
			static dispatch_source_t timer = nil;
			timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, dispatch_get_main_queue());
			dispatch_source_set_timer(timer, dispatch_time(DISPATCH_TIME_NOW, 0), 100 * NSEC_PER_MSEC,
			                          20 * NSEC_PER_MSEC);
			dispatch_source_set_event_handler(timer, ^{
				Tick();
			});
			dispatch_resume(timer);
		});
		return true;
	}();
	(void)started;
}

void ShowStall(const char* line1, const char* line2, const char* line3) {
	auto& state = S();
	{
		std::scoped_lock lock(state.mutex);
		state.stall[0] = line1 != nullptr ? line1 : "";
		state.stall[1] = line1 != nullptr && line2 != nullptr ? line2 : "";
		state.stall[2] = line1 != nullptr && line3 != nullptr ? line3 : "";
	}
	Start(); // (the timer runs on the main queue: the window is live while the game and the GPU wait)
}

bool StallText(char (&out)[3][128]) {
	auto&            state = S();
	std::scoped_lock lock(state.mutex);
	for (int i = 0; i < 3; i++) std::snprintf(out[i], sizeof(out[i]), "%s", state.stall[i].c_str());
	return out[0][0] != 0;
}

void FrameEnd() {
	static const bool keys =
	    SceneSkip::KeysEnabled() || SceneSkip::PhysKeyEnabled() || SceneSkip::PatchKeyEnabled();
	if (keys) {
		Start();
	}
}

} // namespace Libs::Graphics::Psm::Messages

// The front end's calls (presentation/performanceOverlay.h, systemOverlay.h).
namespace Libs::Graphics {

// The system's own windows. (Messages and saves are answered by the front end; text entry is not here.)
void InitializeSystemOverlayInput(SDL_Window* /*window*/) {
	Libs::Dialog::SystemDialog::SetVisibilityCallback([] { Psm::Messages::Start(); });
}
bool ProcessSystemOverlayInput(const SDL_Event& /*event*/) {
	return false;
}

bool PerformanceOverlayEnabled() noexcept {
	return Psm::Messages::S().speed.load(std::memory_order_relaxed);
}
void TogglePerformanceOverlay() noexcept {
	auto& s = Psm::Messages::S();
	s.speed.store(!s.speed.load(std::memory_order_relaxed), std::memory_order_relaxed);
	Psm::Messages::Start();
}
void TogglePerformanceOverlayDetails() noexcept {
	auto& s = Psm::Messages::S();
	s.details.store(!s.speed.load(std::memory_order_relaxed) || !s.details.load(std::memory_order_relaxed),
	                std::memory_order_relaxed);
	s.speed.store(true, std::memory_order_relaxed);
	Psm::Messages::Start();
}

void NotifyTrophyUnlocked(std::string_view name, int32_t grade, std::span<const std::byte> icon) {
	{
		auto&            s = Psm::Messages::S();
		std::scoped_lock lock(s.mutex);
		s.trophy       = name;
		s.trophy_until = Psm::Messages::Now() + Psm::Messages::TrophySeconds;
		s.trophy_grade = grade;
		s.trophy_png   = icon.empty() ? nil : [NSData dataWithBytes:icon.data() length:icon.size()];
		s.trophy_number++;
	}
	Psm::Messages::Start();
}

} // namespace Libs::Graphics
