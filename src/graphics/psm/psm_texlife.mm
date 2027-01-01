// psm: when texture objects die (psm_texlife.h).

#include "graphics/psm/psm_texlife.h"

#include "graphics/psm/psm_sync.h"

#import <objc/runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace {
using Libs::Graphics::Psm::TexLife::Gone;
using Libs::Graphics::Psm::TexLife::Ring;
std::mutex g_lock;
Ring&      TheRing() {
    static auto* ring = new Ring();
    return *ring;
}
} // namespace

// Lives as long as its texture object: its dealloc is the object's.
@interface PsmTexTomb : NSObject {
@public
	Gone gone;
}
@end
@implementation PsmTexTomb
- (void)dealloc {
	gone.open = Libs::Graphics::Psm::Sync::CurrentTick();
	gone.done = Libs::Graphics::Psm::Sync::KnownGpuTick();
	const std::lock_guard lock(g_lock);
	TheRing().Push(gone);
}
@end

namespace Libs::Graphics::Psm::TexLife {

namespace {
int64_t EnvWord(const char* name) {
	const char* text = std::getenv(name);
	return text != nullptr ? std::strtoll(text, nullptr, 10) : 0;
}
} // namespace

void Track(id<MTLTexture> texture, bool view) {
	static const bool    on       = EnvWord("NPS5_PSM_TEXLIFE") != 0;
	static const int64_t immortal = EnvWord("NPS5_PSM_TEX_IMMORTAL");
	if (texture == nil) {
		return;
	}
	if (view ? ImmortalViews(immortal) : ImmortalTextures(immortal)) {
		(void)CFBridgingRetain(texture); // never destroyed
		return;
	}
	if (!on) {
		return;
	}
	static char key;
	auto*       tomb        = [PsmTexTomb new];
	tomb->gone.resource_id  = texture.gpuResourceID._impl;
	tomb->gone.made         = Sync::CurrentTick();
	tomb->gone.width        = static_cast<uint32_t>(texture.width);
	tomb->gone.height       = static_cast<uint32_t>(texture.height);
	tomb->gone.format       = static_cast<uint32_t>(texture.pixelFormat);
	tomb->gone.view         = view;
	if (texture.label != nil) {
		std::strncpy(tomb->gone.label, texture.label.UTF8String, sizeof(tomb->gone.label) - 1);
	}
	objc_setAssociatedObject(texture, &key, tomb, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}

void DumpAtError(uint64_t fault_tick) {
	static const bool on = EnvWord("NPS5_PSM_TEXLIFE") != 0;
	if (!on) {
		return;
	}
	const std::lock_guard lock(g_lock);
	const auto            suspects = TheRing().Suspects(fault_tick, 64);
	std::fprintf(stderr,
	             "[psm] texlife: %llu texture objects destroyed so far (%llu with a tick in flight); destroyed while tick %llu was "
	             "recorded or in flight: %zu%s\n",
	             static_cast<unsigned long long>(TheRing().Count()), static_cast<unsigned long long>(TheRing().InFlightCount()),
	             static_cast<unsigned long long>(fault_tick), suspects.size(), suspects.size() == 64 ? "+" : "");
	for (const auto& g: suspects) {
		std::fprintf(stderr, "[psm] texlife:   %s id %llx %ux%u fmt %u '%s' made in tick %llu, destroyed recording %llu with %llu done\n",
		             g.view ? "view" : "texture", static_cast<unsigned long long>(g.resource_id), g.width, g.height, g.format, g.label,
		             static_cast<unsigned long long>(g.made), static_cast<unsigned long long>(g.open),
		             static_cast<unsigned long long>(g.done));
	}
}

} // namespace Libs::Graphics::Psm::TexLife
