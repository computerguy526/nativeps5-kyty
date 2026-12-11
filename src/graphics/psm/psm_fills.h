#ifndef KYTY_GRAPHICS_PSM_FILLS_H_
#define KYTY_GRAPHICS_PSM_FILLS_H_

// psm: the title profile's stand-ins for what a title's passes leave out, behind the same words as
// the Vulkan renderer (host_gpu/renderer/metaReadState.h has their syntax and rules; it needs no
// Vulkan and is used as it is). All are off unless their word is set.
//
//   KYTY_CS_INPUT_ZERO / KYTY_CS_INPUT_FILL   before a listed compute program runs, the image at its
//       listed read-only slot is cleared to the listed words (as if a producer pass had written it);
//       KYTY_CS_INPUT_FILL_UNLESS_WRITTEN[_BY,_HOLD]: not when another program wrote the image.
//       An item with @<gate> (a diagnostic of the Vulkan renderer) never acts here.
//   KYTY_GI_STANDIN, _TARGETS, _NOSIGNAL[_CS]  other words for some of those fills on a level without a light probe
//       (psm_gistandin.h).
//   KYTY_CS_PREFILL                            a listed program's read-only buffer reads one word.
//   KYTY_PS_INPUT_STANDIN[_ONLY]               a listed pixel program's read-only image reads a
//       1x1 texture of the listed words instead of its own (only where it names the _ONLY address).
//
// Recording thread.

#include "graphics/psm/psm_texture.h"
#include "graphics/shader/recompiler/ir/ResourceSnapshot.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <cstdint>

namespace Libs::Graphics::Psm::Fills {

// Whether any word of the kind is set (cheap; ask before the calls below).
[[nodiscard]] bool DispatchActive();
[[nodiscard]] bool PrefillActive();
[[nodiscard]] bool StandInActive();

// A dispatch is about to bind its resources: makes its input fills (they may end a render pass) and
// notes the images it writes. `indirect`: KYTY_CS_INPUT_ZERO leaves indirect dispatches alone.
void BeforeDispatch(const ShaderRecompiler::IR::CompiledShaderInfo& info,
                    const ShaderRecompiler::IR::ResourceSnapshot& resources, bool indirect);

// The GPU address of `bytes` bytes of the listed word for buffer `index` of the program, 0: not
// listed (or the program writes the buffer).
[[nodiscard]] uint64_t Prefill(const ShaderRecompiler::IR::CompiledShaderInfo& info, uint32_t index,
                               uint64_t bytes);

#ifdef __OBJC__
// The stand-in for image `slot` of the program, whose T# is `words`. False: not listed.
// May end the open pass (the first use of a stand-in clears it).
bool StandIn(const ShaderRecompiler::IR::CompiledShaderInfo& info, uint32_t slot,
             const uint32_t* words, const ViewUse& use, TextureRef& out);
#endif

struct Stats {
	uint64_t fills = 0, yields = 0, refused = 0, prefills = 0, standins = 0;
};
[[nodiscard]] Stats GetStats() noexcept;

} // namespace Libs::Graphics::Psm::Fills

#endif // KYTY_GRAPHICS_PSM_FILLS_H_
