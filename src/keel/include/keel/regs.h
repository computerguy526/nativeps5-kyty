// SPDX-License-Identifier: GPL-2.0-only
#ifndef KEEL_REGS_H_
#define KEEL_REGS_H_

// keel/regs.h, step-1 form (design 2.4): the GPU register state at a draw or dispatch is the front end's HW:: register file,
// carried over unchanged (guest_gpu/hardwareContext.h: a register file with accessors, no Vulkan, no CP logic). Only forward
// declarations here, so a module that merely passes Regs along needs no Kyty header. Step 2 (our own register file with the
// same accessor names) replaces this struct's members, not its users.

namespace Libs::Graphics::HW {
class Context;
class UserConfig;
class Shader;
} // namespace Libs::Graphics::HW

namespace Keel {

struct Regs {
	Libs::Graphics::HW::Context*    ctx = nullptr;
	Libs::Graphics::HW::UserConfig* uc  = nullptr;
	Libs::Graphics::HW::Shader*     sh  = nullptr;
	// Which register groups changed since the draw before (a bit per group, the command processor's own numbering); all ones =
	// assume everything changed, which is what Kyty's front end always says. serial grows with every submission it describes.
	uint64_t dirty  = ~uint64_t {0};
	uint32_t serial = 0;
	[[nodiscard]] bool Valid() const noexcept { return ctx != nullptr && uc != nullptr && sh != nullptr; }
};

} // namespace Keel

#endif // KEEL_REGS_H_
