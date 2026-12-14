// SPDX-License-Identifier: GPL-2.0-only
// Process services that Kyty's agc.cpp references but the functions under test never reach.
#include "common/liveSwitch.h"
#include "common/logging/log.h"

namespace Log {
bool IsSilent() { return true; }
} // namespace Log

namespace Live {
Switch::Switch(const char* name, Parser parse, OnChange on_change) noexcept
    : m_name(name), m_parse(parse), m_on_change(on_change) {
	m_value.store(parse != nullptr ? parse(nullptr) : 0);
}
} // namespace Live

int g_kyty_flip_notes = 0;
namespace Libs::Graphics::LowLatency {
void NoteFlipPacket() { ++g_kyty_flip_notes; }
} // namespace Libs::Graphics::LowLatency

bool g_stub_hosted = false;
namespace Libs::LibKernel::Memory {
bool HostedActive() { return g_stub_hosted; }
} // namespace Libs::LibKernel::Memory
