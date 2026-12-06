#ifndef KYTY_HYBRID_KYTYLOGCONSOLE_H_
#define KYTY_HYBRID_KYTYLOGCONSOLE_H_

// nps5 (diagnostic, default off): KYTY_LOG_CONSOLE=1 sends Kyty's LOGF text to stdout in title
// runs (DispatchTrace, DrawTraceTarget, "Vulkan bindless images: ...", resource tracking notes).
// The hybrid bridge never set a printf direction, so every LOGF line was silent there: the log
// direction was a command-line option of Kyty's own launcher only. Only the exact value "1" turns
// it on; unset, empty, "0" or anything else keeps the silent default (no behaviour change).
namespace Hybrid {

[[nodiscard]] constexpr bool LogConsoleRequested(const char* value) noexcept {
	return value != nullptr && value[0] == '1' && value[1] == '\0';
}

} // namespace Hybrid

#endif /* KYTY_HYBRID_KYTYLOGCONSOLE_H_ */
