// SPDX-License-Identifier: GPL-2.0-only
#ifndef KEEL_AGC_NIDS_H_
#define KEEL_AGC_NIDS_H_

// The bridge's NID rows (src/hybrid/kytyGpuNids.inc) name each export by Kyty's function name. This
// table answers, per name, which function runs under KEEL_AGC=0|1|2.

#include <cstddef>

namespace Keel::Agc {

enum class Mode { Kyty = 0, Keel = 1, Shadow = 2 };

// KEEL_AGC from the environment (0 when unset or anything else).
Mode ModeFromEnvironment();

// The function to bind for export `function` (the 'function' column of the NID rows) in `mode`, or
// null when Kyty's own implementation must stay (mode Kyty, or a function that is not ported).
const void* Resolve(const char* function, Mode mode);

struct NotPorted {
	const char* function;
	const char* reason; // why Keel's table has no entry: what state it touches
};
// Every AGC row that stays with Kyty, with the reason (the hand-over list for agent cp).
const NotPorted* NotPortedList(size_t* count);
bool             IsPorted(const char* function);

} // namespace Keel::Agc

#endif /* KEEL_AGC_NIDS_H_ */
