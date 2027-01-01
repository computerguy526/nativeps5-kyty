// Same macros with KEEL_SIGNPOST=1: they run (an interval and an event are emitted; nothing is recorded without a tracer).
#include "keel/host/signpost.h"

#include <cstdio>
#include <cstdlib>

int main() {
	setenv("KEEL_SIGNPOST", "1", 1); // before the first Enabled()
	int fail = 0;
	if (!Keel::Host::Signpost::Enabled()) fail++;
	for (int i = 0; i < 1000; i++) {
		KEEL_SIGNPOST_INTERVAL(sp, "work");
		KEEL_SIGNPOST_EVENT("event");
	}
	std::printf(fail == 0 ? "KeelSignpostOnTests: ok\n" : "KeelSignpostOnTests: FAILED\n");
	return fail;
}
