// KEEL_HOST word (src/keel/include/keel/host.h): only "1" selects Keel's shell.
#include "keel/host.h"

#include <cstdio>

int main() {
	int fail = 0;
	using Keel::Host::Impl;
	using Keel::Host::ParseSelected;
	if (ParseSelected(nullptr) != Impl::Kyty) fail++;
	if (ParseSelected("") != Impl::Kyty) fail++;
	if (ParseSelected("0") != Impl::Kyty) fail++;
	if (ParseSelected("1") != Impl::Keel) fail++;
	if (ParseSelected("11") != Impl::Kyty) fail++;
	if (ParseSelected("on") != Impl::Kyty) fail++;
	std::printf(fail == 0 ? "KeelHostSelectTests: ok\n" : "KeelHostSelectTests: %d FAILED\n", fail);
	return fail == 0 ? 0 : 1;
}
