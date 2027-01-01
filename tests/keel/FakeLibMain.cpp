// The fake GPU library of FakeGpuLib.h as a dylib (KytyGpuGetApi), for the keelreplay end-to-end test.
#include "FakeGpuLib.h"

extern "C" __attribute__((visibility("default"))) const KytyGpuApi* KytyGpuGetApi(uint32_t abi) {
	static KytyGpuApi api = Fake::Api();
	return (abi >> 16) == KYTY_GPU_ABI_VERSION_MAJOR ? &api : nullptr;
}
extern "C" __attribute__((visibility("default"))) void** FakeSlots() {
	return g_test_slots;
}
