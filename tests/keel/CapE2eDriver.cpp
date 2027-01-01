// Records a short session against the fake dylib into a capture FILE (the real file path of the recorder),
// for tests/keel/keelreplay_e2e.sh. usage: cap_e2e_driver <fake.dylib> <out.cap>
#include "keel/cap/capHook.h"
#include "keel/cap/capRecorder.h"

#include <dlfcn.h>
#include <sys/mman.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char** argv) {
	if (argc < 3) {
		return 2;
	}
	void* lib = dlopen(argv[1], RTLD_NOW);
	if (lib == nullptr) {
		std::fprintf(stderr, "%s\n", dlerror());
		return 2;
	}
	auto get   = reinterpret_cast<KytyGpuGetApiFn>(dlsym(lib, "KytyGpuGetApi"));
	auto slots = reinterpret_cast<void** (*)()>(dlsym(lib, "FakeSlots"));
	Keel::Cap::Options o;
	o.path = argv[2];
	o.async_io = std::getenv("CAP_SYNC") == nullptr; // default: dispatch_io; CAP_SYNC=1: fwrite
	const KytyGpuApi* api = Keel::Cap::WrapApi(get(KYTY_GPU_ABI_VERSION), o, slots(), 3);

	static KytyGpuHostInfo info {sizeof(KytyGpuHostInfo), KYTY_GPU_HOST_HOSTED_MEMORY, 1ull << 40,
	                             0x100000000ull, 0x1000000000ull, 16384, 4096};
	KytyGpuHostCallbacks host {};
	host.struct_size = sizeof(host);
	host.abi_version = KYTY_GPU_ABI_VERSION;
	host.log = [](void*, int, const char*) {};
	host.add_gpu_event = [](void*, int64_t, uint32_t, int64_t, void*) { return 0; };
	host.delete_gpu_event = [](void*, int64_t, uint32_t, int64_t) { return 0; };
	host.deliver_event = [](void*, uint32_t, int64_t, uint64_t) {};
	host.host_info = [](void*) -> const KytyGpuHostInfo* { return &info; };
	host.protect_guest = [](void*, uint64_t, uint64_t, uint32_t) { return 0; };
	host.query_memory = [](void*, uint64_t, uint64_t*, uint64_t*, uint32_t*, const void**) { return -1; };
	uint8_t* mem = static_cast<uint8_t*>(mmap(nullptr, 16384, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0));
	std::memset(mem, 0x5a, 4096);
	api->init(&host);
	api->register_memory(0x200000000ull, 16384, KYTY_GPU_MEMORY_GPU_READ, mem);
	api->start_graphics();
	auto* sum = reinterpret_cast<uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
	                                          uint64_t, uint64_t, uint64_t, uint64_t)>(api->nid_entry("NID_SUM"));
	sum(1, 2, 3, 4, 5, 6, 7, 8, 9, 10);
	reinterpret_cast<void (*)()>(api->nid_entry("NID_FRAME"))();
	KytyGpuPacket pkt {reinterpret_cast<uint32_t*>(0x200000000ull), 4, 0, {}};
	api->submit_dcb(&pkt);
	api->shutdown();
	Keel::Cap::Unwrap();
	return 0;
}
