#include "conf/conf_host.h"
#include "psm_test.h"

#import <AppKit/AppKit.h>
#import <Foundation/Foundation.h>
#import <QuartzCore/CAMetalLayer.h>

#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <mach-o/getsect.h>
#include <mach-o/loader.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <map>
#include <mutex>
#include <pthread.h>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

namespace Conf {
namespace {

const KytyGpuApi* g_api = nullptr;
void*             g_lib = nullptr;
uint8_t*          g_alias = nullptr;
uint64_t          g_next  = ArenaBase + 0x10000;
std::string       g_name  = "none";
KytyGpuHostInfo   g_info {};
KytyGpuHostCallbacks g_host {};

constexpr uint64_t DriverMem      = 0xfe0000000ull; // Kyty's AGC driver memory (guest)
constexpr uint64_t DriverMemBytes = 2ull << 20u;
uint8_t*           g_driver_alias = nullptr;

std::mutex                   g_extra_mutex;
std::map<uint64_t, uint64_t> g_extra; // MapExtra's ranges

bool Verbose() {
	static const bool v = std::getenv("PSM_CONF_VERBOSE") != nullptr;
	return v;
}

uint8_t* MakeAlias(uint64_t host, uint64_t size) {
	mach_vm_address_t out = 0;
	vm_prot_t         cur = 0, max = 0;
	if (mach_vm_remap(mach_task_self(), &out, size, 0, VM_FLAGS_ANYWHERE, mach_task_self(), host, FALSE, &cur, &max,
	                  VM_INHERIT_NONE) != KERN_SUCCESS) {
		return nullptr;
	}
	return reinterpret_cast<uint8_t*>(out);
}

bool MapGuest(uint64_t guest, uint64_t size) {
	void* p = mmap(reinterpret_cast<void*>(guest + Bias), size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_FIXED,
	               -1, 0);
	return p != MAP_FAILED;
}

std::string g_cp_line; // the library's "keel_cp: KEEL_CP=n ..." init line (older libraries have no keel_cp_report door)
void CbLog(void*, int level, const char* message) {
	if (std::strstr(message, "keel_cp: KEEL_CP=") != nullptr) g_cp_line = message;
	if (level > 0 || Verbose()) std::fprintf(stderr, "  [lib %d] %s\n", level, message);
}
int  CbAddEvent(void*, int64_t, uint32_t, int64_t, void*) { return 0; }
int  CbDeleteEvent(void*, int64_t, uint32_t, int64_t) { return 0; }
int  CbQuery(void*, uint64_t address, uint64_t* base, uint64_t* size, uint32_t* flags, const void** alias) {
	{
		std::lock_guard lock(g_extra_mutex);
		for (const auto& [at, bytes] : g_extra) {
			if (address < at || address >= at + bytes) continue;
			if (base != nullptr) *base = at;
			if (size != nullptr) *size = bytes;
			if (flags != nullptr) *flags = 0x37;
			if (alias != nullptr) *alias = nullptr;
			return 0;
		}
	}
	const bool arena  = address >= ArenaBase && address < ArenaBase + ArenaSize;
	const bool driver = address >= DriverMem && address < DriverMem + DriverMemBytes;
	if (!arena && !driver) return -1;
	if (base != nullptr) *base = arena ? ArenaBase : DriverMem;
	if (size != nullptr) *size = arena ? ArenaSize : DriverMemBytes;
	if (flags != nullptr) *flags = 0x37;
	if (alias != nullptr) *alias = arena ? g_alias : g_driver_alias;
	return 0;
}
const char* CbApp0(void*) {
	static const std::string dir = [] {
		const char* t = std::getenv("TMPDIR");
		return std::string(t != nullptr ? t : "/tmp");
	}();
	return dir.c_str();
}
void CbRequestExit(void*, int code) { _exit(code == 0 ? 3 : code); }
const KytyGpuHostInfo* CbHostInfo(void*) { return &g_info; }
// The page watches are not armed: the tests call CpuWrote / CpuReads themselves.
int CbProtect(void*, uint64_t, uint64_t, uint32_t) { return 0; }
int CbRunOnMain(void*, void (*fn)(void*), void* arg, int wait) {
	if (wait != 0) {
		if (pthread_main_np() != 0) fn(arg);
		else dispatch_sync_f(dispatch_get_main_queue(), arg, fn);
	} else {
		dispatch_async_f(dispatch_get_main_queue(), arg, fn);
	}
	return 0;
}
uint64_t CbCallGuest(void*, uint64_t, const uint64_t*) { return ~0ull; }

// --- no visible window -----------------------------------------------------------------------------
// The library opens its window with SDL; the tests keep it hidden. SDL_CreateWindow's pointer in the library's GOT is
// replaced by one that adds SDL_WINDOW_HIDDEN, and the calls that would show or raise it do nothing.
void* (*g_sdl_create)(const char*, int, int, uint64_t) = nullptr;
void* HiddenCreateWindow(const char* title, int w, int h, uint64_t flags) {
	// PSM_CONF_HEADLESS=1 (no display, e.g. over ssh): SDL's dummy driver, which has no Vulkan surface. Only a library
	// that draws without one (psm) starts then.
	if (std::getenv("PSM_CONF_HEADLESS") != nullptr) flags &= ~uint64_t {0x10000000u}; // SDL_WINDOW_VULKAN
	return g_sdl_create(title, w, h, flags | 0x8u); // SDL_WINDOW_HIDDEN
}
bool DoNothing(void*) { return true; }

// Headless Vulkan (the reference library without a display): the surface is a CAMetalLayer of no window.
void* VulkanEntry(const char* name) {
	static void* vulkan = [] {
		const char* path = std::getenv("SDL_VULKAN_LIBRARY");
		return dlopen(path != nullptr ? path : "/opt/homebrew/lib/libvulkan.1.dylib", RTLD_NOW);
	}();
	return vulkan != nullptr ? dlsym(vulkan, name) : nullptr;
}
const char* const* HeadlessExtensions(uint32_t* count) {
	static const char* names[] = {"VK_KHR_surface", "VK_EXT_metal_surface"};
	*count                     = 2;
	return names;
}
void* HeadlessProcAddr() { return VulkanEntry("vkGetInstanceProcAddr"); }
bool  HeadlessSurface(void*, void* instance, const void*, void** surface) {
	struct {
		uint32_t    type = 1000217000; // VK_STRUCTURE_TYPE_METAL_SURFACE_CREATE_INFO_EXT
		const void* next = nullptr;
		uint32_t    flags = 0;
		const void* layer = nullptr;
	} info;
	static CAMetalLayer* layer = [CAMetalLayer layer];
	layer.drawableSize         = CGSizeMake(320, 180);
	info.layer                 = (__bridge const void*)layer;
	using Proc                 = void* (*)(void*, const char*);
	using Create               = int (*)(void*, const void*, const void*, void**);
	const auto proc            = reinterpret_cast<Proc>(HeadlessProcAddr());
	const auto create          = proc != nullptr ? reinterpret_cast<Create>(proc(instance, "vkCreateMetalSurfaceEXT")) : nullptr;
	return create != nullptr && create(instance, &info, nullptr, surface) == 0;
}

void ReplaceGot(const void* in_image, const void* from, const void* to) {
	Dl_info info {};
	if (from == nullptr || dladdr(in_image, &info) == 0) return;
	const auto* header = static_cast<const mach_header_64*>(info.dli_fbase);
	for (const char* segment : {"__DATA_CONST", "__DATA"}) {
		for (const char* section : {"__got", "__la_symbol_ptr", "__auth_got"}) {
			unsigned long size = 0;
			auto*         p    = reinterpret_cast<void**>(getsectiondata(header, segment, section, &size));
			for (unsigned long i = 0; p != nullptr && i < size / sizeof(void*); i++) {
				if (p[i] != from) continue;
				const auto page = reinterpret_cast<vm_address_t>(p + i) & ~static_cast<vm_address_t>(getpagesize() - 1);
				vm_protect(mach_task_self(), page, static_cast<vm_size_t>(getpagesize()), FALSE,
				           VM_PROT_READ | VM_PROT_WRITE | VM_PROT_COPY);
				p[i] = const_cast<void*>(to);
			}
		}
	}
}

void HideWindow(const void* in_image) {
	const void* create = dlsym(g_lib, "SDL_CreateWindow");
	g_sdl_create       = reinterpret_cast<decltype(g_sdl_create)>(const_cast<void*>(create));
	ReplaceGot(in_image, create, reinterpret_cast<const void*>(&HiddenCreateWindow));
	ReplaceGot(in_image, dlsym(g_lib, "SDL_ShowWindow"), reinterpret_cast<const void*>(&DoNothing));
	ReplaceGot(in_image, dlsym(g_lib, "SDL_RaiseWindow"), reinterpret_cast<const void*>(&DoNothing));
	if (std::getenv("PSM_CONF_HEADLESS") != nullptr) {
		ReplaceGot(in_image, dlsym(g_lib, "SDL_Vulkan_GetInstanceExtensions"), reinterpret_cast<const void*>(&HeadlessExtensions));
		ReplaceGot(in_image, dlsym(g_lib, "SDL_Vulkan_GetVkGetInstanceProcAddr"), reinterpret_cast<const void*>(&HeadlessProcAddr));
		ReplaceGot(in_image, dlsym(g_lib, "SDL_Vulkan_CreateSurface"), reinterpret_cast<const void*>(&HeadlessSurface));
	}
	setenv("SDL_MAC_BACKGROUND_APP", "1", 1);
	if (std::getenv("PSM_CONF_HEADLESS") != nullptr) setenv("SDL_VIDEO_DRIVER", "dummy", 1);
}

bool DoStart() {
	const char* path = std::getenv("PSM_CONF_LIB");
	if (path == nullptr || *path == 0 || access(path, R_OK) != 0) {
		std::fprintf(stderr, "conf: no library (PSM_CONF_LIB=%s)\n", path != nullptr ? path : "");
		return false;
	}
	setenv("NPS5_PSM_TESTS", "1", 0); // psm_settings.h ApplySafety
	if (const char* out = std::getenv("PSM_CONF_OUT"); out != nullptr && *out != 0) {
		setenv("NPS5_PSM_GUARD_DIR", (std::string(out) + "/guard").c_str(), 0); // (not where the games' one is)
	}
	g_lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
	if (g_lib == nullptr) {
		std::fprintf(stderr, "FAIL conf: dlopen %s: %s\n", path, dlerror());
		std::exit(1);
	}
	g_name         = std::string(path).find("psm.dylib") != std::string::npos ? "psm" : "kk";
	const auto get = reinterpret_cast<KytyGpuGetApiFn>(dlsym(g_lib, "KytyGpuGetApi"));
	g_api          = get != nullptr ? get(KYTY_GPU_ABI_VERSION) : nullptr;
	HideWindow(reinterpret_cast<const void*>(get));
	if (g_api == nullptr) {
		std::fprintf(stderr, "FAIL conf: KytyGpuGetApi\n");
		std::exit(1);
	}
	if (!MapGuest(ArenaBase, ArenaSize) || !MapGuest(DriverMem, DriverMemBytes)) {
		std::fprintf(stderr, "FAIL conf: guest memory\n");
		std::exit(1);
	}
	g_alias        = MakeAlias(ArenaBase + Bias, ArenaSize);
	g_driver_alias = MakeAlias(DriverMem + Bias, DriverMemBytes);

	g_info             = {};
	g_info.struct_size = sizeof g_info;
	g_info.flags       = KYTY_GPU_HOST_HOSTED_MEMORY | KYTY_GPU_HOST_MAIN_QUEUE | KYTY_GPU_HOST_SCRIPTED_PAD;
	g_info.guest_bias  = Bias;
	g_info.guest_lo    = 0x4000;
	g_info.guest_hi    = 1ull << 40u;
	g_info.host_page_size    = static_cast<uint32_t>(getpagesize());
	g_info.tracker_page_size = 4096;

	g_host                    = {};
	g_host.struct_size        = sizeof g_host;
	g_host.abi_version        = KYTY_GPU_ABI_VERSION;
	g_host.log                = CbLog;
	g_host.add_gpu_event      = CbAddEvent;
	g_host.delete_gpu_event   = CbDeleteEvent;
	g_host.query_memory       = CbQuery;
	g_host.app0_path          = CbApp0;
	g_host.request_exit       = CbRequestExit;
	g_host.host_info          = CbHostInfo;
	g_host.protect_guest      = CbProtect;
	g_host.run_on_main_thread = CbRunOnMain;
	g_host.call_guest         = CbCallGuest;

	int rc = g_api->init(&g_host);
	if (rc != KYTY_GPU_OK) {
		std::fprintf(stderr, "FAIL conf: init %d\n", rc);
		std::exit(1);
	}
	const uint32_t flags = KYTY_GPU_MEMORY_GPU_READ | KYTY_GPU_MEMORY_GPU_WRITE | KYTY_GPU_MEMORY_DIRECT |
	                       KYTY_GPU_MEMORY_CPU_READ | KYTY_GPU_MEMORY_CPU_WRITE;
	g_api->register_memory(ArenaBase, ArenaSize, flags, g_alias);
	g_api->register_memory(DriverMem, DriverMemBytes, flags, g_driver_alias);
	rc = g_api->start_graphics();
	if (rc != KYTY_GPU_OK) {
		std::fprintf(stderr, "FAIL conf: start_graphics %d\n", rc);
		std::exit(1);
	}
	return true;
}

std::string Nid(const char* function) {
	for (uint32_t i = 0; i < g_api->nid_count(); i++) {
		const auto* info = g_api->nid_info(i);
		if (info != nullptr && std::strcmp(info->function, function) == 0) return info->nid;
	}
	return {};
}

} // namespace

bool Start() {
	static const bool ok = DoStart();
	return ok;
}
const char* LibName() { return g_name.c_str(); }
bool        IsPsm() { return g_name == "psm"; }
void*       Symbol(const char* name) { return g_lib != nullptr ? dlsym(g_lib, name) : nullptr; }

bool MapExtra(uint64_t at, uint64_t size) {
	if (!MapGuest(at, size)) return false;
	{
		std::lock_guard lock(g_extra_mutex);
		g_extra[at] = size;
	}
	return g_api->register_memory(at, size, 0x37, nullptr) == KYTY_GPU_OK;
}
void UnmapExtra(uint64_t at, uint64_t size) {
	(void)g_api->unregister_memory(at, size);
	{
		std::lock_guard lock(g_extra_mutex);
		g_extra.erase(at);
	}
	munmap(reinterpret_cast<void*>(at + Bias), size);
}

void* Entry(const char* function) { return g_api->nid_entry(Nid(function).c_str()); }

void* Host(uint64_t guest) { return g_alias + (guest - ArenaBase); }

uint64_t Alloc(uint64_t size, uint64_t align, uint8_t fill) {
	g_next           = (g_next + align - 1u) & ~(align - 1u);
	const uint64_t a = g_next;
	g_next += size;
	if (g_next > ArenaBase + ArenaSize) {
		std::fprintf(stderr, "FAIL conf: guest arena full\n");
		std::exit(1);
	}
	if (fill != 0) std::memset(Host(a), fill, size);
	CpuWrote(a, size);
	return a;
}

void CpuWrote(uint64_t guest, uint64_t size) {
	if (size != 0) (void)g_api->invalidate_memory(guest, size);
}

void CpuReads(uint64_t guest, uint64_t size) {
	for (uint64_t page = guest & ~0xfffull; page < guest + size; page += 4096) (void)g_api->handle_fault(page, 0);
}

uint64_t Upload(const void* data, uint64_t size, uint64_t align) {
	const uint64_t a = Alloc(size, align);
	std::memcpy(Host(a), data, size);
	CpuWrote(a, size);
	return a;
}

namespace {
#pragma pack(push, 1)
struct AgcUserData {
	uint64_t direct_resource_offset;
	uint64_t sharp_resource_offset[4];
	uint16_t eud_size_dw, srt_size_dw, direct_resource_count, sharp_resource_count[4];
	uint16_t pad;
};
struct AgcShader {
	uint32_t file_header, version;
	uint64_t user_data, code, cx_registers, sh_registers, specials, input_semantics, output_semantics;
	uint32_t header_size, shader_size, embedded_constant_buffer_size_dqw, target, num_input_semantics;
	uint16_t scratch_size_dw_per_thread, num_output_semantics, special_sizes_bytes;
	uint8_t  type, num_cx_registers, num_sh_registers;
	uint8_t  pad[5];
};
#pragma pack(pop)
} // namespace

static uint64_t MakeShader(uint8_t type, const uint32_t* words, size_t count, const std::vector<uint16_t>& direct,
                           const std::vector<uint32_t>& semantics) {
	static std::map<const uint32_t*, uint64_t> cache;
	if (const auto it = cache.find(words); it != cache.end()) return it->second;
	const uint64_t code   = Upload(words, count * 4, 256);
	const uint64_t header = Alloc(sizeof(AgcShader), 64);
	const uint64_t regs   = Alloc(16, 16);
	const uint64_t user   = Alloc(sizeof(AgcUserData), 16);
	auto*          h      = HostAs<AgcShader>(header);
	*h                    = {};
	h->file_header        = 0x34333231;
	h->version            = 0x18;
	// The pointers are stored relative to their own field.
	h->user_data        = user - (header + offsetof(AgcShader, user_data));
	h->sh_registers     = regs - (header + offsetof(AgcShader, sh_registers));
	h->header_size      = sizeof(AgcShader);
	h->shader_size      = static_cast<uint32_t>(count * 4);
	h->type             = type;
	h->num_sh_registers = 2;
	const uint32_t lo   = type == 0 ? 0x20cu : type == 1 ? 0x8u : 0xc8u;
	auto*          r    = HostAs<uint32_t>(regs);
	r[0] = lo, r[1] = 0, r[2] = lo + 1, r[3] = 0;
	auto* u = HostAs<AgcUserData>(user);
	*u      = {};
	if (!direct.empty()) {
		u->direct_resource_offset = Upload(direct.data(), direct.size() * 2, 16) - user;
		u->direct_resource_count  = static_cast<uint16_t>(direct.size());
	}
	if (!semantics.empty()) {
		h->input_semantics     = Upload(semantics.data(), semantics.size() * 4, 16) - (header + offsetof(AgcShader, input_semantics));
		h->num_input_semantics = static_cast<uint32_t>(semantics.size());
	}
	CpuWrote(user, sizeof(AgcUserData));
	const uint64_t dst         = Alloc(8, 8);
	CpuWrote(header, sizeof(AgcShader));
	using CreateShader = int (*)(uint64_t, uint64_t, uint64_t);
	static const auto create =
	    reinterpret_cast<CreateShader>(g_api->nid_entry(Nid("AgcCreateShader").c_str()));
	if (create == nullptr) {
		std::fprintf(stderr, "FAIL conf: no AgcCreateShader\n");
		std::exit(1);
	}
	const int rc = create(dst, header, code);
	if (rc != 0) {
		std::fprintf(stderr, "FAIL conf: AgcCreateShader %#x\n", static_cast<unsigned>(rc));
		std::exit(1);
	}
	return cache[words] = code;
}

uint64_t Shader(uint8_t type, const uint32_t* words, size_t count) { return MakeShader(type, words, count, {}, {}); }

uint64_t VertexTableShader(const uint32_t* words, size_t count, uint16_t buffer_reg, uint16_t attrib_reg,
                           const std::vector<uint8_t>& vgprs) {
	std::vector<uint16_t> direct(11, 0xffff);
	direct[8]  = buffer_reg; // PtrVertexBufferTable
	direct[10] = attrib_reg; // PtrVertexAttribDescTable
	std::vector<uint32_t> semantics;
	for (size_t i = 0; i < vgprs.size(); i++) {
		semantics.push_back(static_cast<uint32_t>(i) | (uint32_t {vgprs[i]} << 8u) | (4u << 16u));
	}
	return MakeShader(2, words, count, direct, semantics);
}

void Submit(const std::vector<uint32_t>& packets) {
	const uint64_t a = Upload(packets.data(), packets.size() * 4, 256);
	KytyGpuPacket  p {};
	p.addr   = reinterpret_cast<uint32_t*>(a); // a guest address
	p.dw_num = static_cast<uint32_t>(packets.size());
	(void)g_api->submit_dcb(&p);
}

void SubmitCompute(uint32_t queue, const std::vector<uint32_t>& packets) {
	const uint64_t a = Upload(packets.data(), packets.size() * 4, 256);
	KytyGpuPacket  p {};
	p.addr   = reinterpret_cast<uint32_t*>(a);
	p.dw_num = static_cast<uint32_t>(packets.size());
	(void)g_api->submit_acb(0x20u + queue, &p);
}

bool WaitValue(uint64_t guest, uint32_t value, int timeout_ms) {
	const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
	const auto* p  = HostAs<volatile uint32_t>(guest);
	while (*p != value) {
		if (std::chrono::steady_clock::now() > end) return false;
		std::this_thread::sleep_for(std::chrono::microseconds(50));
	}
	return true;
}

std::vector<uint32_t> (*BusyWork)() = nullptr;

bool SubmitAndWait(const std::vector<uint32_t>& packets, int timeout_ms) {
	if (BusyWork != nullptr) Submit(BusyWork());
	// CONF_REPEAT=<n>: the packets n times over, nobody waiting in between: frames of a game in flight over the same
	// memory. (A case that adds up what it finds there fails for that.)
	static const int repeat = std::getenv("CONF_REPEAT") != nullptr ? std::atoi(std::getenv("CONF_REPEAT")) : 1;
	for (int i = 1; i < repeat; i++) Submit(packets);
	static uint32_t serial = 0x1000;
	const uint32_t  value  = ++serial;
	const uint64_t  label  = Alloc(8, 8);
	auto            all    = packets;
	// RELEASE_MEM: cache flush + invalidate TS event, GCR write back/invalidate, 32-bit value.
	const uint32_t release[] = {0xc0064900u,
	                            0x14u | (5u << 8u) | (0x3f0u << 12u),
	                            1u << 29u,
	                            static_cast<uint32_t>(label),
	                            static_cast<uint32_t>(label >> 32u),
	                            value,
	                            0,
	                            0};
	all.insert(all.end(), std::begin(release), std::end(release));
	Submit(all);
	return WaitValue(label, value, timeout_ms);
}

void Record(const char* name, const void* data, size_t size) {
	const char* dir = std::getenv("PSM_CONF_OUT");
	if (dir == nullptr || *dir == 0) return;
	const std::string path = std::string(dir) + "/" + name + ".bin";
	if (FILE* f = std::fopen(path.c_str(), "wb"); f != nullptr) {
		std::fwrite(data, 1, size, f);
		std::fclose(f);
	}
}

// Per case: "CPRAN <case> cp=<keel|kyty|n/a> sub=<submissions Keel's CP took during the case> env=<KEEL_CP>" so a result can
// say which command processor produced it. cp=keel needs sub>0 (Keel's CP running but not fed by the case is "keel-idle").
namespace {
unsigned long long CpSub(const char* line) {
	const char* p = std::strstr(line, " sub ");
	return p != nullptr ? std::strtoull(p + 5, nullptr, 10) : 0;
}
unsigned long long g_cp_before = 0;
void CaseNote(const char* name, int phase) {
	using Fn = int (*)(char*, int);
	static Fn  fn = nullptr; static bool looked = false;
	if (!looked && g_lib != nullptr) { looked = true; fn = reinterpret_cast<Fn>(dlsym(g_lib, "keel_cp_report")); }
	char line[800] = {};
	int  running = -1;
	if (fn != nullptr) running = fn(line, sizeof line);
	if (phase == 0) { g_cp_before = running > 0 ? CpSub(line) : 0; return; }
	const char* env = std::getenv("KEEL_CP");
	const char* cp  = fn == nullptr ? (g_cp_line.find("runs the command processor") != std::string::npos ? "keel?" : (g_lib == nullptr ? "n/a" : "kyty?"))
	                                : (running > 0 ? ((CpSub(line) - g_cp_before) > 0 ? "keel" : "keel-idle") : "kyty");
	std::printf("CPRAN %s cp=%s sub=%llu env=%s\n", name, cp, running > 0 ? CpSub(line) - g_cp_before : 0ull, env != nullptr ? env : "-");
}
const bool g_cp_hooked = (PsmTest::CaseHook() = &CaseNote, true);
} // namespace

int RunMain(int argc, char** argv, int (*body)(int, char**)) {
	std::setvbuf(stdout, nullptr, _IOLBF, 0);
	if (std::getenv("PSM_CONF_HEADLESS") == nullptr) [NSApplication sharedApplication];
	[NSApp setActivationPolicy:NSApplicationActivationPolicyProhibited]; // no Dock icon, no focus
	std::thread([=] {
		const int rc = body(argc, argv);
		std::fflush(stdout);
		std::fflush(stderr);
		_exit(rc); // the library's renderer threads stay as they are
	}).detach();
	CFRunLoopRun();
	return 0;
}

} // namespace Conf
