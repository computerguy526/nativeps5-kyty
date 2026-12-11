// SPDX-License-Identifier: GPL-2.0-only
// The KytyGpuApi wrapper of the capture recorder (see capRecorder.h).
#include "keel/cap/capHook.h"
#include "keel/cap/capRecorder.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

namespace Keel::Cap {

void InstallCallHooks();

namespace {

std::unique_ptr<Recorder> g_rec;
const KytyGpuApi*         g_real = nullptr;
KytyGpuApi                g_wrapped;
KytyGpuHostCallbacks      g_host_orig;
KytyGpuHostCallbacks      g_host_wrapped;
KytyGpuHostInfo           g_host_info;
void**                    g_slots      = nullptr;
uint32_t                  g_slot_count = 0;
std::vector<void*>        g_orig_slots;
int64_t                   g_frame_index = -1;
bool                      g_inited      = false;

Recorder* R() {
	return g_rec.get();
}

// ---- host callbacks (library -> host) ----
void HLog(void* user, int level, const char* message) {
	Buf b;
	b.I32(level);
	b.Str(message);
	R()->Emit(Kind::HostLog, b, true);
	g_host_orig.log(user, level, message);
}
int HAdd(void* user, int64_t equeue, uint32_t kind, int64_t ident, void* udata) {
	const int r = g_host_orig.add_gpu_event(user, equeue, kind, ident, udata);
	Buf       b;
	b.I64(equeue);
	b.U32(kind);
	b.I64(ident);
	b.U64(reinterpret_cast<uint64_t>(udata));
	b.I32(r);
	R()->Emit(Kind::HostAddEvent, b, false);
	return r;
}
int HDel(void* user, int64_t equeue, uint32_t kind, int64_t ident) {
	const int r = g_host_orig.delete_gpu_event(user, equeue, kind, ident);
	Buf       b;
	b.I64(equeue);
	b.U32(kind);
	b.I64(ident);
	b.I32(r);
	R()->Emit(Kind::HostDelEvent, b, false);
	return r;
}
void HDeliver(void* user, uint32_t kind, int64_t ident, uint64_t data) {
	Buf b;
	b.U32(kind);
	b.I64(ident);
	b.U64(data);
	R()->Emit(Kind::HostDeliver, b, true);
	g_host_orig.deliver_event(user, kind, ident, data);
}
int HQuery(void* user, uint64_t address, uint64_t* base, uint64_t* size, uint32_t* flags,
           const void** alias) {
	const int r = g_host_orig.query_memory(user, address, base, size, flags, alias);
	if (R()->WindowOpen()) {
		Buf b;
		b.U64(address);
		b.I32(r);
		b.U64(r == 0 ? *base : 0);
		b.U64(r == 0 ? *size : 0);
		b.U32(r == 0 ? *flags : 0);
		b.U8(r == 0 && alias != nullptr && *alias != nullptr ? 1 : 0);
		R()->Emit(Kind::HostQuery, b, true);
	}
	return r;
}
int HProtect(void* user, uint64_t address, uint64_t size, uint32_t watch) {
	const int r = g_host_orig.protect_guest(user, address, size, watch);
	R()->EmitSignalSafe(Kind::HostProtect, address, size, watch, 0, r);
	return r;
}
int HRunMain(void* user, void (*fn)(void*), void* arg, int wait) {
	const int r = g_host_orig.run_on_main_thread(user, fn, arg, wait);
	Buf       b;
	b.I32(wait);
	b.I32(r);
	R()->Emit(Kind::HostRunMain, b, false);
	return r;
}
uint64_t HCallGuest(void* user, uint64_t function, const uint64_t* args6) {
	const uint64_t r = g_host_orig.call_guest(user, function, args6);
	Buf            b;
	b.U64(function);
	for (int i = 0; i < 6; ++i) {
		b.U64(args6 != nullptr ? args6[i] : 0);
	}
	b.U64(r);
	R()->Emit(Kind::HostCallGuest, b, true);
	return r;
}
void HExit(void* user, int code) {
	Buf b;
	b.I32(code);
	R()->Emit(Kind::HostExit, b, false);
	g_host_orig.request_exit(user, code);
}

// ---- API table (host -> library) ----
void EmitMapEvent(Kind kind, uint64_t base, uint64_t size, uint32_t flags, bool has_alias,
                  int result, bool with_flags, bool gated) {
	Buf b;
	b.U64(base);
	b.U64(size);
	if (with_flags) {
		b.U32(flags);
	}
	if (kind == Kind::Register) {
		b.U8(has_alias ? 1 : 0);
	}
	b.I32(result);
	R()->Emit(kind, b, gated);
}

int AInit(const KytyGpuHostCallbacks* host) {
	if (host == nullptr) {
		return g_real->init(host);
	}
	g_host_orig = {};
	std::memcpy(&g_host_orig, host, std::min<size_t>(host->struct_size, sizeof(g_host_orig)));
	g_host_wrapped = g_host_orig;
	auto wrap      = [&](auto* field, auto fn) {
        if (*field != nullptr) {
            *field = fn;
        }
	};
	wrap(&g_host_wrapped.log, HLog);
	wrap(&g_host_wrapped.add_gpu_event, HAdd);
	wrap(&g_host_wrapped.delete_gpu_event, HDel);
	wrap(&g_host_wrapped.deliver_event, HDeliver);
	wrap(&g_host_wrapped.query_memory, HQuery);
	wrap(&g_host_wrapped.protect_guest, HProtect);
	wrap(&g_host_wrapped.run_on_main_thread, HRunMain);
	wrap(&g_host_wrapped.call_guest, HCallGuest);
	wrap(&g_host_wrapped.request_exit, HExit);
	g_host_info = {};
	if (g_host_orig.host_info != nullptr) {
		if (const auto* i = g_host_orig.host_info(g_host_orig.user); i != nullptr) {
			std::memcpy(&g_host_info, i, std::min<size_t>(i->struct_size, sizeof(g_host_info)));
		}
	}
	R()->SetBias(g_host_info.guest_bias);

	const int result = g_real->init(&g_host_wrapped);

	Buf b;
	b.U32(g_real->abi_version);
	b.U32(host->struct_size);
	b.U32(g_real->pointer_mode);
	b.U32(g_host_info.flags);
	b.U64(g_host_info.guest_bias);
	b.U64(g_host_info.guest_lo);
	b.U64(g_host_info.guest_hi);
	b.U32(g_host_info.host_page_size);
	b.U32(g_host_info.tracker_page_size);
	b.Str(g_real->build);
	const uint32_t n = g_real->nid_count != nullptr ? g_real->nid_count() : 0;
	b.U32(n);
	g_frame_index = -1;
	for (uint32_t i = 0; i < n; ++i) {
		const KytyGpuNidInfo* info = g_real->nid_info(i);
		b.Str(info != nullptr ? info->nid : "");
		b.Str(info != nullptr ? info->function : "");
		if (info != nullptr && info->function != nullptr &&
		    R()->Opt().frame_fn == info->function) {
			g_frame_index = i;
		}
	}
	b.I32(result);
	R()->Emit(Kind::Init, b, false);
	g_inited = result == KYTY_GPU_OK;
	if (g_inited) {
		InstallCallHooks();
	}
	return result;
}

int AStart() {
	const int r = g_real->start_graphics();
	Buf       b;
	b.I32(r);
	R()->Emit(Kind::StartGraphics, b, false);
	if (r == KYTY_GPU_OK && R()->Opt().skip == 0) {
		R()->OpenWindow();
	}
	return r;
}
void AShutdown() {
	Buf b;
	R()->Emit(Kind::Shutdown, b, false);
	g_real->shutdown();
	R()->Finish();
	g_read_hook.store(nullptr);
}
int AGuestReady() {
	const int r = g_real->guest_ready();
	Buf       b;
	b.I32(r);
	R()->Emit(Kind::GuestReady, b, false);
	return r;
}
int ARegister(uint64_t base, uint64_t size, uint32_t flags, const void* alias) {
	const int r = g_real->register_memory(base, size, flags, alias);
	R()->NoteMapEvent(Kind::Register, base, size, flags, alias);
	EmitMapEvent(Kind::Register, base, size, flags, alias != nullptr, r, true, false);
	return r;
}
int AUnregister(uint64_t base, uint64_t size) {
	const int r = g_real->unregister_memory(base, size);
	R()->NoteMapEvent(Kind::Unregister, base, size, 0, nullptr);
	EmitMapEvent(Kind::Unregister, base, size, 0, false, r, false, false);
	return r;
}
int AInvalidate(uint64_t base, uint64_t size) {
	const int r = g_real->invalidate_memory(base, size);
	EmitMapEvent(Kind::Invalidate, base, size, 0, false, r, false, true);
	return r;
}
int AProtect(uint64_t base, uint64_t size, uint32_t flags) {
	const int r = g_real->protect_memory(base, size, flags);
	R()->NoteMapEvent(Kind::Protect, base, size, flags, nullptr);
	EmitMapEvent(Kind::Protect, base, size, flags, false, r, true, false);
	return r;
}
int ADiscard(uint64_t base, uint64_t size) {
	const int r = g_real->discard_memory(base, size);
	EmitMapEvent(Kind::Discard, base, size, 0, false, r, false, true);
	return r;
}
int AHandleFault(uint64_t address, int is_write) {
	const int r = g_real->handle_fault(address, is_write);
	R()->EmitSignalSafe(Kind::Fault, address, static_cast<uint64_t>(is_write), 0, 0, r);
	return r;
}

void CopyWords(Buf* b, const KytyGpuPacket* p) {
	std::vector<uint8_t> words;
	if (p->addr != nullptr && p->dw_num != 0 && p->dw_num < (kMaxRecord / 4)) {
		words.resize(static_cast<size_t>(p->dw_num) * 4);
		if (!R()->ReadViaAlias(reinterpret_cast<uint64_t>(p->addr), words.data(), words.size())) {
			words.clear(); // not behind an alias: counts only
		}
	}
	b->U64(reinterpret_cast<uint64_t>(p->addr));
	b->U32(p->dw_num);
	b->U8(p->flags);
	b->Bytes(words.data(), static_cast<uint32_t>(words.size()));
}
int ASubmitDcb(const KytyGpuPacket* packet) {
	Buf b;
	if (R()->WindowOpen() && packet != nullptr) {
		CopyWords(&b, packet);
	}
	const int r = g_real->submit_dcb(packet);
	if (!b.Data().empty()) {
		b.I32(r);
		R()->Emit(Kind::SubmitDcb, b, true);
	}
	return r;
}
int ASubmitAcb(uint32_t queue, const KytyGpuPacket* packet) {
	Buf b;
	if (R()->WindowOpen() && packet != nullptr) {
		b.U32(queue);
		CopyWords(&b, packet);
	}
	const int r = g_real->submit_acb(queue, packet);
	if (!b.Data().empty()) {
		b.I32(r);
		R()->Emit(Kind::SubmitAcb, b, true);
	}
	return r;
}

void ReadHookFn(uint64_t addr, const void* p, uint64_t size) {
	if (Recorder* r = R(); r != nullptr) {
		r->NoteGuestRead(addr, p, size);
	}
}

} // namespace

// The caller's stack above the return address: the arguments past x7 live there, and how many is
// unknown, so a fixed number of words is copied. They are always mapped (the caller's frame and its
// callers), but a sanitizer sees them as other objects' redzones.
__attribute__((no_sanitize("address"))) static void CopyStackWords(const uint64_t* src,
                                                                     uint64_t*       dst) {
	for (int i = 0; i < 8; ++i) {
		dst[i] = src[i];
	}
}

// Called by the trampoline with the export index and the saved registers; returns the real target.
extern "C" __attribute__((used)) void* KeelCapOnCall(uint32_t index, const uint64_t* saved,
                                                     const uint64_t* stack) {
	Recorder* r = R();
	if (r != nullptr && index < g_orig_slots.size()) {
		if (r->WindowOpen()) {
			Buf b;
			b.U32(index);
			for (int i = 0; i < 8; ++i) {
				b.U64(saved[i]);
			}
			b.U64(saved[8]);
			uint64_t sw[8];
			CopyStackWords(stack, sw);
			for (int i = 0; i < 8; ++i) {
				b.U64(sw[i]);
			}
			// saved: x0-x7, x8, then (at byte 80) q0-q7; the low 64 bits of each are recorded
			for (int i = 0; i < 8; ++i) {
				b.U64(saved[10 + 2 * i]);
			}
			r->Emit(Kind::Call, b, true);
		}
		if (static_cast<int64_t>(index) == g_frame_index) {
			r->FrameMarker();
		}
		return g_orig_slots[index];
	}
	return index < g_orig_slots.size() ? g_orig_slots[index] : nullptr;
}

#if defined(__aarch64__) && defined(__APPLE__)
extern "C" void KeelCapTrampoline();
__asm__(".text\n.p2align 2\n.globl _KeelCapTrampoline\n_KeelCapTrampoline:\n"
        "stp x29, x30, [sp, #-16]!\n"
        "mov x29, sp\n"
        "sub sp, sp, #208\n"
        "stp x0, x1, [sp, #0]\n"
        "stp x2, x3, [sp, #16]\n"
        "stp x4, x5, [sp, #32]\n"
        "stp x6, x7, [sp, #48]\n"
        "str x8, [sp, #64]\n"
        "stp q0, q1, [sp, #80]\n"
        "stp q2, q3, [sp, #112]\n"
        "stp q4, q5, [sp, #144]\n"
        "stp q6, q7, [sp, #176]\n"
        "mov w0, w16\n"
        "mov x1, sp\n"
        "add x2, x29, #16\n"
        "bl _KeelCapOnCall\n"
        "mov x16, x0\n"
        "ldp x0, x1, [sp, #0]\n"
        "ldp x2, x3, [sp, #16]\n"
        "ldp x4, x5, [sp, #32]\n"
        "ldp x6, x7, [sp, #48]\n"
        "ldr x8, [sp, #64]\n"
        "ldp q0, q1, [sp, #80]\n"
        "ldp q2, q3, [sp, #112]\n"
        "ldp q4, q5, [sp, #144]\n"
        "ldp q6, q7, [sp, #176]\n"
        "add sp, sp, #208\n"
        "ldp x29, x30, [sp], #16\n"
        "br x16\n");

// uint64_t KeelCapInvoke(fn, regs[9], stack[8], d[8])
extern "C" uint64_t KeelCapInvoke(const void* fn, const uint64_t* regs, const uint64_t* stack,
                                  const uint64_t* d);
__asm__(".text\n.p2align 2\n.globl _KeelCapInvoke\n_KeelCapInvoke:\n"
        "stp x29, x30, [sp, #-16]!\n"
        "mov x29, sp\n"
        "mov x16, x0\n"
        "mov x17, x1\n"
        "sub sp, sp, #64\n"
        "ldp x9, x10, [x2, #0]\n"
        "stp x9, x10, [sp, #0]\n"
        "ldp x9, x10, [x2, #16]\n"
        "stp x9, x10, [sp, #16]\n"
        "ldp x9, x10, [x2, #32]\n"
        "stp x9, x10, [sp, #32]\n"
        "ldp x9, x10, [x2, #48]\n"
        "stp x9, x10, [sp, #48]\n"
        "ldp d0, d1, [x3, #0]\n"
        "ldp d2, d3, [x3, #16]\n"
        "ldp d4, d5, [x3, #32]\n"
        "ldp d6, d7, [x3, #48]\n"
        "ldr x8, [x17, #64]\n"
        "ldp x2, x3, [x17, #16]\n"
        "ldp x4, x5, [x17, #32]\n"
        "ldp x6, x7, [x17, #48]\n"
        "ldp x0, x1, [x17, #0]\n"
        "blr x16\n"
        "mov sp, x29\n"
        "ldp x29, x30, [sp], #16\n"
        "ret\n");

uint64_t InvokeWithRegs(const void* fn, const uint64_t regs[9], const uint64_t stack[8],
                        const uint64_t d[8]) {
	return KeelCapInvoke(fn, regs, stack, d);
}
#else
uint64_t InvokeWithRegs(const void*, const uint64_t[9], const uint64_t[8], const uint64_t[8]) {
	return ~0ull; // register-level replay needs arm64 macOS
}
#endif

Recorder* ActiveRecorder() {
	return g_rec.get();
}

void RecordMem(uint64_t addr, const void* p, uint64_t size) {
	if (g_rec != nullptr) {
		g_rec->EmitMem(addr, p, size);
	}
}

void RecordRaw(Kind kind, const uint8_t* payload, size_t n) {
	if (g_rec != nullptr) {
		g_rec->EmitRaw(kind, payload, n);
	}
}

const KytyGpuApi* WrapApi(const KytyGpuApi* real, const Options& opt, void** slots,
                          uint32_t slot_count) {
	if (real == nullptr) {
		return nullptr;
	}
	Unwrap();
	auto rec = std::make_unique<Recorder>(opt);
	if (!rec->Begin()) {
		std::fprintf(stderr, "[keel-cap] cannot open %s: capture off\n", opt.path.c_str());
		return real;
	}
	g_rec  = std::move(rec);
	g_real = real;
	g_wrapped = {};
	std::memcpy(&g_wrapped, real, std::min<size_t>(real->struct_size, sizeof(g_wrapped)));
	auto wrap = [&](auto* field, auto fn) {
		if (*field != nullptr) {
			*field = fn;
		}
	};
	wrap(&g_wrapped.init, AInit);
	wrap(&g_wrapped.start_graphics, AStart);
	wrap(&g_wrapped.shutdown, AShutdown);
	wrap(&g_wrapped.register_memory, ARegister);
	wrap(&g_wrapped.unregister_memory, AUnregister);
	wrap(&g_wrapped.invalidate_memory, AInvalidate);
	wrap(&g_wrapped.submit_dcb, ASubmitDcb);
	wrap(&g_wrapped.submit_acb, ASubmitAcb);
	wrap(&g_wrapped.handle_fault, AHandleFault);
	wrap(&g_wrapped.protect_memory, AProtect);
	wrap(&g_wrapped.guest_ready, AGuestReady);
	wrap(&g_wrapped.discard_memory, ADiscard);
	g_slots      = slots;
	g_slot_count = slot_count;
	g_read_hook.store(&ReadHookFn);
	return &g_wrapped;
}

// Installs the register-level hooks once the real init bound the exports. Separate from AInit so
// that the order is explicit: init -> bind -> hook.
void InstallCallHooks() {
#if defined(__aarch64__) && defined(__APPLE__)
	if (g_slots == nullptr || g_slot_count == 0 || !g_orig_slots.empty()) {
		return;
	}
	g_orig_slots.assign(g_slots, g_slots + g_slot_count);
	for (uint32_t i = 0; i < g_slot_count; ++i) {
		if (g_orig_slots[i] != nullptr) {
			g_slots[i] = reinterpret_cast<void*>(&KeelCapTrampoline);
		}
	}
#endif
}

void Unwrap() {
	g_read_hook.store(nullptr);
	if (g_rec != nullptr) {
		g_rec->Finish();
	}
	if (g_slots != nullptr && !g_orig_slots.empty()) {
		for (uint32_t i = 0; i < g_slot_count; ++i) {
			g_slots[i] = g_orig_slots[i];
		}
	}
	g_orig_slots.clear();
	g_slots      = nullptr;
	g_slot_count = 0;
	g_rec.reset();
	g_real = nullptr;
}

} // namespace Keel::Cap
