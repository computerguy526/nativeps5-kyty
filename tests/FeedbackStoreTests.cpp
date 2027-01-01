// nps5 foliage feedback-store detector (graphics/host_gpu/renderer/feedbackStore.h). CPU only.
#include "graphics/host_gpu/renderer/feedbackStore.h"

#include <cstdio>
#include <vector>

static int g_failed = 0;
#define CHECK(cond)                                                       \
	do {                                                                  \
		if (!(cond)) {                                                    \
			std::printf("FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
			g_failed++;                                                   \
		}                                                                 \
	} while (0)

namespace F = Libs::Graphics::FeedbackStore;
namespace D = Libs::Graphics::ShaderRecompiler::Decoder;

static D::Instruction Inst(D::Opcode op, bool glc) {
	D::Instruction i;
	i.opcode = op;
	i.glc    = glc;
	return i;
}

// MUBUF dword pair: encoding 111000, op (7+1 bits), glc bit 14; dword1: vaddr v0, vdata v1, srsrc s[4:7].
static void Mubuf(std::vector<uint32_t>& code, uint32_t op, bool glc) {
	code.push_back((0x38u << 26u) | ((op & 0x7fu) << 18u) | (((op >> 7u) & 1u) << 25u) | (glc ? 1u << 14u : 0u) | (1u << 12u));
	code.push_back((1u << 8u) | (1u << 16u));
}

int main() {
	// the wind pattern: UMAX, glc = 0
	{
		std::vector<D::Instruction> p {Inst(D::Opcode::BUFFER_LOAD_DWORD, false), Inst(D::Opcode::BUFFER_ATOMIC_UMAX, false)};
		const auto f = F::Scan(true, p);
		CHECK(f.Any() && f.atomics == 1 && f.max == 1);
	}
	// negative controls
	{
		// the result is returned (glc = 1): the program uses it, not a store
		std::vector<D::Instruction> p {Inst(D::Opcode::BUFFER_ATOMIC_UMAX, true)};
		CHECK(!F::Scan(true, p).Any());
		// not a vertex program
		std::vector<D::Instruction> q {Inst(D::Opcode::BUFFER_ATOMIC_UMAX, false)};
		CHECK(!F::Scan(false, q).Any());
		// plain loads / stores, cache invalidates right after the atomic range
		std::vector<D::Instruction> r {Inst(D::Opcode::BUFFER_LOAD_DWORD, false), Inst(D::Opcode::BUFFER_STORE_DWORD, false),
		                               Inst(D::Opcode::BUFFER_GL0_INV, false), Inst(D::Opcode::TBUFFER_STORE_FORMAT_XYZW, false)};
		CHECK(!F::Scan(true, r).Any());
		CHECK(!F::Scan(true, {}).Any());
	}
	// range ends: SWAP and FMAX count; ADD counts as a store but not as max
	{
		std::vector<D::Instruction> p {Inst(D::Opcode::BUFFER_ATOMIC_SWAP, false), Inst(D::Opcode::BUFFER_ATOMIC_FMAX, false),
		                               Inst(D::Opcode::BUFFER_ATOMIC_ADD, false)};
		const auto f = F::Scan(true, p);
		CHECK(f.atomics == 3 && f.max == 1);
	}
	// through the decoder: hand-assembled words
	{
		std::vector<uint32_t> code;
		Mubuf(code, 0x38u, false); // buffer_atomic_umax, no return
		Mubuf(code, 0x38u, true);  // buffer_atomic_umax glc (returns): not counted
		Mubuf(code, 0x32u, false); // buffer_atomic_add, no return
		code.push_back(0xBF810000u); // s_endpgm
		D::Program prog;
		D::DecodeProgram(code, prog);
		uint32_t umax = 0;
		for (const auto& i: prog.instructions) umax += i.opcode == D::Opcode::BUFFER_ATOMIC_UMAX;
		CHECK(umax == 2); // both decoded as UMAX
		const auto f = F::Scan(true, prog.instructions);
		CHECK(f.atomics == 2);
		CHECK(f.max == 1);
		CHECK(!F::Scan(false, prog.instructions).Any());
	}
	std::printf(g_failed ? "FEEDBACK STORE: %d FAILED\n" : "FEEDBACK STORE OK\n", g_failed);
	return g_failed != 0;
}
