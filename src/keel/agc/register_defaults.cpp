// SPDX-License-Identifier: GPL-2.0-only
// Keel AGC: sceAgcInit and the register-defaults tables (public and internal) handed to the game. Port of
// Kyty's src/libs/agc.cpp; the table data itself is Kyty's libs/agcRegisterDefaults.inc, included as is.
#include "keel/agc/macros.h"
#include "keel/agc/shader_family.h"

#include "graphics/shader/shader.h"

#include <vector>

namespace Keel::Agc {

using namespace ::Libs::Graphics;

struct RegisterDefaults {
	ShaderRegister** tbl0                = nullptr;
	ShaderRegister** tbl1                = nullptr;
	ShaderRegister** tbl2                = nullptr;
	ShaderRegister** tbl3                = nullptr;
	uint32_t         tbl0_register_count = 0;
	uint32_t         tbl1_register_count = 0;
	uint32_t         tbl2_register_count = 0;
	uint32_t         tbl3_register_count = 0;
	uint32_t*        types               = nullptr;
	uint32_t         count               = 0;
};

static_assert(offsetof(RegisterDefaults, count) == 0x38);

struct CompactRegisterDefaults {
	ShaderRegister* tbl0_regs            = nullptr;
	uint32_t        tbl0_register_count  = 0;
	const uint16_t* tbl0_pointer_offsets = nullptr;
	uint32_t        tbl0_pointer_count   = 0;
	ShaderRegister* tbl1_regs            = nullptr;
	uint32_t        tbl1_register_count  = 0;
	const uint16_t* tbl1_pointer_offsets = nullptr;
	uint32_t        tbl1_pointer_count   = 0;
	ShaderRegister* tbl2_regs            = nullptr;
	uint32_t        tbl2_register_count  = 0;
	const uint16_t* tbl2_pointer_offsets = nullptr;
	uint32_t        tbl2_pointer_count   = 0;
	ShaderRegister* tbl3_regs            = nullptr;
	uint32_t        tbl3_register_count  = 0;
	const uint16_t* tbl3_pointer_offsets = nullptr;
	uint32_t        tbl3_pointer_count   = 0;
	uint32_t*       types                = nullptr;
	uint32_t        count                = 0;
};

struct RegisterDefaultsStorage {
	RegisterDefaults             defaults;
	std::vector<ShaderRegister*> tbl0;
	std::vector<ShaderRegister*> tbl1;
	std::vector<ShaderRegister*> tbl2;
	std::vector<ShaderRegister*> tbl3;
	bool                         initialized = false;
	RegisterDefaults*            hosted      = nullptr; // nps5: the copy in guest memory
};


#include "libs/agcRegisterDefaults.inc"

static constexpr uint32_t GRAPHICS_REGISTER_DEFAULTS_MAX_VERSION      = 13;
static constexpr uint32_t GRAPHICS_REGISTER_DEFAULTS_FALLBACK_VERSION = 13;

static std::mutex g_register_defaults_mutex;

static ShaderRegister** init_register_default_pointer_table(std::vector<ShaderRegister*>* table,
                                                            ShaderRegister*               regs,
                                                            uint32_t        register_count,
                                                            const uint16_t* offsets,
                                                            uint32_t        pointer_count) {
	KEEL_AGC_EXIT_IF(table == nullptr);

	table->clear();
	if (pointer_count == 0) {
		return nullptr;
	}

	KEEL_AGC_EXIT_IF(regs == nullptr);
	KEEL_AGC_EXIT_IF(offsets == nullptr);

	table->resize(pointer_count);
	for (uint32_t i = 0; i < pointer_count; i++) {
		KEEL_AGC_EXIT_IF(offsets[i] >= register_count);
		(*table)[i] = regs + offsets[i];
	}

	return table->data();
}

// nps5 hosted memory: the game reads the tables, so they must live in guest memory, with guest
// addresses in their pointers. They are built once per version in the upper half of the AGC
// driver's memory, which the host maps (Gen5Driver::Initialize).
static void* hosted_defaults_allocate(uint64_t bytes) {
	constexpr uint64_t Base  = 0x0fe0000000ull + 0x100000ull;
	constexpr uint64_t Limit = 0x0fe0000000ull + 0x200000ull;
	static uint64_t    next  = Base;
	const auto         at    = (next + 15u) & ~uint64_t {15};
	KEEL_AGC_EXIT_IF(at + bytes > Limit);
	next = at + bytes;
	return Guest::Ptr<void>(at);
}

static ShaderRegister** hosted_defaults_table(const ShaderRegister* regs, uint32_t register_count,
                                              const uint16_t* offsets, uint32_t pointer_count) {
	if (pointer_count == 0) {
		return nullptr;
	}
	auto* copy = static_cast<ShaderRegister*>(
	    hosted_defaults_allocate(uint64_t {register_count} * sizeof(ShaderRegister)));
	std::memcpy(copy, regs, uint64_t {register_count} * sizeof(ShaderRegister));
	auto** table = static_cast<ShaderRegister**>(
	    hosted_defaults_allocate(uint64_t {pointer_count} * sizeof(ShaderRegister*)));
	for (uint32_t i = 0; i < pointer_count; i++) {
		KEEL_AGC_EXIT_IF(offsets[i] >= register_count);
		table[i] = Guest::Value(copy + offsets[i]);
	}
	return Guest::Value(table);
}

static RegisterDefaults* get_register_defaults(CompactRegisterDefaults* compact,
                                               RegisterDefaultsStorage* storage) {
	KEEL_AGC_EXIT_IF(compact == nullptr);
	KEEL_AGC_EXIT_IF(storage == nullptr);

	std::lock_guard lock(g_register_defaults_mutex);
	if (Env::Get().hosted_active()) {
		if (storage->hosted == nullptr) {
			auto* defaults =
			    static_cast<RegisterDefaults*>(hosted_defaults_allocate(sizeof(RegisterDefaults)));
			*defaults = {};
			defaults->tbl0 =
			    hosted_defaults_table(compact->tbl0_regs, compact->tbl0_register_count,
			                          compact->tbl0_pointer_offsets, compact->tbl0_pointer_count);
			defaults->tbl1 =
			    hosted_defaults_table(compact->tbl1_regs, compact->tbl1_register_count,
			                          compact->tbl1_pointer_offsets, compact->tbl1_pointer_count);
			defaults->tbl2 =
			    hosted_defaults_table(compact->tbl2_regs, compact->tbl2_register_count,
			                          compact->tbl2_pointer_offsets, compact->tbl2_pointer_count);
			defaults->tbl3 =
			    hosted_defaults_table(compact->tbl3_regs, compact->tbl3_register_count,
			                          compact->tbl3_pointer_offsets, compact->tbl3_pointer_count);
			defaults->tbl0_register_count = compact->tbl0_register_count;
			defaults->tbl1_register_count = compact->tbl1_register_count;
			defaults->tbl2_register_count = compact->tbl2_register_count;
			defaults->tbl3_register_count = compact->tbl3_register_count;
			if (compact->types != nullptr && compact->count != 0) {
				// Three words per type entry (agcRegisterDefaults.inc).
				const auto bytes = uint64_t {compact->count} * 3u * sizeof(uint32_t);
				auto*      types = static_cast<uint32_t*>(hosted_defaults_allocate(bytes));
				std::memcpy(types, compact->types, bytes);
				defaults->types = Guest::Value(types);
			}
			defaults->count = compact->count;
			storage->hosted = defaults;
		}
		return storage->hosted;
	}
	if (!storage->initialized) {
		storage->defaults.tbl0 = init_register_default_pointer_table(
		    &storage->tbl0, compact->tbl0_regs, compact->tbl0_register_count,
		    compact->tbl0_pointer_offsets, compact->tbl0_pointer_count);
		storage->defaults.tbl1 = init_register_default_pointer_table(
		    &storage->tbl1, compact->tbl1_regs, compact->tbl1_register_count,
		    compact->tbl1_pointer_offsets, compact->tbl1_pointer_count);
		storage->defaults.tbl2 = init_register_default_pointer_table(
		    &storage->tbl2, compact->tbl2_regs, compact->tbl2_register_count,
		    compact->tbl2_pointer_offsets, compact->tbl2_pointer_count);
		storage->defaults.tbl3 = init_register_default_pointer_table(
		    &storage->tbl3, compact->tbl3_regs, compact->tbl3_register_count,
		    compact->tbl3_pointer_offsets, compact->tbl3_pointer_count);
		storage->defaults.tbl0_register_count = compact->tbl0_register_count;
		storage->defaults.tbl1_register_count = compact->tbl1_register_count;
		storage->defaults.tbl2_register_count = compact->tbl2_register_count;
		storage->defaults.tbl3_register_count = compact->tbl3_register_count;
		storage->defaults.types               = compact->types;
		storage->defaults.count               = compact->count;
		storage->initialized                  = true;
	}

	return &storage->defaults;
}

static uint32_t normalize_register_defaults_version(uint32_t ver) {
	return ver <= GRAPHICS_REGISTER_DEFAULTS_MAX_VERSION
	           ? ver
	           : GRAPHICS_REGISTER_DEFAULTS_FALLBACK_VERSION;
}

static RegisterDefaults* get_public_register_defaults(uint32_t ver) {
	static RegisterDefaultsStorage storage[GRAPHICS_REGISTER_DEFAULTS_MAX_VERSION + 1] = {};
	const auto                     index = normalize_register_defaults_version(ver);
	return get_register_defaults(g_agc_public_reg_defaults_by_version[index], &storage[index]);
}


static RegisterDefaults* get_internal_register_defaults(uint32_t ver) {
	static RegisterDefaultsStorage storage[GRAPHICS_REGISTER_DEFAULTS_MAX_VERSION + 1] = {};
	const auto                     index = normalize_register_defaults_version(ver);
	return get_register_defaults(g_agc_internal_reg_defaults_by_version[index], &storage[index]);
}


int AgcInit(uint32_t* state, uint32_t ver) {


	if (ver > GRAPHICS_REGISTER_DEFAULTS_MAX_VERSION) {
		KEEL_AGC_ERR( "\t unsupported version %u\n", ver);
	}

	Env::Get().on_agc_init(ver); // the host passes the version on to the command processor

	return OK;
}

void* AgcGetRegisterDefaults2(uint32_t ver) {

	if (ver > GRAPHICS_REGISTER_DEFAULTS_MAX_VERSION) {
		KEEL_AGC_ERR( "\t unsupported version %u\n", ver);
	}
	return get_public_register_defaults(ver);
}

void* AgcGetRegisterDefaults2Internal(uint32_t ver) {

	if (ver > GRAPHICS_REGISTER_DEFAULTS_MAX_VERSION) {
		KEEL_AGC_ERR( "\t unsupported version %u\n", ver);
	}
	return get_internal_register_defaults(ver);
}

} // namespace Keel::Agc
