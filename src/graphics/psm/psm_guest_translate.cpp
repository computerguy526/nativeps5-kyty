// psmetal: the guest-code journal's programs translated again (psm_guest_code.h PrepareLoader), with this process's codegen words.

#include "graphics/psm/psm_guest_code.h"
#include "graphics/psm/psm_cache_run.h"
#include "graphics/psm/psm_program.h"
#include "graphics/psm/psm_spirv.h"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace Libs::Graphics::Psm::GuestCode {

namespace {
int Word(const char* name, int fallback) {
	const char* v = std::getenv(name);
	return v != nullptr && *v != 0 ? std::atoi(v) : fallback;
}
} // namespace

Cache::ListLoader PrepareLoader() {
	const bool run = Word("KYTY_PIPELINE_LIST_PREPARE", 0) != 0;
	if (!Cache::IsOpen() || Word("NPS5_PSM_PREPARE_GUEST", run ? 1 : 0) == 0) {
		return {};
	}
	return [] {
		Cache::ListInput out;
		const auto       path = Cache::TitleFile(".guest");
		auto             programs = std::make_shared<Programs>(path);
		if (!programs->Usable()) {
			std::fprintf(stderr, "[psm] cache: guest code: none in %s (a session with KYTY_JOURNAL_GUEST_CODE=1 records it)\n", path.c_str());
			return out;
		}
		std::fprintf(stderr, "%s\n", programs->Describe(path).c_str());
		struct Refused {
			std::mutex                                mutex;
			std::unordered_map<uint64_t, std::string> why;
		};
		auto refused = std::make_shared<Refused>();
		out.program  = [programs, refused](const Cache::ShaderRecord& record) -> std::optional<Cache::ListedProgram> {
            const auto found = programs->Find(record);
            if (!found.has_value()) {
                return std::nullopt;
            }
            {
                std::scoped_lock lock(refused->mutex);
                if (refused->why.contains(record.guest)) {
                    return std::nullopt;
                }
            }
            std::string why;
            auto        program = PrepareProgram(*found->source, *found->entry, why, found->counting);
            if (program == nullptr || (found->counting && program->info.bindings.mip_stats_count == 0)) {
                std::scoped_lock lock(refused->mutex);
                refused->why.emplace(record.guest, program == nullptr ? std::move(why) : std::string(Cache::NotNeeded));
                return std::nullopt;
            }
            const uint32_t variant = program->info.info.uses_bvh && program->stage == ShaderType::Compute && RayNodeLimit() != 0
                                         ? static_cast<uint32_t>(Cache::VariantRayLimit)
                                         : 0u;
            return Cache::ListedProgram {program->spirv, program->id, program->guest_key, program, variant};
		};
		out.why = [programs, refused](const Cache::ShaderRecord& record) -> std::string {
			std::scoped_lock lock(refused->mutex);
			const auto       it = refused->why.find(record.guest);
			return it != refused->why.end() ? it->second : programs->Find(record).has_value() ? "guest code not translated" : "not in the guest-code journal";
		};
		return out;
	};
}

} // namespace Libs::Graphics::Psm::GuestCode
