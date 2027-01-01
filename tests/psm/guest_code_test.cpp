// psm-src: src/graphics/psm/psm_guest_code.cpp
// psm-src: src/graphics/psm/psm_cache.cpp
// psm-src: src/graphics/psm/psm_cache_run.cpp
// psm-src: src/graphics/psm/psm_segptr.cpp
// psm-src: src/graphics/host_gpu/renderer/pipeline/shaderPrecompile.cpp
// psm-flags: -DXXH_INLINE_ALL -Wno-invalid-offsetof -lzstd -L/opt/homebrew/lib -I/opt/homebrew/include
// The guest-code journal (psm_guest_code.h): guest programs recorded in the player's cache folder, zstd-packed, found again by the
// guest identity a journal record names them by, so that a prepare run can translate them with other codegen words. No recompiler,
// no GPU: synthetic code words.

#include "graphics/psm/psm_cache_run.h"
#include "graphics/psm/psm_guest_code.h"
#include "graphics/shader/shader.h"
#include "psm_test.h"

#include <filesystem>
#include <fstream>
#include <unistd.h>

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;
namespace fs = std::filesystem;

namespace {

fs::path Dir(const char* name) {
	static const auto root = fs::temp_directory_path() / ("psm-guest-code-" + std::to_string(getpid()));
	auto              dir  = root / name;
	fs::remove_all(dir);
	fs::create_directories(dir);
	return dir;
}

// A program of `words` code words with the structure of real code (repeated words), and stage inputs of the stored size.
ShaderJournal::Source Program(ShaderJournal::Kind kind, uint32_t words, uint32_t seed) {
	ShaderJournal::Source s;
	s.stage           = kind == ShaderJournal::Kind::Compute ? static_cast<uint32_t>(ShaderType::Compute)
	                    : kind == ShaderJournal::Kind::Pixel ? static_cast<uint32_t>(ShaderType::Pixel)
	                                                          : static_cast<uint32_t>(ShaderType::Vertex);
	s.kind            = kind;
	s.hash            = 0x1000 + seed;
	s.user_data_count = 12;
	s.wave_size       = 64;
	s.user_data_base  = 8;
	s.static_state    = {1, 2, seed};
	for (uint32_t i = 0; i < words; i++) s.code.push_back(0xbf800000u + (i * 7 + seed) % 61u);
	s.code_size  = static_cast<uint32_t>(s.code.size());
	s.input_info = std::vector<uint8_t>(96, static_cast<uint8_t>(seed));
	return s;
}

uint64_t GuestOf(const ShaderJournal::Source& s, uint32_t cursor, const std::vector<uint8_t>& spec) {
	return Cache::GuestShader(s.stage, s.hash, s.user_data_count, s.code_size, s.wave_size, s.user_data_base, cursor, s.static_state, spec);
}

Cache::ShaderRecord RecordOf(uint64_t guest, uint32_t stage) {
	return {guest, guest ^ 0xff, stage, 0, 0};
}

} // namespace

PSM_TEST(a_packed_source_reads_back_and_is_smaller) {
	const auto path = Dir("pack") / "t.guest";
	ShaderJournal::Settings settings;
	settings.path              = path;
	settings.identity          = {'t', 'e', 's', 't'};
	settings.compress          = true;
	settings.background_writer = false;
	const std::vector<uint8_t> spec {1, 2, 3, 4};
	{
		ShaderJournal journal(settings);
		auto          a = Program(ShaderJournal::Kind::Pixel, 4000, 1);
		journal.Record(a, 3, spec);
		journal.Record(a, 4, spec); // a second permutation of the same program: no second source
		journal.Record(Program(ShaderJournal::Kind::Compute, 3000, 2), 0, spec);
		PSM_CHECK(journal.Flush());
		const auto stats = journal.GetStats();
		PSM_EQ(stats.recorded_sources, uint64_t {2});
		PSM_EQ(stats.recorded_entries, uint64_t {3});
		PSM_CHECK(stats.source_file_bytes * 2 < stats.source_raw_bytes); // (the packed form is the smaller one)
	}
	ShaderJournal again(settings);
	PSM_EQ(again.Sources().size(), size_t {2});
	PSM_EQ(again.Entries().size(), size_t {3});
	const auto a = Program(ShaderJournal::Kind::Pixel, 4000, 1);
	PSM_CHECK(again.Sources()[0].code == a.code);
	PSM_CHECK(again.Sources()[0].input_info == a.input_info);
	PSM_CHECK(again.Sources()[0].static_state == a.static_state);
	PSM_CHECK(again.Sources()[1].kind == ShaderJournal::Kind::Compute);
	PSM_CHECK(again.Entries()[1].push_data_cursor == 4 && again.Entries()[1].specialization == spec);
	PSM_CHECK(again.GetStats().source_raw_bytes > again.GetStats().source_file_bytes);
	// A file in the plain form (Kyty's own journals) is read as before, and the two forms can follow each other.
	auto plain         = settings;
	plain.path         = Dir("plain") / "t.guest";
	plain.compress     = false;
	{
		ShaderJournal journal(plain);
		journal.Record(a, 3, spec);
		PSM_CHECK(journal.Flush());
	}
	plain.compress = true;
	{
		ShaderJournal journal(plain);
		journal.Record(Program(ShaderJournal::Kind::Vertex, 100, 9), 0, spec);
		PSM_CHECK(journal.Flush());
	}
	ShaderJournal both(plain);
	PSM_EQ(both.Sources().size(), size_t {2});
	PSM_CHECK(both.Sources()[0].code == a.code && both.Sources()[1].code == Program(ShaderJournal::Kind::Vertex, 100, 9).code);
}

PSM_TEST(a_damaged_packed_tail_keeps_the_intact_programs) {
	const auto path = Dir("damaged") / "t.guest";
	ShaderJournal::Settings settings;
	settings.path              = path;
	settings.identity          = {'t'};
	settings.compress          = true;
	settings.background_writer = false;
	{
		ShaderJournal journal(settings);
		journal.Record(Program(ShaderJournal::Kind::Pixel, 500, 1), 0, {});
		journal.Record(Program(ShaderJournal::Kind::Pixel, 500, 2), 0, {});
		PSM_CHECK(journal.Flush());
	}
	const auto size = fs::file_size(path);
	fs::resize_file(path, size - 7); // (killed in a write)
	ShaderJournal again(settings);
	PSM_EQ(again.Sources().size(), size_t {2});
	PSM_EQ(again.Entries().size(), size_t {1}); // (the second one's permutation record was cut)
	PSM_CHECK(again.GetStats().damaged_bytes > 0);
}

PSM_TEST(a_record_names_its_program_by_the_guest_identity) {
	const auto dir = Dir("find");
	Cache::Open(dir.string(), "T");
	const std::vector<uint8_t> spec_a {9, 9}, spec_b {7};
	const auto                 ps = Program(ShaderJournal::Kind::Pixel, 800, 3), cs = Program(ShaderJournal::Kind::Compute, 600, 4);
	GuestCode::Record(ps, 5, spec_a);
	GuestCode::Record(ps, 6, spec_b);
	GuestCode::Record(cs, 0, spec_a);
	PSM_CHECK(GuestCode::Has(ps)); // (code and inputs once)
	GuestCode::Flush();
	const auto path = Cache::TitleFile(".guest");
	PSM_CHECK(fs::exists(path));
	GuestCode::Programs programs(path);
	PSM_CHECK(programs.Usable());
	PSM_EQ(programs.GetSizes().sources, uint64_t {2});
	PSM_EQ(programs.GetSizes().permutations, uint64_t {3});
	const auto a = programs.Find(RecordOf(GuestOf(ps, 5, spec_a), ps.stage));
	PSM_CHECK(a.has_value() && !a->counting && a->source->code == ps.code && a->entry->push_data_cursor == 5 && a->entry->specialization == spec_a);
	const auto b = programs.Find(RecordOf(GuestOf(ps, 6, spec_b), ps.stage));
	PSM_CHECK(b.has_value() && b->source == a->source && b->entry->push_data_cursor == 6); // (one program, its permutations)
	PSM_CHECK(programs.Find(RecordOf(GuestOf(cs, 0, spec_a), cs.stage)).has_value());
	PSM_CHECK(!programs.Find(RecordOf(GuestOf(ps, 7, spec_a), ps.stage)).has_value()); // another cursor: not recorded
	PSM_CHECK(!programs.Find(RecordOf(0x1234, ps.stage)).has_value());
	// The pixel program with its mip statistics is the plain program's twin.
	const auto twin = programs.Find(RecordOf(GuestOf(ps, 5, spec_a) ^ Cache::CountingTwin, ps.stage));
	PSM_CHECK(twin.has_value() && twin->counting && twin->source == a->source);
	PSM_CHECK(!programs.Find(RecordOf(GuestOf(cs, 0, spec_a) ^ Cache::CountingTwin, cs.stage)).has_value()); // (a pixel stage's only)
	PSM_CHECK(programs.Describe(path).find("2 programs, 3 permutations") != std::string::npos);
	Cache::Close();
}

PSM_TEST(no_file_or_another_build_gives_nothing) {
	GuestCode::Programs none(Dir("none") / "absent.guest");
	PSM_CHECK(!none.Usable());
	PSM_CHECK(!none.Find(RecordOf(1, 1)).has_value());
	PSM_EQ(none.GetSizes().sources, uint64_t {0});
	// A file of another identity (stage inputs of other sizes) is not read.
	const auto path = Dir("other") / "t.guest";
	{
		ShaderJournal::Settings settings;
		settings.path              = path;
		settings.identity          = {'x', 'y'};
		settings.background_writer = false;
		ShaderJournal journal(settings);
		journal.Record(Program(ShaderJournal::Kind::Pixel, 100, 1), 0, {});
		PSM_CHECK(journal.Flush());
	}
	PSM_CHECK(!GuestCode::Programs(path).Usable());
}

PSM_TEST(capture_follows_the_cache_and_the_word) {
	// On by default, and only where the cache is open (an earlier case may have left it open).
	PSM_CHECK(GuestCode::CaptureOn() == Cache::IsOpen());
}

PSM_TEST_MAIN()
