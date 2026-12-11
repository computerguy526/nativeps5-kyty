// What a depth pre-pass has hidden (psm_seen.h), CPU only: which of its instances is which of a later draw's.

#include "graphics/psm/psm_seen.h"
#include "psm_test.h"

#include <vector>

using namespace Libs::Graphics::Psm::Seen;

using Hashes = std::vector<uint64_t>;

PSM_TEST(an_instance_is_found_by_its_mesh_and_matrix) {
	Table      table;
	const Mesh a {0x1000, 30, 0}, b {0x2000, 30, 0}, based {0x1000, 30, 4};
	PSM_CHECK(table.Empty());
	PSM_EQ(table.Add(a, 7, Hashes {11}).value(), 0u);
	PSM_EQ(table.Add(a, 7, Hashes {12}).value(), 1u);
	PSM_EQ(table.Add(b, 8, Hashes {11}).value(), 2u);
	PSM_EQ(table.Find(a, Hashes {12}).value(), 1u);
	PSM_EQ(table.Find(a, Hashes {99, 11}).value(), 0u); // one of its buffers holds it
	PSM_CHECK(!table.Find(a, Hashes {12, 11}));        // two say two things
	PSM_EQ(table.Find(a, Hashes {12, 12}).value(), 1u);
	PSM_EQ(table.Find(b, Hashes {11}).value(), 2u);
	PSM_CHECK(!table.Find(b, Hashes {12}) && !table.Find(based, Hashes {11}) && !table.Find(a, Hashes {}));
	// Whole words of marks: 10 triangles take 12.
	PSM_EQ(table.Entries()[1].base, 12u);
	PSM_EQ(table.Entries()[1].triangles, 10u);
	PSM_EQ(table.Entries()[2].indices, 8u);
	PSM_EQ(table.Triangles(), 36u);
	table.Clear();
	PSM_CHECK(table.Empty() && !table.Find(a, Hashes {12}) && table.Triangles() == 0);
}

PSM_TEST(the_same_instance_twice_is_one) {
	Table      table;
	const Mesh a {0x1000, 30, 0};
	PSM_EQ(table.Add(a, 7, Hashes {11, 21}).value(), 0u);
	PSM_EQ(table.Add(a, 7, Hashes {11, 21}).value(), 0u);
	PSM_EQ(table.Entries().size(), 1u);
}

// A buffer that holds the same for two instances does not tell them apart; the other one still does.
PSM_TEST(what_two_instances_share_says_nothing) {
	Table      table;
	const Mesh a {0x1000, 30, 0};
	PSM_EQ(table.Add(a, 7, Hashes {5, 21}).value(), 0u);
	PSM_EQ(table.Add(a, 7, Hashes {5, 22}).value(), 1u);
	PSM_CHECK(!table.Find(a, Hashes {5}));
	PSM_EQ(table.Find(a, Hashes {5, 22}).value(), 1u);
	PSM_EQ(table.Find(a, Hashes {21}).value(), 0u);
}

PSM_TEST(a_mesh_drawn_without_its_numbers_is_not_found) {
	Table      table;
	const Mesh a {0x1000, 30, 0}, b {0x2000, 30, 0};
	PSM_CHECK(table.Add(a, 7, Hashes {11}) && table.Add(b, 7, Hashes {11}));
	table.Miss(a);
	PSM_CHECK(!table.Find(a, Hashes {11}) && table.Find(b, Hashes {11}));
	table.Clear();
	PSM_CHECK(table.Add(a, 7, Hashes {11}) && table.Find(a, Hashes {11}));
}

PSM_TEST(there_is_an_end_to_it) {
	Table      table;
	const Mesh big {0x1000, (MostTriangles - 4) * 3, 0}, small {0x2000, 12, 0}, none {0x3000, 2, 0};
	PSM_CHECK(!table.Add(none, 7, Hashes {1}) && !table.Add(small, 7, Hashes {}));
	PSM_CHECK(table.Add(big, 7, Hashes {1}) && table.Add(small, 7, Hashes {2}) && !table.Add(small, 7, Hashes {3}));
	table.Clear();
	for (uint32_t i = 0; i < MostEntries; i++) PSM_CHECK(table.Add(small, 7, Hashes {i}).has_value());
	PSM_CHECK(!table.Add(small, 7, Hashes {MostEntries}));
}

PSM_TEST(the_buffers_of_64_bytes_an_instance) {
	using Value = Libs::Graphics::ShaderRecompiler::IR::DescriptorValue;
	const auto sharp = [](uint64_t address, uint32_t stride, uint32_t records) {
		Value v;
		v.dwords      = {static_cast<uint32_t>(address), static_cast<uint32_t>(address >> 32u) | (stride << 16u), records, 0, 0, 0, 0, 0};
		v.dword_count = 4;
		return v;
	};
	const std::vector<Value> buffers {sharp(0x502002400, 1, 256), sharp(0x50bd63c00, 16, 12), sharp(0x10000, 0, 192), sharp(0x50bd63c00, 64, 3), sharp(0x20000, 16, 13), sharp(0, 16, 12)};
	std::array<uint64_t, MostArrays> out {};
	PSM_EQ(MatrixArrays(buffers, 3, out), 2u);
	PSM_EQ(out[0], 0x50bd63c00u);
	PSM_EQ(out[1], 0x10000u);
	PSM_EQ(MatrixArrays(buffers, 4, out), 1u); // (the 256 bytes of something else: a guess, its content decides)
	PSM_EQ(MatrixArrays(buffers, 5, out), 0u);
	const std::vector<Value> many {sharp(0x1000, 64, 1), sharp(0x2000, 64, 1), sharp(0x3000, 64, 1), sharp(0x4000, 64, 1), sharp(0x5000, 64, 1)};
	PSM_EQ(MatrixArrays(many, 1, out), MostArrays);
}

PSM_TEST(a_matrix_has_a_fourth_column) {
	const auto looks = [](std::array<float, 16> m) { return LooksLikeMatrix(reinterpret_cast<const uint8_t*>(m.data())); };
	std::array<float, 16> m {-0.26f, 0, -0.97f, 0, 0, 1, 0, -0.0f, 0.97f, 0, -0.26f, 0, 4.4f, 5, -8.2f, 1};
	PSM_CHECK(looks(m));
	for (const int i: {3, 7, 11}) {
		auto other = m;
		other[i]   = 1e-40f;
		PSM_CHECK(!looks(other));
	}
	m[15] = 0;
	PSM_CHECK(!looks(m));
	const uint32_t numbers[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
	PSM_CHECK(!LooksLikeMatrix(reinterpret_cast<const uint8_t*>(numbers)));
}

PSM_TEST_MAIN()
