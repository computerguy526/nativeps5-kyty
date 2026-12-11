// SPDX-License-Identifier: GPL-2.0-only
// cpdiff: two keel-cpops streams (shadow.h text format) or two other text digests -> the first difference, decoded.
//   cpdiff <a> <b>        exit 0 equal, 1 different, 2 usage / unreadable
// Op streams ("keel-cpops v1" first line) are compared item by item with the canonical comparator (field named, both ops printed);
// any other text file pair (for example "keel-digest v1") is compared line by line and the first differing line is shown.
#include "keel/cp/shadow.h"

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace Keel::Cp::shadow;

static bool ReadLines(const char* path, std::vector<std::string>* out) {
	std::ifstream f(path);
	if (!f) return false;
	std::string l;
	while (std::getline(f, l)) out->push_back(l);
	return true;
}

int main(int argc, char** argv) {
	if (argc != 3) { std::fprintf(stderr, "usage: cpdiff <a> <b>\n"); return 2; }
	std::vector<std::string> la, lb;
	if (!ReadLines(argv[1], &la)) { std::fprintf(stderr, "cpdiff: cannot read %s\n", argv[1]); return 2; }
	if (!ReadLines(argv[2], &lb)) { std::fprintf(stderr, "cpdiff: cannot read %s\n", argv[2]); return 2; }
	const bool ops = !la.empty() && la[0] == kStreamMagic && !lb.empty() && lb[0] == kStreamMagic;
	if (ops) {
		std::vector<Item> a, b;
		for (int side = 0; side < 2; side++) {
			const auto& lines = side == 0 ? la : lb;
			auto& items = side == 0 ? a : b;
			for (size_t i = 1; i < lines.size(); i++) {
				if (lines[i].empty() || lines[i][0] == '#') continue;
				Item it;
				if (!ParseLine(lines[i], &it)) { std::fprintf(stderr, "cpdiff: %s line %zu: malformed: %s\n", argv[1 + side], i + 1, lines[i].c_str()); return 2; }
				items.push_back(it);
			}
		}
		const FirstDiff d = CompareStreams(a, b);
		if (d.equal) { std::printf("equal: %zu items\n", a.size()); return 0; }
		std::printf("first difference: %s\n", d.text.c_str());
		return 1;
	}
	if (!la.empty() && !lb.empty() && la[0] != lb[0]) std::printf("note: first lines differ (%s | %s), comparing as text\n", la[0].c_str(), lb[0].c_str());
	const size_t n = la.size() < lb.size() ? la.size() : lb.size();
	for (size_t i = 0; i < n; i++)
		if (la[i] != lb[i]) { std::printf("first difference at line %zu:\n  a: %s\n  b: %s\n", i + 1, la[i].c_str(), lb[i].c_str()); return 1; }
	if (la.size() != lb.size()) { std::printf("a has %zu lines, b has %zu\n", la.size(), lb.size()); return 1; }
	std::printf("equal: %zu lines\n", la.size());
	return 0;
}
