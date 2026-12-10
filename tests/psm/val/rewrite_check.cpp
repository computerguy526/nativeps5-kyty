// rewrite_check: the SPIR-V rewrites of psm_shaderval, CPU only (no graphics API).
//   rewrite_check <out dir> module.spv...   writes the rewritten modules (then: spirv-val each)
#include "shader_iface.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iterator>

int main(int argc, char** argv) {
	int refused = 0, changed = 0;
	for (int i = 2; i < argc; i++) {
		std::ifstream         in(argv[i], std::ios::binary);
		std::string           bytes((std::istreambuf_iterator<char>(in)), {});
		std::vector<uint32_t> w(bytes.size() / 4);
		std::memcpy(w.data(), bytes.data(), w.size() * 4);
		const auto  before = w.size();
		const auto  f      = val::Parse(w);
		std::string error, name = argv[i];
		name = name.substr(name.find_last_of('/') + 1);
		if (f.model == 0 && val::CaptureVertex(w, 57, 48).stride == 0) std::printf("%s: no vertex capture\n", name.c_str());
		if (f.model == 5 && val::CaptureCompute(w, 57, 2, f.local[0] * f.local[1] * f.local[2]) == 0) std::printf("%s: no stores captured\n", name.c_str());
		if (!val::LimitLoops(w, 256, error)) {
			std::printf("%s: refused: %s\n", name.c_str(), error.c_str());
			refused++;
			continue;
		}
		changed += w.size() != before ? 1 : 0;
		std::ofstream out(std::string(argv[1]) + "/" + name, std::ios::binary);
		out.write(reinterpret_cast<const char*>(w.data()), std::streamsize(w.size() * 4));
	}
	std::printf("%d modules, %d rewritten, %d refused\n", argc - 2, changed, refused);
	return 0;
}
