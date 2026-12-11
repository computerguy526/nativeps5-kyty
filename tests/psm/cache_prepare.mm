// cache_prepare <cache dir> [title id] [--list <dir>]: builds everything a cache dir's journal and list name, without a game or a
// window (work/psmetal/cache_prepare.sh builds and runs it): fills the render pipeline archive after an OS update, and tells
// what of a copied cache dir would not be ready. --list: also a pipeline list's, translated by psm_list_corpus. Exit 0: everything
// was built.
#include "graphics/psm/psm_cache_prepare.h"
#include "graphics/psm/psm_cache_run.h"
#include "graphics/psm/psm_large_mesh.h"
#include "graphics/psm/psm_pipeline.h"
#include "graphics/psm/psm_shader.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include <xxhash.h>

#import <Metal/Metal.h>

namespace Libs::Graphics::Psm {
static id<MTLDevice> g_device;
id<MTLDevice>        Device() noexcept {
	return g_device;
}
void Unsupported(const char*) {}
namespace Guard {
bool Denied(uint64_t) noexcept;
bool Denied(uint64_t) noexcept {
	return false;
}
} // namespace Guard
} // namespace Libs::Graphics::Psm

using namespace Libs::Graphics::Psm;

static bool Kernel(const ShaderModule& m) {
	auto*          d               = [MTLComputePipelineDescriptor new];
	const uint64_t threads         = uint64_t {m.refl.workgroup[0]} * m.refl.workgroup[1] * m.refl.workgroup[2];
	d.computeFunction              = m.function;
	d.maxTotalThreadsPerThreadgroup = std::clamp<uint64_t>(threads, 1, 1024);
	NSError* error                 = nil;
	return [g_device newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error] != nil;
}

static bool Warm(const ShaderModule& m) {
	m.warm = Kernel(m);
	return m.warm;
}

// A list's records and SPIR-V as psm_list_corpus leaves them (tests/psm/corpus).
static Cache::ListInput Translated(const std::string& dir) {
	Cache::ListInput in;
	(void)Cache::ReadRecords(dir + "/list.psm", in.records);
	auto why = std::make_shared<std::unordered_map<uint64_t, std::string>>();
	struct Own {
		std::vector<uint64_t> keys; // the guest key of the result, and of its forms with halved groups
		uint32_t              variant = 0;
	};
	auto own = std::make_shared<std::unordered_map<uint64_t, Own>>();
	std::ifstream index(dir + "/index.tsv");
	for (std::string line; std::getline(index, line);) {
		std::vector<std::string> f;
		for (size_t at = 0, end = 0; end != std::string::npos; at = end + 1) f.push_back(line.substr(at, (end = line.find('\t', at)) - at));
		if (f.size() < 6) continue;
		const auto guest = std::stoull(f[0], nullptr, 16);
		if (f[4] == "-") {
			(*why)[guest] = f[5];
			continue;
		}
		std::istringstream said(f[4]);
		auto&              o = (*own)[guest];
		std::string        word;
		for (size_t i = 0; said >> word; i++) {
			if (i == 1) o.variant = static_cast<uint32_t>(std::stoul(word));
			else o.keys.push_back(std::stoull(word, nullptr, 16));
		}
	}
	in.program = [dir, own](const Cache::ShaderRecord& record) -> std::optional<Cache::ListedProgram> {
		const auto it = own->find(record.guest);
		if (it == own->end()) return std::nullopt;
		char name[32];
		std::snprintf(name, sizeof(name), "/%016llx", static_cast<unsigned long long>(record.guest));
		const size_t      halved = record.stage == 5 ? LargeMesh::Halvings(record.program) : 0;
		if (halved >= it->second.keys.size()) return std::nullopt;
		std::ifstream     file(dir + name + (halved != 0 ? ".h" + std::to_string(halved) : "") + ".spv", std::ios::binary);
		const std::string bytes {std::istreambuf_iterator<char>(file), {}};
		auto              words = std::make_shared<std::vector<uint32_t>>(bytes.size() / 4);
		std::memcpy(words->data(), bytes.data(), words->size() * 4);
		if (words->empty()) return std::nullopt;
		return Cache::ListedProgram {*words, XXH3_64bits(words->data(), words->size() * 4), it->second.keys[halved], words, it->second.variant};
	};
	in.why = [why](const Cache::ShaderRecord& record) {
		const auto it = why->find(record.guest);
		return it != why->end() ? it->second : std::string("no SPIR-V of it");
	};
	return in;
}

int main(int argc, char** argv) {
	const char* list = nullptr;
	if (argc > 3 && std::strcmp(argv[argc - 2], "--list") == 0) {
		list = argv[argc - 1];
		argc -= 2;
	}
	if (argc < 2) {
		std::fprintf(stderr, "cache_prepare <cache dir> [title id] [--list <dir of psm_list_corpus>]\n");
		return 2;
	}
	@autoreleasepool {
		g_device = MTLCreateSystemDefaultDevice();
		Cache::Open(argv[1], argc > 2 ? argv[2] : "");
		if (g_device == nil || !Cache::IsOpen()) {
			return 2;
		}
		InitShaders(g_device, argv[1]);
		InitPipelines(argv[1]);
		if (list != nullptr) {
			Cache::StartPrepare(Kernel, [dir = std::string(list)] { return Translated(dir); }, Warm);
		} else {
			Cache::StartPrepare(Kernel);
		}
		(void)Cache::WaitListed(24ll * 3600 * 1000); // everything
		Cache::StopPrepare();
		SavePipelines();
		Cache::Close();
		const auto c = Cache::GetCounters();
		std::printf("prepared %llu of %llu (%llu known)\n", c.prepared, c.to_prepare, c.known);
		std::fflush(stdout);
		_exit(c.prepared == c.to_prepare ? 0 : 1);
	}
}
