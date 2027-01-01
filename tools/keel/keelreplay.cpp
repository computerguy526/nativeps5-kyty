// SPDX-License-Identifier: GPL-2.0-only
// keelreplay: headless replay of a Keel capture into a GPU library.
//   keelreplay info   <capture>                  header, record counts, frames
//   keelreplay list   <capture> [max]            one line per record
//   keelreplay replay <capture> <library.dylib> [--app0 DIR] [--stop]   feed the library
// Captures are game data: keep them out of git. The library must start headless (see capReplay.h).
#include "keel/cap/capReplay.h"

#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <thread>

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace Keel::Cap;

static int Info(const char* path, bool list, uint64_t max) {
	Reader r;
	if (!r.LoadFile(path)) {
		std::fprintf(stderr, "%s: %s\n", path, r.Error().c_str());
		return 2;
	}
	std::printf("keel capture v%u, ABI %u.%u, frames %u skip %u, created %" PRIu64 "\n",
	            r.Hdr().version, r.Hdr().abi >> 16, r.Hdr().abi & 0xffff, r.Hdr().frames,
	            r.Hdr().skip, r.Hdr().created_unix);
	uint64_t counts[32] = {}, n = 0, bytes = 0;
	Record   rec;
	while (r.Next(&rec)) {
		++n;
		const auto k = static_cast<uint16_t>(rec.kind);
		if (k < 32) {
			++counts[k];
		}
		bytes += rec.payload.size();
		if (list && (max == 0 || n <= max)) {
			std::printf("%8" PRIu64 " t%-4u %-14s %zu bytes\n", n, rec.thread, KindName(k),
			            rec.payload.size());
		}
	}
	if (!list) {
		for (unsigned k = 1; k < 32; ++k) {
			if (counts[k] != 0) {
				std::printf("  %-14s %" PRIu64 "\n", KindName(static_cast<uint16_t>(k)), counts[k]);
			}
		}
	}
	std::printf("%" PRIu64 " records, %" PRIu64 " payload bytes%s\n", n, bytes,
	            r.Truncated() ? (", TRUNCATED: " + r.Error()).c_str() : "");
	return r.Truncated() ? 1 : 0;
}

int main(int argc, char** argv) {
	if (argc >= 3 && std::strcmp(argv[1], "info") == 0) {
		return Info(argv[2], false, 0);
	}
	if (argc >= 3 && std::strcmp(argv[1], "list") == 0) {
		return Info(argv[2], true, argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 0);
	}
	if (argc >= 4 && std::strcmp(argv[1], "replay") == 0) {
		ReplayOptions opt;
		for (int i = 4; i < argc; ++i) {
			if (std::strcmp(argv[i], "--app0") == 0 && i + 1 < argc) {
				opt.app0 = argv[++i];
			} else if (std::strcmp(argv[i], "--stop") == 0) {
				opt.stop_on_error = true;
			}
		}
		Reader r;
		if (!r.LoadFile(argv[2])) {
			std::fprintf(stderr, "%s: %s\n", argv[2], r.Error().c_str());
			return 2;
		}
		void* lib = dlopen(argv[3], RTLD_NOW | RTLD_LOCAL);
		if (lib == nullptr) {
			std::fprintf(stderr, "dlopen: %s\n", dlerror());
			return 2;
		}
		auto get = reinterpret_cast<KytyGpuGetApiFn>(dlsym(lib, "KytyGpuGetApi"));
		const KytyGpuApi* api = get != nullptr ? get(r.Hdr().abi) : nullptr;
		if (api == nullptr) {
			std::fprintf(stderr, "%s has no KytyGpuGetApi for ABI %u.%u\n", argv[3],
			             r.Hdr().abi >> 16, r.Hdr().abi & 0xffff);
			return 2;
		}
		ReplayStats st;
		if (SkipAllCallsFromEnv(std::getenv("KEEL_REPLAY_MAIN_QUEUE"))) {
			// The library's window loop runs on the process main thread (SDL needs it): Replay runs on
			// a worker and this thread serves the main queue until the worker is done.
			opt.run_on_main = &DispatchOnMainQueue;
			std::thread worker([&] {
				const int rc = Replay(r, api, opt, &st);
				std::fputs(FormatStats(st).c_str(), stdout);
				std::fflush(stdout);
				std::_Exit(rc);
			});
			worker.detach();
			dispatch_main();
		}
		const int   rc = Replay(r, api, opt, &st);
		std::fputs(FormatStats(st).c_str(), stdout);
		return rc;
	}
	std::fprintf(stderr,
	             "usage: keelreplay info|list <capture> [max]\n"
	             "       keelreplay replay <capture> <library.dylib> [--app0 DIR] [--stop]\n");
	return 2;
}
