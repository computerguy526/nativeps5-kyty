// nps5 shmem16: KYTY_DRIVER_CACHE_PERSIST_MAP file mapping + validation (driverCachePersistMap.h).
// Synthetic cache files only, no GPU.
#include "graphics/host_gpu/renderer/pipeline/driverCachePersistMap.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

namespace M = Libs::Graphics::DriverCachePersistMap;

static int g_failures = 0;
#define EXPECT(c, what)                                                                            \
	do {                                                                                           \
		if (!(c)) {                                                                                \
			std::printf("driver_cache_persist_map_tests: failed: %s\n", what);                     \
			g_failures++;                                                                          \
		}                                                                                          \
	} while (0)

static std::vector<uint8_t> MakeFile(const std::string& sig, const std::vector<uint8_t>& payload,
                                     bool bad_hash = false) {
	std::vector<uint8_t> f(sig.begin(), sig.end());
	uint64_t             h = XXH3_64bits(payload.data(), payload.size()) ^ (bad_hash ? 1u : 0u);
	f.insert(f.end(), reinterpret_cast<uint8_t*>(&h), reinterpret_cast<uint8_t*>(&h) + 8);
	f.insert(f.end(), payload.begin(), payload.end());
	return f;
}

static std::string WriteTemp(const std::vector<uint8_t>& bytes) {
	char path[] = "/tmp/driver_cache_persist_map_tests-XXXXXX";
	int  fd     = mkstemp(path);
	if (fd < 0) return {};
	(void)!write(fd, bytes.data(), bytes.size());
	close(fd);
	return path;
}

int main() {
	const std::string    sig = "kyty-driver-cache-v1;device 106b:abcd";
	std::vector<uint8_t> payload(200000);
	for (size_t i = 0; i < payload.size(); i++) payload[i] = static_cast<uint8_t>(i * 31 + 7);

	// Validate on memory.
	{
		auto      f = MakeFile(sig, payload);
		M::Image  img;
		EXPECT(M::Validate(f.data(), f.size(), sig, 1u << 30, &img), "good image validates");
		EXPECT(img.payload == f.data() + sig.size() + 8 && img.payload_size == payload.size(),
		       "payload points into the image");
		EXPECT(!M::Validate(f.data(), f.size(), "kyty-driver-cache-v1;device 106b:abce", 1u << 30, &img),
		       "other signature refused");
		EXPECT(!M::Validate(f.data(), f.size(), sig, f.size() - 1, &img), "over the cap refused");
		EXPECT(!M::Validate(f.data(), sig.size() + 4, sig, 1u << 30, &img), "truncated refused");
		auto bad = MakeFile(sig, payload, true);
		EXPECT(!M::Validate(bad.data(), bad.size(), sig, 1u << 30, &img), "bad hash refused");
		auto empty = MakeFile(sig, {});
		EXPECT(!M::Validate(empty.data(), empty.size(), sig, 1u << 30, &img), "empty payload refused");
	}

	// Map a file, then replace it the way WriteDriverCache does (tmp + rename): the mapping keeps
	// the old bytes.
	{
		auto        f    = MakeFile(sig, payload);
		std::string path = WriteTemp(f);
		EXPECT(!path.empty(), "temp file");
		M::Image    img;
		std::string reason;
		EXPECT(M::MapAndValidate(path.c_str(), sig, 1u << 30, &img, &reason), "map + validate");
		EXPECT(img.payload_size == payload.size() &&
		           std::memcmp(img.payload, payload.data(), payload.size()) == 0,
		       "mapped payload equals the file payload");
		std::vector<uint8_t> other(payload.size(), 0xAB);
		auto                 g     = MakeFile(sig, other);
		std::string          path2 = WriteTemp(g);
		EXPECT(rename(path2.c_str(), path.c_str()) == 0, "rename over the mapped file");
		EXPECT(std::memcmp(img.payload, payload.data(), payload.size()) == 0,
		       "mapping still holds the old bytes after a rename save");
		munmap(const_cast<uint8_t*>(img.map), img.map_size);
		unlink(path.c_str());

		auto        bad   = MakeFile(sig, payload, true);
		std::string path3 = WriteTemp(bad);
		EXPECT(!M::MapAndValidate(path3.c_str(), sig, 1u << 30, &img, &reason) && img.map == nullptr,
		       "a bad file is not kept mapped");
		unlink(path3.c_str());
		EXPECT(!M::MapAndValidate("/nonexistent/x.bin", sig, 1u << 30, &img, &reason), "missing file");
	}

	// Borrow text = what KK's vk_cache_borrow_parse reads ("<hex>:<hex>").
	{
		const auto t = M::BorrowText(reinterpret_cast<void*>(0x12345000u), 0x2000);
		EXPECT(t == "12345000:2000", "borrow text format");
	}

	if (g_failures == 0) std::printf("driver_cache_persist_map_tests: ok (0 failures)\n");
	return g_failures != 0;
}
