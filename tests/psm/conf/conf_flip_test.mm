// psm-src: tests/psm/conf/conf_host.mm
// Frames from the draw to the display buffer to the flip, as a game shows them; checked on the frames the library dumps
// (KYTY_DUMP_FRAMES). Own process: the dump switches are read at the start.
#include "conf/conf_case.h"

#include <algorithm>
#include <chrono>
#include <dirent.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
using namespace Conf;

static std::string DumpDir() {
	static const std::string dir = [] {
		const char* t = std::getenv("TMPDIR");
		std::string d = std::string(t != nullptr ? t : "/tmp") + "/flip-" + std::to_string(getpid());
		mkdir(d.c_str(), 0755);
		setenv("KYTY_DUMP_DIR", d.c_str(), 1);
		setenv("KYTY_DUMP_FRAMES", "16", 1);
		setenv("KYTY_DUMP_FRAMES_EVERY", "1", 1);
		return d;
	}();
	return dir;
}
static std::vector<std::string> Dumps() {
	std::vector<std::string> out;
	if (DIR* d = opendir(DumpDir().c_str()); d != nullptr) {
		while (const dirent* e = readdir(d)) {
			const std::string n = e->d_name;
			if (n.size() > 4 && n.substr(n.size() - 4) == ".bmp") out.push_back(n);
		}
		closedir(d);
	}
	std::sort(out.begin(), out.end());
	return out;
}
struct Bmp {
	int                  w = 0, h = 0;
	std::vector<uint8_t> file;
	// (u, v) in 0..1 from the top left; BGR.
	[[nodiscard]] const uint8_t* At(double u, double v) const {
		int32_t  width = 0, height = 0;
		uint32_t offset = 0;
		std::memcpy(&offset, &file[10], 4);
		std::memcpy(&width, &file[18], 4);
		std::memcpy(&height, &file[22], 4);
		const int x = static_cast<int>(u * width), y = static_cast<int>(v * std::abs(height));
		const int row = height < 0 ? y : height - 1 - y, bytes = file[28] / 8;
		return &file[offset + static_cast<size_t>(row) * ((width * bytes + 3) / 4 * 4) + static_cast<size_t>(x) * bytes];
	}
};
static bool Load(const std::string& name, Bmp& b) {
	FILE* f = std::fopen((DumpDir() + "/" + name).c_str(), "rb");
	if (f == nullptr) return false;
	std::fseek(f, 0, SEEK_END);
	b.file.resize(static_cast<size_t>(std::ftell(f)));
	std::fseek(f, 0, SEEK_SET);
	const bool ok = std::fread(b.file.data(), 1, b.file.size(), f) == b.file.size() && b.file.size() > 54;
	std::fclose(f);
	return ok;
}
static bool Bgr(const uint8_t* p, int b, int g, int r) { return std::abs(p[0] - b) <= 3 && std::abs(p[1] - g) <= 3 && std::abs(p[2] - r) <= 3; }

// Four frames through two display buffers; frame k: left half red (k even) or green (k odd), right half blue, a white bar on top.
PSM_TEST(flip_frames) {
	(void)DumpDir();
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	constexpr uint32_t W = 1280, H = 720;
	Cmd::Target        buffer[2];
	for (auto& t : buffer) {
		t.w = W, t.h = H, t.type = 6, t.format = 130; // 8_8_8_8 sRGB
		t.address = Alloc(1408ull * 768 * 4, 65536);
	}
	const uint64_t attribute = Alloc(128, 16), list = Alloc(64, 16);
	auto*          l = HostAs<uint64_t>(list);
	for (int i = 0; i < 2; i++) l[i * 4] = buffer[i].address;
	CpuWrote(list, 64);
	using Open     = int (*)(int, int, int, const void*);
	using SetAttr  = void (*)(uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint64_t, uint32_t, uint64_t);
	using Register = int (*)(int, int, int, uint64_t, int, uint64_t, int, uint64_t);
	const auto open = reinterpret_cast<Open>(Entry("VideoOutOpen"));
	const auto attr = reinterpret_cast<SetAttr>(Entry("VideoOutSetBufferAttribute2"));
	const auto reg  = reinterpret_cast<Register>(Entry("VideoOutRegisterBuffers2"));
	PSM_CHECK(open != nullptr && attr != nullptr && reg != nullptr);
	if (open == nullptr || attr == nullptr || reg == nullptr) return;
	const int handle = open(255, 0, 0, nullptr);
	PSM_CHECK(handle > 0);
	attr(attribute, 0x8000000022000000ull, 0, W, H, 0, 0, 0);
	PSM_EQ(reg(handle, 0, 0, list, 2, attribute, 0, 0), 0);
	const size_t before = Dumps().size();
	for (uint32_t k = 0; k < 4; k++) {
		const auto& t = buffer[k & 1];
		Cmd         c = Begin(t);
		Fill(c, {{0, 0, 1, 1}});
		c.Scissor(0, 0, W / 2, H);
		Fill(c, {{(k & 1) == 0 ? 1.0f : 0.0f, (k & 1) == 0 ? 0.0f : 1.0f, 0, 1}});
		c.Scissor(0, 0, W, H / 10);
		Fill(c, {{1, 1, 1, 1}});
		c.Barrier();
		c.w.insert(c.w.end(), {0xc004105cu, static_cast<uint32_t>(handle), k & 1, 1u, k, 0u});
		PSM_CHECK(SubmitAndWait(c.w));
	}
	for (int i = 0; i < 60 && Dumps().size() < before + 4; i++) std::this_thread::sleep_for(std::chrono::milliseconds(50));
	const auto names = Dumps();
	PSM_EQ(names.size(), before + 4);
	for (uint32_t k = 0; k < 4 && before + k < names.size(); k++) {
		Bmp b;
		PSM_CHECK(Load(names[before + k], b));
		if (b.file.empty()) continue;
		const uint8_t *left = b.At(0.25, 0.5), *right = b.At(0.75, 0.5), *top = b.At(0.5, 0.03), *low = b.At(0.25, 0.97);
		const bool     ok = ((k & 1) == 0 ? Bgr(left, 0, 0, 255) && Bgr(low, 0, 0, 255) : Bgr(left, 0, 255, 0) && Bgr(low, 0, 255, 0)) && Bgr(right, 255, 0, 0) && Bgr(top, 255, 255, 255);
		if (!ok) std::fprintf(stderr, "     %s (bgr): left %d %d %d, right %d %d %d, top %d %d %d\n", names[before + k].c_str(), left[0], left[1], left[2], right[0], right[1], right[2], top[0], top[1], top[2]);
		PSM_CHECK(ok);
	}
	for (const auto& n : Dumps()) unlink((DumpDir() + "/" + n).c_str());
	rmdir(DumpDir().c_str());
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
