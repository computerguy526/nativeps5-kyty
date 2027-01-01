// nps5 wolvperf15: KYTY_CFG_ONLY / KYTY_CFG_DENY per-shader gate of the CFG structuring words
// (CodegenOptions only, no GPU).
#include "graphics/shader/recompiler/CodegenOptions.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <unistd.h>

using namespace Libs::Graphics::ShaderRecompiler;

namespace {
int g_failures = 0;
void Expect(bool condition, const char* what) {
	if (!condition) {
		std::printf("CfgWordsAclTests: failed: %s\n", what);
		g_failures++;
	}
}
} // namespace

int main() {
	bool ok   = false;
	auto list = ParseCfgHashList("f7f659758f5bea03,daf923a1f5fb70b6 e5078d3837c92b89,f7f659758f5bea03", &ok);
	Expect(ok && list.size() == 3, "comma/blank list: three unique hashes");
	Expect(list.front() == 0xdaf923a1f5fb70b6ull && list.back() == 0xf7f659758f5bea03ull, "list is sorted");
	list = ParseCfgHashList("", &ok);
	Expect(ok && list.empty(), "empty value: empty list");
	list = ParseCfgHashList("ec7eb42632c6ecc7,zz", &ok);
	Expect(!ok && list.size() == 1, "junk: not ok, keeps what was read");

	char path[] = "/tmp/cfg_acl_testXXXXXX";
	const int fd = mkstemp(path);
	Expect(fd >= 0, "temp file");
	{
		std::ofstream out(path);
		out << "# effects + shadows\nf7f659758f5bea03  forward\n\ne5078d3837c92b89 # shadow cards\n";
	}
	list = ParseCfgHashList(path, &ok);
	Expect(ok && list.size() == 2, "file list: two hashes, comments skipped");
	unlink(path);
	if (fd >= 0) close(fd);
	list = ParseCfgHashList("/nonexistent/cfg.list", &ok);
	Expect(!ok && list.empty(), "missing file: not ok, empty");

	CodegenOptions options = GetCodegenOptions();
	options.cfg_only.clear();
	options.cfg_deny.clear();
	options.cfg_only_set = false;
	SetCodegenOptions(options);
	Expect(CfgWordsShaderAllowed(0x1234), "no lists: every program");
	Expect(CfgWordsShaderAllowed(0, false), "no lists: unknown hash too");

	options.cfg_only     = {0x5678, 0xf7f659758f5bea03ull};
	options.cfg_only_set = true;
	SetCodegenOptions(options);
	Expect(CfgWordsShaderAllowed(0xf7f659758f5bea03ull), "only: listed");
	Expect(!CfgWordsShaderAllowed(0x1374f1a5ull), "only: unlisted");
	Expect(!CfgWordsShaderAllowed(0xf7f659758f5bea03ull, false), "only: unknown hash = unlisted");

	options.cfg_deny = {0x5678};
	SetCodegenOptions(options);
	Expect(!CfgWordsShaderAllowed(0x5678), "deny wins over only");

	options.cfg_only.clear();
	options.cfg_only_set = false;
	SetCodegenOptions(options);
	Expect(!CfgWordsShaderAllowed(0x5678), "deny alone: listed denied");
	Expect(CfgWordsShaderAllowed(0x9abc), "deny alone: others allowed");
	Expect(CfgWordsShaderAllowed(0, false), "deny alone: unknown hash allowed");

	options.cfg_deny.clear();
	options.cfg_only_set = true; // KYTY_CFG_ONLY set but unreadable / empty
	SetCodegenOptions(options);
	Expect(!CfgWordsShaderAllowed(0x9abc), "empty only list: nothing");

	if (g_failures != 0) {
		std::printf("CfgWordsAclTests: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("CfgWordsAclTests: all passed\n");
	return 0;
}
