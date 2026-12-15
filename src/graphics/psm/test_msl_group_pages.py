"""Run with python3 test_msl_group_pages.py. Only a C++20 compiler is needed."""

from pathlib import Path
import os
import subprocess
import tempfile
import unittest


def build(source, binary):
    # Compile the actual text pass without the rest of the SPIRV-Cross backend.
    def function(signature):
        start = source.index(signature)
        return source[start:source.index("\n}", start) + 2]

    code = """
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
""" + function("bool WordChar(char c)") + "\n" + function("uint32_t MslGroupPages(") + """
int main(int, char** argv) {
    std::string msl(std::istreambuf_iterator<char>(std::cin), {});
    const std::string mode = argv[1];
    const auto groups = MslGroupPages(msl, mode == "verify", mode == "strict");
    std::cout << groups << '\\n' << msl;
}
"""
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-Wall", "-Wextra",
                    "-Werror", "-x", "c++", "-", "-o", binary], input=code, text=True, check=True)


BUDGET = "    uint psm_budget = 262144u;\n"
TAIL = ", (*spvDescriptorSet0.bda_pagetable), (*spvDescriptorSet0.bda_faults));"


def shader(base="base", gap="", after="", tail=TAIL):
    text = "using namespace metal;\nkernel void main0(ulong base)\n{\n" + BUDGET
    for i in range(3):
        text += f"    ulong _{i} = get_bda_pointer({base} + {4*i}ul{tail}\n"
        text += f"    uint _{i+10} = *reinterpret_cast<device uint*>(_{i});\n"
        if i == 0 and gap:
            text += f"    {gap}\n"
    if after:
        text += f"    {after}\n"
    return text + "}\n"


class GroupPages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.binary = Path(temp.name) / "group_pages"
        build(Path(__file__).with_name("psm_spirv.cpp").read_text(), cls.binary)

    def match(self, text, mode):
        result = subprocess.check_output([self.binary, mode], input=text, text=True)
        groups, output = result.split("\n", 1)
        return int(groups), output

    def rejected(self, text):
        for mode in ("strict", "plain", "verify"):
            with self.subTest(mode=mode, msl=text):
                self.assertEqual(self.match(text, mode), (0, text))

    def test_budgeted_loads(self):
        text = shader()
        groups, grouped = self.match(text, "strict")
        self.assertEqual(groups, 1)
        self.assertEqual(self.match(text, "plain"), (1, grouped))
        self.assertEqual(grouped.count(" = get_bda_pointer("), 2)
        self.assertIn("const ulong psm_lo0 = (base) + 0ul;", grouped)
        groups, verified = self.match(text, "verify")
        self.assertEqual(groups, 1)
        self.assertEqual(verified.count("psm_pages_checked += psm_page_check("), 3)
        for i in range(3):
            expr = f"psm_in_page(psm_first0, psm_last0, uint(psm_lo0) & 16383u, {4*i}u)"
            self.assertIn(f"ulong _{i} = {expr};", grouped)
            self.assertIn(f"ulong _{i} = get_bda_pointer(base + {4*i}ul{TAIL}", verified)
            self.assertIn(f"psm_page_check(psm_loop_hits, _{i}, {expr});", verified)

    def test_no_budget(self):
        text = shader().replace(BUDGET, "")
        for mode in ("strict", "verify"):
            self.assertEqual(self.match(text, mode), (0, text))
        self.assertEqual(self.match(text, "plain")[0], 1)

    def test_direct_load_forms(self):
        text = shader().replace("*reinterpret_cast<device uint*>(_0)", "(*reinterpret_cast<device uint*>(_0))")
        text = text.replace("*reinterpret_cast<device uint*>(_1)", "reinterpret_cast<device const uint*>(_1)[0u]")
        self.assertEqual(self.match(text, "strict")[0], 1)

    def test_aliasing_call(self):
        for gap in ("update(base);", "update(alias);", "uint _x = helper();"):
            self.rejected(shader(gap=gap))

    def test_base_token(self):
        self.rejected(shader(gap="uint _x = *reinterpret_cast<device uint*>(base);"))
        self.assertEqual(self.match(shader(gap="uint _x = *reinterpret_cast<device uint*>(base2);"), "strict")[0], 1)

    def test_ternary_and_other_expressions(self):
        for base in ("cond ? a : b", "(base)", "a + b", "a.b", "a[0]", "a << b", "1base"):
            self.rejected(shader(base=base))
        for expr in ("base", "base + 4u", "base + 010ul", "base + 4ul + 0ul"):
            self.rejected(shader().replace("base + 0ul", expr))

    def test_store_through_grouped_address(self):
        for i in range(3):
            self.rejected(shader(after=f"*reinterpret_cast<device uint*>(_{i}) = 1u;"))

    def test_atomic_or_escaped_address(self):
        for after in ("atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(_2), 1u, memory_order_relaxed);",
                      "ulong alias = _1;", "consume(_0);", "_1 = 0ul;"):
            self.rejected(shader(after=after))
        self.rejected(shader().replace("    uint _12 = *reinterpret_cast<device uint*>(_2);\n", ""))

    def test_barrier_inside_run(self):
        self.rejected(shader(gap="threadgroup_barrier(mem_flags::mem_device);"))

    def test_other_side_effects(self):
        for gap in ("*alias = 2ul;", "buf[0] += 1u;", "alias->x++;",
                    "atomic_store_explicit(p, 0u, memory_order_relaxed);",
                    f"ulong other = get_bda_pointer(b + 0ul{TAIL}\n    uint y = *reinterpret_cast<device uint*>(other);"):
            self.rejected(shader(gap=gap))
        self.rejected(shader(tail=", (*spvDescriptorSet0.bda_pagetable), get_faults());"))


if __name__ == "__main__":
    unittest.main()
