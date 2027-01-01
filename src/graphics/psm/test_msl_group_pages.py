"""Synthetic MSL tests. Run with python3 test_msl_group_pages.py and a C++20 compiler."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


def build(binary):
    # Exercise the production text pass without linking the shader compiler.
    source = Path(__file__).with_name("psm_spirv.cpp").read_text()

    def function(signature):
        start = source.index(signature)
        return source[start:source.index("\n}", start) + 2]

    driver = """
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>
""" + function("bool WordChar(char c)") + "\n" + function("uint32_t MslGroupPages(") + r"""
int main(int, char** argv) {
    std::string msl(std::istreambuf_iterator<char>(std::cin), {});
    const std::string mode = argv[1];
    const auto groups = MslGroupPages(msl, mode == "verify", mode == "strict");
    std::cout << groups << '\n' << msl;
}
"""
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-Wall", "-Wextra",
                    "-Werror", "-x", "c++", "-", "-o", binary], input=driver, text=True, check=True)


BASE = "(as_type<ulong>(uint2(lowBits & 252u, highBits)) + ulong(delta & 60u))"
BUDGET = "    uint psm_budget = 1024u;\n"
TAIL = ", (*spvDescriptorSet0.bda_pagetable), (*spvDescriptorSet0.faults));"
OFFSETS = (24, 8, 12)


def access(i, kind):
    if kind == "direct":
        return f"    uint value{i} = *reinterpret_cast<device uint*>(_{i});\n"
    load = f"uint value{i} = *(reinterpret_cast<device uint*>(_{i}));"
    guard = f"    if (_{i} != 0ul)\n    {{\n        {load}\n"
    if kind == "short":
        return guard + "    }\n"
    return (f"    uint out{i};\n" + guard +
            f"        out{i} = value{i};\n    }}\n    else\n    {{\n        out{i} = 0u;\n    }}\n")


def shader(base=BASE, kinds=("copy",) * 3, gap="", after=""):
    text = ("using namespace metal;\nkernel void main0(ulong ptr, uint lowBits, uint highBits, uint delta)\n{\n"
            + BUDGET)
    for i, offset in enumerate(OFFSETS):
        text += f"    ulong _{i} = get_bda_pointer({base} + {offset}ul{TAIL}\n"
        text += access(i, kinds[i])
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
        build(cls.binary)

    def match(self, source, mode):
        result = subprocess.check_output([self.binary, mode], input=source, text=True)
        count, text = result.split("\n", 1)
        return int(count), text

    def rejected(self, source):
        for mode in ("plain", "strict", "verify"):
            with self.subTest(mode=mode, source=source):
                self.assertEqual(self.match(source, mode), (0, source))

    def grouped(self, base, kinds):
        source = shader(base, kinds)
        count, text = self.match(source, "strict")
        self.assertEqual(count, 1)
        self.assertEqual(self.match(source, "plain"), (1, text))
        self.assertEqual(text.count(" = get_bda_pointer("), 2)
        self.assertIn(f"const ulong psm_lo0 = ({base}) + 8ul;", text)
        self.assertIn("get_bda_pointer(psm_lo0 + 16ul", text)
        count, verify = self.match(source, "verify")
        self.assertEqual(count, 1)
        self.assertEqual(verify.count("psm_pages_checked += psm_page_check("), 3)
        for i, offset in enumerate(OFFSETS):
            expr = f"psm_in_page(psm_first0, psm_last0, uint(psm_lo0) & 16383u, {offset - 8}u)"
            self.assertIn(f"ulong _{i} = {expr};\n" + access(i, kinds[i]), text)
            self.assertIn(f"ulong _{i} = get_bda_pointer({base} + {offset}ul{TAIL}", verify)
            self.assertIn(f"psm_page_check(psm_loop_hits, _{i}, {expr});\n" + access(i, kinds[i]), verify)

    def test_compound(self):
        self.grouped(BASE, ("direct",) * 3)
        self.grouped("((ptr + 4ul) + ulong(delta))", ("direct",) * 3)

    def test_guard(self):
        self.grouped("ptr", ("copy",) * 3)
        self.grouped("ptr", ("short",) * 3)

    def test_mixed(self):
        self.grouped(BASE, ("copy",) * 3)
        self.grouped(BASE, ("short", "copy", "direct"))

    def test_original_forms(self):
        text = shader("ptr", ("direct",) * 3)
        for rhs in ("*(reinterpret_cast<device uint*>(_0))", "(*reinterpret_cast<device uint*>(_0))",
                    "reinterpret_cast<device const uint*>(_0)[0u]"):
            source = text.replace("*reinterpret_cast<device uint*>(_0)", rhs)
            self.assertEqual(self.match(source, "strict")[0], 1)
        self.rejected(text.replace(access(2, "direct"), ""))
        self.rejected(text.replace("value1", "ptr"))
        self.rejected(text.replace("value1", "ptr").replace(" = *reinterpret_cast<device uint*>(_1);", ";"))

    def test_budget_and_span(self):
        text = shader().replace(BUDGET, "")
        for mode in ("strict", "verify"):
            self.assertEqual(self.match(text, mode), (0, text))
        self.assertEqual(self.match(text, "plain")[0], 1)
        self.rejected(shader().replace(" + 24ul", " + 16392ul"))

    def test_base_changes(self):
        for gap in ("delta += 4u;", "highBits = 0u;", "update(lowBits);", "use(x, highBits);",
                    "update(alias);", "*alias = 4u;", "threadgroup_barrier(mem_flags::mem_device);",
                    "uint delta = *reinterpret_cast<device uint*>(other);",
                    "uint other = *reinterpret_cast<device uint*>(lowBits);"):
            self.rejected(shader(gap=gap))
        for name in ("out0", "value0"):
            self.rejected(shader().replace(name, "highBits"))
        self.assertEqual(self.match(shader().replace("out0", "delta2"), "strict")[0], 1)

    def test_expression_boundaries(self):
        for base in ("cond ? a : b", "(cond) ? (a) : (b)", "(a) + (b)", "a + b", "(a + (b)",
                     "(a + b))", "(ptr)", "(next(a) + b)", "(a++ + b)", "(a + *p)", "(a + p[0])",
                     "(a, b)", "(a + (b = c))", "(a + b /*x*/)", "(a + (f)(b))"):
            self.rejected(shader(base))
        for alt in (BASE.replace("60u", "64u"), BASE.replace("delta", "delta2"), f"({BASE})"):
            self.rejected(shader().replace(BASE, alt, 1))
        for suffix in (" + 010ul", " + 24u", "", " + 4ul + 24ul"):
            self.rejected(shader().replace(" + 24ul", suffix, 1))

    def test_guard_side_effects(self):
        for statement in ("*reinterpret_cast<device uint*>(_0) = 4u;", "*alias = value0;",
                          "atomic_fetch_add_explicit(p, 1u, memory_order_relaxed);",
                          "threadgroup_barrier(mem_flags::mem_device);", "consume(value0);",
                          "uint local = helper();", "return;", "delta++;"):
            self.rejected(shader().replace("        out0 = value0;", f"        {statement}\n        out0 = value0;"))

    def test_guard_structure(self):
        for old, new in (("_0 != 0ul", "_1 != 0ul"), ("*>(_0)", "*>(ptr)"), ("out0 = value0;", "out1 = value0;"),
                         ("out0 = 0u;", "out0 = helper();"), ("uint out0;", "uint out0 = 0u;"),
                         ("out0 = value0;", "out0 = out0;"), ("out0", "value0"), ("_2 != 0ul", "_2 == 0ul")):
            self.rejected(shader().replace(old, new))
        self.rejected(shader().split("        out2 = value2;")[0])

    def test_short_guard(self):
        text = shader(kinds=("short",) * 3)
        line = "        uint more = *reinterpret_cast<device uint*>(_1);\n"
        extra = text.replace("        uint value1", line + "        uint value1")
        self.assertEqual(self.match(extra, "strict")[0], 1)
        self.rejected(extra.replace(line, line.replace("_1", "ptr")))
        self.rejected(extra.replace(line, line.replace("more", "lowBits")))
        self.rejected(shader(kinds=("short",) * 3, after="else\n    {\n        *p = 0u;\n    }"))
        self.rejected(shader(kinds=("short",) * 3, after=line.strip()))

    def test_escaped_pointer_or_changed_tail(self):
        for after in ("*reinterpret_cast<device uint*>(_2) = 1u;", "consume(_1);", "ulong alias = _0;",
                      "atomic_store_explicit(reinterpret_cast<device atomic_uint*>(_0), 0u, memory_order_relaxed);"):
            self.rejected(shader(after=after))
        self.rejected(shader().replace("(*spvDescriptorSet0.faults)", "get_faults()"))
        self.rejected(shader().replace("faults", "other", 1))


if __name__ == "__main__":
    unittest.main()
