"""check_page_groups.py on the production MslGroupPages output of synthetic kernels (pg-drr 12-15).
Run with python3 test_check_page_groups.py and a C++20 compiler (builds the text pass like test_msl_group_pages.py)."""

from pathlib import Path
import subprocess
import tempfile
import unittest

import check_page_groups as cpg
from test_msl_group_pages import BASE, build, shader


class CheckPageGroups(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.dir = Path(temp.name)
        cls.binary = cls.dir / "group_pages"
        build(cls.binary)

    def grouped(self, source, mode="strict"):
        count, text = subprocess.check_output([self.binary, mode], input=source, text=True).split("\n", 1)
        self.assertEqual(int(count), 1)
        return text

    def test_production_output_is_exact(self):
        for base in (BASE, "ptr", "((ptr + 4ul) + ulong(delta))"):
            for kinds in (("direct",) * 3, ("copy",) * 3, ("short", "copy", "direct")):
                source = shader(base, kinds)
                for mode in ("strict", "plain"):
                    with self.subTest(base=base, kinds=kinds, mode=mode):
                        self.assertEqual(cpg.check_pair(source, self.grouped(source, mode)), (3, 1, []))

    def test_page_crossing_span(self):
        source = shader()
        text = self.grouped(source)
        self.assertIn("+ 16u > 16383u", text)  # offsets 24, 8, 12: group at +8, span 16
        self.assertEqual(cpg.check_pair(source, text)[2], [])

    def mutant(self, old, new):
        source = shader()
        text = self.grouped(source)
        self.assertIn(old, text)
        problems = cpg.check_pair(source, text.replace(old, new, 1))[2]
        self.assertTrue(problems, f"mutant {old!r} -> {new!r} not caught")
        return problems

    def test_wrong_offset_caught(self):
        self.mutant("uint(psm_lo0) & 16383u, 16u)", "uint(psm_lo0) & 16383u, 12u)")
        self.mutant(") + 8ul;", ") + 4ul;")

    def test_short_span_caught(self):
        # the span check must cover the last read, else a read past the page end uses the first page's address
        self.mutant("+ 16u > 16383u", "+ 12u > 16383u")
        self.mutant("psm_end0 - 16ul", "psm_end0 - 12ul")

    def test_other_base_caught(self):
        self.mutant("ulong(delta & 60u))) + 8ul;", "ulong(delta & 56u))) + 8ul;")

    def test_base_change_and_ternary_caught(self):
        source = shader()
        text = self.grouped(source)
        first = "ulong _1 = psm_in_page("
        changed = text.replace(first, "delta += 4u;\n    " + first, 1)
        self.assertTrue(any("changes" in p for p in cpg.check_pair(source, changed)[2]))
        tern = "(c ? lowBits : highBits)"
        problems = cpg.check_pair(source.replace(BASE, tern), text.replace(BASE, tern))[2]
        self.assertTrue(any("?:" in p for p in problems))

    def test_store_through_group_caught(self):
        source = shader()
        text = self.grouped(source)
        stored = text.replace("\n}\n", "\n    *(reinterpret_cast<device uint*>(_2)) = 1u;\n}\n")
        self.assertTrue(any("store" in p for p in cpg.check_pair(source, stored)[2]))

    def test_directory_mode(self):
        plain, grouped = self.dir / "plain", self.dir / "grouped"
        plain.mkdir(exist_ok=True)
        grouped.mkdir(exist_ok=True)
        source = shader()
        (plain / "k.metal").write_text(source)
        (grouped / "k.metal").write_text(self.grouped(source))
        (plain / "none.metal").write_text("kernel void x() {}\n")
        (grouped / "none.metal").write_text("kernel void x() {}\n")
        self.assertEqual(cpg.main(["x", str(plain), str(grouped)]), 0)
        (grouped / "k.metal").write_text(self.grouped(source).replace(", 16u)", ", 12u)", 1))
        self.assertEqual(cpg.main(["x", str(plain), str(grouped)]), 1)
        self.assertEqual(cpg.main(["x"]), 2)


if __name__ == "__main__":
    unittest.main()
