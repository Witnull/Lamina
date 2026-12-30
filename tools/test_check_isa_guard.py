"""Tests for tools/check_isa_guard.py's policy: which functions may hold wider-ISA instructions.  No binary, no GPU.

    python -m unittest tools.test_check_isa_guard
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_isa_guard as G  # noqa: E402

KERNELS = Path(__file__).resolve().parent.parent / "src" / "kernels" / "cpu"


class WideInstruction(unittest.TestCase):
    def test_evex_prefix_is_wide(self):
        self.assertTrue(G.is_wide(0x62, "vmovups", "zmm0, zmmword ptr [rcx]"))
        self.assertTrue(G.is_wide(0x62, "vpmullq", "xmm0, xmm0, xmm6"))      # EVEX with xmm0-15 operands only

    def test_vex_avx2_is_not(self):
        self.assertFalse(G.is_wide(0xC4, "vpinsrd", "xmm1, xmm1, dword ptr [r13 + r9*4 + 0x405fc0], 3"))
        self.assertFalse(G.is_wide(0xC5, "vmovdqu", "ymm0, ymmword ptr [r14]"))

    def test_avx_vnni_and_registers_above_15(self):
        self.assertTrue(G.is_wide(0xC4, "vpdpbusd", "ymm0, ymm1, ymm2"))
        self.assertTrue(G.is_wide(0xC5, "vpxor", "ymm17, ymm17, ymm17"))
        self.assertTrue(G.is_wide(0xC5, "kmovb", "k1, eax"))


class Policy(unittest.TestCase):
    def test_kernel_in_an_anonymous_namespace_of_a_wide_file_is_fine(self):
        self.assertIsNone(G.judge("??$gu_rows@$0BA@$00@?A0xa1d599f5@cpu@kernels@lamina@@YAXXZ",
                                  "lamina_kernels_cpu:iq_avx512.cpp.obj", False, False))
        self.assertIsNone(G.judge("lamina::kernels::cpu::(anonymous namespace)::gu_rows<18, 1>(int)", None, False, False))

    def test_listed_public_entry_point_is_fine(self):
        self.assertIsNone(G.judge("?iq512_rows@cpu@kernels@lamina@@YAXXZ", "lamina_kernels_cpu:iq_avx512.cpp.obj", False,
                                  False))
        self.assertIsNone(G.judge("lamina::kernels::cpu::tq_detail::tq_rows_avx512(int, unsigned char const*)",
                                  "tq_avx512.cpp.o", False, False))

    def test_a_kernel_of_every_avx2_cpu_must_not_be_wide(self):
        self.assertIsNotNone(G.judge("lamina::kernels::cpu::act_quant(float const*, int, lamina::kernels::cpu::ActQ&)",
                                     "q2_avx2.cpp.o", False, False))
        self.assertIsNotNone(G.judge("lamina::kernels::cpu::q8k_quant_avx2(float const*, void*, long)", "iq_avx2.cpp.o",
                                     False, False))

    def test_the_probe_must_not_be_wide(self):
        self.assertIsNotNone(G.judge("?cpu_avx512_ok@cpu@kernels@lamina@@YA_NXZ",
                                     "lamina_kernels_cpu:iq_avx512.cpp.obj", False, False))
        self.assertIsNotNone(G.judge("lamina::kernels::cpu::cpu_avx512_ok()", None, False, False))
        self.assertIsNotNone(G.judge("lamina::kernels::cpu::iq512_supported(int)", None, False, False))

    def test_weak_symbol_is_a_violation_even_in_a_wide_file(self):
        why = G.judge("std::vector<float, std::allocator<float> >::_M_realloc_insert(float const&)", None, False, True)
        self.assertIn("weak", why)

    def test_wide_code_in_another_object_is_a_violation(self):
        self.assertIsNotNone(G.judge("?f@@YAXXZ", "lamina_kernels_cpu:pool.cpp.obj", False, False))
        # a name that ends as a wide file's does
        self.assertIsNotNone(G.judge("(anonymous namespace)::f()", "my_iq_avx2.cpp.o", False, False))

    def test_the_listed_files_exist(self):
        for name in G.WIDE_OBJECTS:
            self.assertTrue((KERNELS / name).is_file(), name)

    def test_the_listed_functions_exist(self):
        sources = "".join((KERNELS / name).read_text(encoding="utf-8") for name in G.WIDE_OBJECTS)
        for name in G.WIDE_PUBLIC:
            self.assertRegex(sources, r"\nvoid %s\(" % name)

    def test_msvc_vectorizer_guard_is_accepted(self):
        self.assertIsNone(G.judge("?bench@@YAHXZ", "iq_avx2_parity.cpp.obj", True, False))


if __name__ == "__main__":
    unittest.main()
