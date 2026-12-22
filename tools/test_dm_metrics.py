# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only

import struct
import unittest

from dm_metrics import Symbols, host_reserve, parse_physical, records


LOGICAL = ("mem_acct[30s]: dm_used=13071/13120 MiB (free=49 largest=2 target=12864 budget=12928 over=143 MiB) | "
           "guest=7145(+2 free) tex_slab=1510(+17 free) tex_ded=182 rt=660(+236 free) "
           "rings=766 sparse=408 heap_pw=4 packed_dm=458 untracked=1685 MiB | flex_pack=580 MiB")
PHYSICAL = ("dm_sites: frame=60 unit=16384 total=6400 free=640 largest=128 ranges=3 live=5760 peak=6208 "
            "errors=0 release=48 heap_live=1280 heap_mapped=1600 jit_dm=640 jit_reserved=32768 "
            "sparse_reserved=8192 tex_retired=128 sites 24=2560 40=3200")


class DirectMemoryMetrics(unittest.TestCase):
    def symbols(self):
        # Two E8 calls to an allocator at virtual address 0x100.
        s = Symbols.__new__(Symbols)
        s.anchor, s.release_delta, s.base = 0x100, 48, 0x100
        s.starts = [0x110, 0x120]
        s.symbols = {0x110: (0x120, "ps5p_allocate_direct"), 0x120: (0x130, "radv_ps5_memory_alloc")}
        s.code = bytearray(64)
        for delta in (24, 40):
            struct.pack_into("<Bi", s.code, delta - 5, 0xE8, -delta)
        return s

    def test_legacy_rounding(self):
        row, = records([LOGICAL])
        self.assertEqual(11388, sum(row["logical"].values()))
        self.assertEqual(255, row["reusable_subset"])
        self.assertEqual(-2, row["rounding"])
        self.assertNotIn("committed", row)

    def test_site_attribution(self):
        values = parse_physical(PHYSICAL, self.symbols())
        self.assertEqual({"sdk_direct": 40, "radv": 50}, values["owners"])
        self.assertEqual(5, values["sdk_remainder"])
        self.assertEqual(0, values["kernel_minus_owners"])
        self.assertEqual(0, values["ledger_skew"])
        self.assertEqual(8, values["free_outside_largest"])
        self.assertEqual(512, values["jit_reserved"])
        self.assertEqual(128, values["sparse_reserved"])
        self.assertEqual(5, values["heap_unused"])
        self.assertEqual(2, values["tex_retired"])

    def test_reconciliation(self):
        logical = ("mem_acct[30s]: dm_used=91/100 MiB (free=9 largest=2) | "
                   "guest=0(+0 free) tex_slab=20(+1 free) tex_ded=10 rt=9(+5 free) "
                   "rings=0 sparse=0 heap_pw=0 packed_dm=0 untracked=45 MiB")
        row, = records([logical, PHYSICAL], self.symbols())
        gap = row["untracked_breakdown"]
        self.assertEqual(39, row["logical_occupied"])
        self.assertEqual(1, gap["estimate_minus_kernel"])
        self.assertEqual(5, gap["radv_minus_gpu_pools"])
        self.assertEqual(40, gap["sdk_direct"])
        self.assertEqual(row["log_untracked"], sum(gap.values()))
        self.assertEqual(40, host_reserve(row, False))
        self.assertEqual(45, host_reserve(row, True))
        for field in ("ledger_skew", "owner_errors", "initial_delta"):
            with self.assertRaises(ValueError):
                host_reserve(dict(row, **{field: 1}), False)
        with self.assertRaises(ValueError):
            host_reserve(dict(row, physical_total=40), False)

    def test_sdk_stacks_and_initial_difference(self):
        line = PHYSICAL.replace(" sites", " initial_delta=128 stack_live=128 stack_cached=128 sites")
        values = parse_physical(line, self.symbols())
        self.assertEqual(1, values["sdk_remainder"])
        self.assertEqual(2, values["initial_delta"])
        self.assertEqual(97, values["ledger_peak"])

    def test_mismatched_links(self):
        for bad in (PHYSICAL.replace("release=48", "release=32"), PHYSICAL.replace("24=", "23=")):
            with self.assertRaisesRegex(ValueError, "ELF mismatch"):
                parse_physical(bad, self.symbols())

    def test_hoisted_loop_call(self):
        symbols = self.symbols()
        symbols.code[32:35] = b"\x4c\x8d\x35"  # lea wrapper(%rip), %r14
        struct.pack_into("<i", symbols.code, 35, -39)
        symbols.code[44:47] = b"\x41\xff\xd6"  # call *%r14
        self.assertEqual("radv", symbols.resolve(47))
        symbols.code[46] = 0xD7
        with self.assertRaisesRegex(ValueError, "ELF mismatch"):
            symbols.resolve(47)

    def test_separate_missing_and_extra_data(self):
        row, = records([PHYSICAL.replace("40=3200", "40=3264")])
        self.assertEqual(-1, row["ledger_skew"])
        self.assertEqual(-1, row["kernel_minus_owners"])
        self.assertNotIn("logical", row)
        with self.assertRaises(ValueError):
            parse_physical(PHYSICAL + " 40=64", None)


if __name__ == "__main__":
    unittest.main()
