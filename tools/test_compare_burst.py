# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only

import unittest

import numpy as np

from compare_burst import temporal_changes


class Burst(unittest.TestCase):
    def test_transient_motion_and_alternation(self):
        # Three pixels: a one-frame flash, a moving edge and a periodic change.
        rgb = np.zeros((6, 3, 3), dtype=np.int16)
        rgb[2, 0, 0] = 200
        rgb[2:, 1, 1] = 200
        rgb[1::2, 2, 2] = 200
        changes, reversals, persistent = temporal_changes(rgb, 32)
        self.assertEqual(changes.tolist(), [1, 3, 2, 1, 1])
        self.assertEqual(reversals.tolist(), [1, 2, 1, 1])
        self.assertEqual(persistent.tolist(), [False, False, True])

    def test_threshold_and_short_sequence(self):
        rgb = np.array([[[64, 0, 0]], [[32, 0, 0]]], dtype=np.int16)
        changes, reversals, persistent = temporal_changes(rgb, 32)
        self.assertEqual(changes.tolist(), [0])
        self.assertIsNone(reversals)
        self.assertIsNone(persistent)


if __name__ == "__main__":
    unittest.main()
