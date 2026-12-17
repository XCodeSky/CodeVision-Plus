import unittest

import numpy as np

from grid_app.labels import CHARACTERS
from line_app.layout import extract_lines
from line_app.segmentation import segment_line
from line_app.touching import split_touching


class UnboxedLayoutTests(unittest.TestCase):
    def test_arbitrary_canvas_separates_rows_and_ignores_edge_fragment(self):
        image = np.full((127, 189), 255, dtype=np.uint8)
        for row, columns in ((20, (25, 54, 84, 110)), (72, (45, 77, 111))):
            for left in columns:
                image[row:row + 25, left:left + 8] = 0
        image[:9, 65:70] = 0

        lines = extract_lines(image)

        self.assertEqual(len(lines), 2)
        self.assertEqual(
            [len(segment_line(255 - ink)[1]) for _, _, ink in lines],
            [4, 3],
        )
        self.assertLess(lines[0][1], lines[1][1])

    def test_joined_parts_can_split_but_confident_wide_glyph_is_kept(self):
        image = np.zeros((45, 55), dtype=np.float32)
        image[5:35, 5:19] = 255
        image[5:35, 31:45] = 255
        image[18:20, 19:31] = 255
        joined = (5, 5, 45, 35)

        def scores(bounds, _, recognize_as_wide=False):
            predictions = np.zeros((len(bounds), len(CHARACTERS)), dtype=float)
            for row, (left, _, right, _) in zip(predictions, bounds):
                width = right - left
                if width >= 36 and recognize_as_wide:
                    row[CHARACTERS.index("W")] = 0.93
                else:
                    row[CHARACTERS.index("A")] = 0.95 if 12 <= width <= 24 else 0.30
            return predictions

        split = split_touching(image, [joined], [35], 30, scores)
        self.assertEqual(len(split), 2)
        self.assertEqual(split[0][0], joined[0])
        self.assertEqual(split[1][2], joined[2])
        self.assertEqual(
            split_touching(image, [joined], [35], 30,
                           lambda bounds, levels: scores(bounds, levels, recognize_as_wide=True)),
            [joined],
        )
