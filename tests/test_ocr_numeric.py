"""Check row association and confirm OCR disputes against unscaled pixels."""

import unittest

import numpy as np

from slide_ocr import same_native_content, text_evidence, word_change_evidence


def _capture(*cells):
    def line(text, x, y, width, height):
        return {'text': text, 'score': .99, 'height': height,
                'box': [[x, y], [x + width, y], [x + width, y + height], [x, y + height]]}

    lines = [line('Treatment outcomes by group', 80, 48, 420, 24),
             *(line(value, 640, top, 60, height) for value, top, height in cells)]
    return {'slide_height': 800, 'slide_width': 1440,
            'ocr': {'lines': lines, 'text': '\n'.join(entry['text'] for entry in lines)}}


class NumericEvidenceTests(unittest.TestCase):
    def test_whole_word_changes_require_visible_native_differences(self):
        a = _capture(('After treatment the result was stable', 160, 20))
        b = _capture(('After treatment the result was unstable', 161, 20))
        pixels = np.full((800, 1440, 3), 248, np.uint8)
        self.assertEqual(word_change_evidence(a, b, lambda: (pixels, pixels)), (1, False, set()))
        changed = pixels.copy()
        changed[165:173, 660:671] = 35
        self.assertEqual(word_change_evidence(a, b, lambda: (pixels, changed)), (1, True, set()))

    def test_a_changed_percent_symbol_can_be_material_without_word_edits(self):
        a = _capture(('47.8%', 160, 20))
        b = _capture(('47.8', 160, 20))
        pixels = np.full((800, 1440, 3), 248, np.uint8)
        changed = pixels.copy()
        changed[165:173, 660:671] = 35
        self.assertEqual(word_change_evidence(a, b, lambda: (pixels, changed)), (0, True, set()))

    def test_cursor_over_a_word_prefers_the_uncovered_capture(self):
        a = _capture(('ECOG P5 0-2', 160, 20))
        b = _capture(('ECOG PS 0-2', 160, 20))
        clear = np.full((800, 1440, 3), 42, np.uint8)
        covered = clear.copy()
        cursor = ('+.......', '+.-.....', '++--....', '+.++....', '+.++....',
                  '+.++++..', '+...++..', '+++...+.', '++++--..', '+..++-..',
                  '...++--.', '...-..-.', '...---..')
        for y, row in enumerate(cursor, 163):
            for x, stroke in enumerate(row, 676):
                if stroke == '+':
                    covered[y, x] = 230
                if stroke == '-':
                    clear[y, x] = 230
        self.assertEqual(word_change_evidence(a, b, lambda: (covered, clear)), (1, False, {'a'}))
        covered[170:173, 651:654] = 230
        self.assertEqual(word_change_evidence(a, b, lambda: (covered, clear)), (1, True, set()))

    def test_color_only_stroke_does_not_pass_native_duplicate_check(self):
        pixels = np.full((100, 100, 3), 200, np.uint8)
        changed = pixels.copy()
        changed[20:23, 30:50, 0] -= 20
        self.assertFalse(same_native_content(pixels, changed))
        self.assertTrue(same_native_content(pixels, pixels - 6))

    def test_identical_rows_match_even_when_their_centers_are_close(self):
        a = _capture(('4 (80.0)', 160, 20), ('1 (20.0)', 177, 20))
        b = _capture(('1 (20.0)', 178, 20), ('4 (80.0)', 161, 20))
        self.assertFalse(text_evidence(a, b)['numeric_conflict'])

    def test_real_change_matches_by_position_even_if_value_equals_next_row(self):
        a = _capture(('4 (80.0)', 160, 20), ('1 (20.0)', 177, 20))
        b = _capture(('1 (20.0)', 161, 20), ('1 (20.0)', 178, 20))
        self.assertEqual(text_evidence(a, b)['numeric_changes'], [['4 (80.0)', '1 (20.0)']])
        self.assertEqual(text_evidence(b, a)['numeric_changes'], [['1 (20.0)', '4 (80.0)']])

    def test_joined_ocr_box_does_not_split_unchanged_native_cell(self):
        a = _capture(('2', 561, 24))
        b = _capture(('23', 559, 40))
        left = np.full((800, 1440, 3), 244, np.uint8)
        left[565:579, 654:660] = 60
        left[582:595, 654:660] = 60
        right = left.copy()
        right[575, 669] = 228  # Isolated JPEG-like difference inside the text box.
        right[609:621, 654:660] = 60  # The pointer moved outside the contested cell.
        self.assertTrue(text_evidence(a, b)['numeric_conflict'])
        self.assertFalse(text_evidence(a, b, native_pair=lambda: (left, right))['numeric_conflict'])
        self.assertTrue(text_evidence(a, b, native_pair=lambda: (left, right[:-1]))['numeric_conflict'])

    def test_native_check_keeps_a_tiny_decimal_or_faint_glyph_change(self):
        a = _capture(('4.0', 185, 20))
        b = _capture(('40', 185, 20))
        left = np.full((800, 1440, 3), 244, np.uint8)
        for delta, glyph in [(80, (1, 1)), (12, (2, 2))]:
            with self.subTest(delta=delta, glyph=glyph):
                right = left.copy()
                right[197:197 + glyph[0], 674:674 + glyph[1]] -= delta
                self.assertTrue(text_evidence(a, b, native_pair=lambda: (left, right))['numeric_conflict'])

    def test_missing_range_separator_differs_from_a_changed_range_value(self):
        original = _capture(('(29.0-46.9)', 185, 20))
        missing_separator = _capture(('(29.046.9)', 185, 20))
        changed_endpoint = _capture(('(29.0-47.9)', 185, 20))
        self.assertFalse(text_evidence(original, missing_separator)['numeric_conflict'])
        self.assertTrue(text_evidence(original, changed_endpoint)['numeric_conflict'])


if __name__ == '__main__':
    unittest.main()
