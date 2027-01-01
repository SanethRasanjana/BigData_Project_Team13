import unittest
from modelling import measures
from pipeline import schedule, DAY, HISTORY, FULL


class Checks(unittest.TestCase):
    def test_confusion(self):
        m = measures(8, 2, 1, 4)
        self.assertAlmostEqual(m["precision"], 4 / 6)
        self.assertAlmostEqual(m["recall"], 4 / 5)
        self.assertAlmostEqual(m["weighted_f1"], (10 * 16 / 19 + 5 * 8 / 11) / 15)
        self.assertAlmostEqual(m["accuracy"], 0.8)
        self.assertAlmostEqual(m["weighted_precision"], (10 * 8 / 9 + 5 * 4 / 6) / 15)

    def test_no_alerts(self):
        self.assertEqual(measures(5, 0, 1, 0)["precision"], 0)

    def test_weekly_windows(self):
        dates = schedule(False)
        self.assertEqual(len(dates), 14)
        self.assertTrue(all(end - start == 30 * DAY for _, start, end in dates))
        for left, right in zip(dates, dates[1:]):
            if left[0] != right[0]:
                self.assertLessEqual(left[2] + 30 * DAY, right[2])

    def test_inputs(self):
        self.assertTrue(set(HISTORY) < set(FULL))
        self.assertFalse(set(FULL) & {"label", "user_id", "cutoff"})
