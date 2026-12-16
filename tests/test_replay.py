"""Reconcile saved replays independently of the TensorFlow accounting."""
import csv
import unittest
from pathlib import Path


class ReplayTests(unittest.TestCase):
    def test_saved_ledgers(self):
        reports = list(Path('results').glob('nifty-*/**/sessions.csv'))
        if not reports:
            self.skipTest('Run replay.py first')
        if not any((r.parent / '20260204.csv').exists() for r in reports):
            self.skipTest('Private replay ledgers unavailable')
        for report in reports:
            if not (report.parent / '20260204.csv').exists():
                continue
            with report.open() as stream:
                summary = list(csv.DictReader(stream))
            self.assertEqual([r['date'] for r in summary], ['20260204', '20260205'])
            for day in summary:
                with (report.parent / (day['date'] + '.csv')).open() as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), 375)
                held = 0
                cash = total = 0.
                for i, row in enumerate(rows):
                    order = int(row['order_lots'])
                    held += order
                    self.assertEqual(held, int(row['held']))
                    # A flat final position makes signed cash flow equal to futures gains.
                    cash -= order * 65 * float(row['future'])
                    if i in (0, 374):
                        cash += (1 if i == 0 else -1) * 6500 * float(row['call'])
                    total += sum(float(row[k]) for k in ('brokerage', 'exchange', 'ipft', 'sebi', 'gst', 'stt', 'stamp'))
                self.assertEqual(held, 0)
                self.assertAlmostEqual(cash, float(day['gross']), places=5)
                self.assertAlmostEqual(cash - total, float(day['net']), places=5)
