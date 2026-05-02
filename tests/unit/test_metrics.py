import unittest
import torch
import numpy as np
from scripts.evaluate import calculate_miou

class TestMetrics(unittest.TestCase):
    def test_perfect_miou(self):
        # Target: [0, 0, 1, 1], Pred: [0, 0, 1, 1]
        target = torch.tensor([0, 0, 1, 1])
        pred = torch.tensor([0, 0, 1, 1])
        miou = calculate_miou(pred, target)
        self.assertEqual(miou, 1.0)

    def test_partial_miou(self):
        # Target: [0, 0, 1, 1]
        # Pred: [0, 0, 0, 1] -> Instance 0 is perfect, Instance 1 has intersection 1 and union 2
        target = torch.tensor([0, 0, 1, 1])
        pred = torch.tensor([0, 0, 0, 1])
        miou = calculate_miou(pred, target)
        # Target Inst 0: Max IoU with Pred Inst 0 is 1.0
        # Target Inst 1: Max IoU with Pred Inst 0 is 0.5 (inter 1, union 2), Max IoU with Pred Inst 1 is 0.5 (inter 1, union 1? no)
        # Let's re-calculate:
        # Target Inst 1 (indices {2,3}):
        # - With Pred Inst 0 ({0,1,2}): Intersection {2}, Union {0,1,2,3} -> IoU = 1/4 = 0.25
        # - With Pred Inst 1 ({3}): Intersection {3}, Union {2,3} -> IoU = 1/2 = 0.5
        # Max IoU for Target Inst 1 is 0.5
        # mIoU = (2/3 + 1/2) / 2 = 0.5833
        self.assertAlmostEqual(miou, 0.5833333333333333, places=5)

    def test_zero_miou(self):
        target = torch.tensor([0, 0])
        pred = torch.tensor([1, 1])
        miou = calculate_miou(pred, target)
        # Target Inst 0 ({0,1}) vs Pred Inst 1 ({0,1}) -> Inter {0,1}, Union {0,1} -> IoU = 1.0
        # Wait, labels don't matter, only the partitioning.
        # If the partition is identical, IoU is 1.0
        self.assertEqual(miou, 1.0)
        
        # Truly zero IoU means no overlap
        target = torch.tensor([0, 0, -1, -1])
        pred = torch.tensor([-1, -1, 1, 1])
        miou = calculate_miou(pred, target)
        self.assertEqual(miou, 0.0)

if __name__ == '__main__':
    unittest.main()
