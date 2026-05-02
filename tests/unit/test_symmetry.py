import unittest
import torch
from src.core.symmetry import SymmetryDetector

class TestSymmetryDetector(unittest.TestCase):
    def setUp(self):
        self.detector = SymmetryDetector(angle_tolerance_deg=5.0, distance_tolerance=0.05, radius_tolerance=0.05)

    def test_parallel_cylinders(self):
        # Two cylinders, slightly misaligned axes
        node_preds = torch.tensor([1, 1])
        param_preds = torch.tensor([
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0, 0, 0],
            [10.0, 0.0, 0.0, 0.0, 0.02, 0.999, 1.0, 0, 0, 0]
        ])
        
        reg_params = self.detector.regularize(node_preds, param_preds)
        
        # Axes should be identical after regularization
        axis1 = reg_params[0, 3:6]
        axis2 = reg_params[1, 3:6]
        self.assertTrue(torch.allclose(axis1, axis2))

    def test_identical_radii(self):
        # Two cylinders, slightly different radii
        node_preds = torch.tensor([1, 1])
        param_preds = torch.tensor([
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0, 0, 0],
            [10.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.04, 0, 0, 0]
        ])
        
        reg_params = self.detector.regularize(node_preds, param_preds)
        
        rad1 = reg_params[0, 6]
        rad2 = reg_params[1, 6]
        self.assertEqual(rad1, rad2)
        self.assertEqual(rad1, 1.02)

    def test_coaxial_snapping(self):
        # Two parallel cylinders, one slightly offset from the other's axis line
        node_preds = torch.tensor([1, 1])
        param_preds = torch.tensor([
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0, 0, 0],
            [0.02, 0.0, 5.0, 0.0, 0.0, 1.0, 1.0, 0, 0, 0]
        ])
        
        reg_params = self.detector.regularize(node_preds, param_preds)
        
        pos2 = reg_params[1, 0:3]
        # X-coord of pos2 should snap to 0.0 to be coaxial with pos1 along Z-axis
        self.assertAlmostEqual(pos2[0].item(), 0.0, places=5)

if __name__ == '__main__':
    unittest.main()
