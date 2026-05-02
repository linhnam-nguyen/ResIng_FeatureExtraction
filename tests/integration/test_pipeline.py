import unittest
import os
from src.pipeline import CADFeatureExtractor

class TestIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # We need a model file to test on
        cls.test_model = "data/abc_chunks/abc_0000_obj_v00/00000002/00000002_1ffb81a71e5b402e966b9341_trimesh_001.obj"
        cls.weights = "cad_gnn_weights.pth"
        
    def test_full_pipeline(self):
        if not os.path.exists(self.test_model):
            self.skipTest("Test model not found.")
            
        extractor = CADFeatureExtractor(model_path=self.weights)
        results = extractor.process_file(self.test_model)
        
        self.assertIsNotNone(results)
        self.assertIn('instances', results)
        self.assertIn('semantic_features', results)
        self.assertIn('primitive_graph', results)
        
        # Verify we have at least some instances
        self.assertGreater(len(results['instances']), 0)

if __name__ == '__main__':
    unittest.main()
