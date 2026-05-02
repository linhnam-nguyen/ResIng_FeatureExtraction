import unittest
import torch
from src.models.cad_gnn import CADGNN
from src.core.segmentation import RegionGrower

class TestRegionGrower(unittest.TestCase):
    def setUp(self):
        self.model = CADGNN()
        self.grower = RegionGrower(self.model, threshold=0.5)

    def test_single_instance(self):
        # 3 nodes, all connected, discriminator always returns 1.0 (same instance)
        latent_embeds = torch.randn((3, 32))
        edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
        
        # Mock discriminator to always return 1.0
        self.model.discriminate = lambda e1, e2: torch.tensor([1.0] * e1.shape[0])
        
        labels = self.grower.segment(latent_embeds, edge_index)
        
        unique_labels = torch.unique(labels)
        self.assertEqual(len(unique_labels), 1)
        self.assertEqual(unique_labels[0], 0)

    def test_split_instances(self):
        # 4 nodes: (0,1) same instance, (2,3) same instance
        # No edges between {0,1} and {2,3}
        latent_embeds = torch.randn((4, 32))
        edge_index = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]], dtype=torch.long)
        
        self.model.discriminate = lambda e1, e2: torch.tensor([1.0] * e1.shape[0])
        
        labels = self.grower.segment(latent_embeds, edge_index)
        
        unique_labels = torch.unique(labels)
        self.assertEqual(len(unique_labels), 2)
        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[2], labels[3])
        self.assertNotEqual(labels[0], labels[2])

if __name__ == '__main__':
    unittest.main()
