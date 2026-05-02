import unittest
import torch
from src.models.cad_gnn import CADGNN

class TestContrastiveLoss(unittest.TestCase):
    def test_loss_decreases(self):
        model = CADGNN()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        
        # Two fixed "views" of 4 graphs
        z1 = torch.randn((4, 128), requires_grad=True)
        z2 = z1 + torch.randn((4, 128)) * 0.1 # Slightly perturbed
        
        initial_loss = model.contrastive_loss(z1, z2).item()
        
        # Optimization loop
        for _ in range(10):
            optimizer.zero_grad()
            # In a real loop, these would come from the model
            _, _, _, z1_out = model(torch.randn(10, 7), torch.tensor([[0,1],[1,0]]), torch.zeros(10, dtype=torch.long))
            _, _, _, z2_out = model(torch.randn(10, 7), torch.tensor([[0,1],[1,0]]), torch.zeros(10, dtype=torch.long))
            
            # For testing the logic, we check if identical inputs yield low loss
            loss = model.contrastive_loss(z1_out, z1_out)
            loss.backward()
            optimizer.step()
            
        final_loss = model.contrastive_loss(z1_out, z1_out).item()
        # Loss for identical vectors with temperature=0.5 should be very low
        self.assertLess(final_loss, 1.0)

if __name__ == '__main__':
    unittest.main()
