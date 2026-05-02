import torch
import numpy as np
from collections import deque

class RegionGrower:
    """
    Implements PrimitiveNet Region Growing for Instance Segmentation.
    Uses a discriminator to decide if adjacent faces belong to the same primitive.
    """
    def __init__(self, model, threshold=0.7):
        self.model = model
        self.threshold = threshold

    def segment(self, latent_embeds, edge_index):
        """
        Groups nodes into instances.
        latent_embeds: [N, 32]
        edge_index: [2, E]
        Returns: inst_labels [N] (0 to K-1)
        """
        N = latent_embeds.shape[0]
        inst_labels = torch.full((N,), -1, dtype=torch.long)
        
        # Build adjacency list
        adj = [[] for _ in range(N)]
        u, v = edge_index[0], edge_index[1]
        for i in range(len(u)):
            adj[u[i]].append(v[i])
            
        current_inst_id = 0
        
        for i in range(N):
            if inst_labels[i] != -1:
                continue
            
            # Start a new region
            queue = deque([i])
            inst_labels[i] = current_inst_id
            
            while queue:
                curr = queue.popleft()
                
                for neighbor in adj[curr]:
                    if inst_labels[neighbor] == -1:
                        # Query discriminator
                        # embed1: [1, 32], embed2: [1, 32]
                        with torch.no_grad():
                            prob = self.model.discriminate(
                                latent_embeds[curr].unsqueeze(0), 
                                latent_embeds[neighbor].unsqueeze(0)
                            )
                        
                        if prob > self.threshold:
                            inst_labels[neighbor] = current_inst_id
                            queue.append(neighbor)
            
            current_inst_id += 1
            
        return inst_labels

if __name__ == "__main__":
    # Test logic
    from cad_gnn_model import CADGNN
    model = CADGNN()
    grower = RegionGrower(model)
    
    latent = torch.randn((10, 32))
    edges = torch.tensor([[0, 1, 1, 2, 5, 6], [1, 0, 2, 1, 6, 5]], dtype=torch.long)
    
    labels = grower.segment(latent, edges)
    print(f"Segmented labels: {labels}")
