import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool
from torch.nn import Linear, Sequential, ReLU

class SemanticGNN(torch.nn.Module):
    """
    GNN for Phase 5: Semantic Feature Recognition.
    Operates on the primitive-level B-rep graph (ABRG).
    Classifies nodes into semantic CAD features (e.g., pocket face, hole face).
    """
    def __init__(self, in_channels=20, hidden_channels=64, out_channels=10):
        super(SemanticGNN, self).__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.classifier = Sequential(
            Linear(hidden_channels, hidden_channels),
            ReLU(),
            Linear(hidden_channels, out_channels)
        )

    def forward(self, x, edge_index, batch):
        h = self.conv1(x, edge_index)
        h = F.relu(h)
        h = self.conv2(h, edge_index)
        h = F.relu(h)
        
        # We can do node-level classification (which semantic feature this primitive belongs to)
        return self.classifier(h)

if __name__ == "__main__":
    model = SemanticGNN()
    print(model)
    # Dummy ABRG
    x = torch.randn((5, 20)) # 5 primitives
    edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
    out = model(x, edge_index, None)
    print(f"Semantic output shape: {out.shape}")
