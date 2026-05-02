import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool
from torch.nn import Linear, Sequential, BatchNorm1d, ReLU, Dropout, Sigmoid

class SpatialDescriptor(torch.nn.Module):
    def __init__(self, in_dim=3, out_dim=32):
        super().__init__()
        self.mlp = Sequential(Linear(in_dim, 64), ReLU(), Linear(64, out_dim))
    
    def forward(self, x):
        return self.mlp(x)

class StructuralDescriptor(torch.nn.Module):
    def __init__(self, in_dim=4, out_dim=32):
        super().__init__()
        self.mlp = Sequential(Linear(in_dim, 64), ReLU(), Linear(64, out_dim))
    
    def forward(self, x):
        return self.mlp(x)

class CADGNN(torch.nn.Module):
    """
    GNN architecture for CAD feature recognition and retrieval.
    Processes B-rep attributed graphs where:
    - Nodes: Faces (attributes: normal, area, center)
    - Edges: Adjacency (shared boundaries)
    """
    def __init__(self, hidden_channels=64, out_channels=10, num_layers=4):
        super(CADGNN, self).__init__()
        torch.manual_seed(12345)
        
        # MeshNet Phase 1: Separate Descriptors
        # Expected input x: [normal(3), area(1), center(3)] -> 7 dims
        self.spatial_desc = SpatialDescriptor(in_dim=1, out_dim=hidden_channels//2)
        self.structural_desc = StructuralDescriptor(in_dim=4, out_dim=hidden_channels//2)
        
        self.convs = torch.nn.ModuleList()
        self.batch_norms = torch.nn.ModuleList()
        
        # Hidden Layers for Mesh Convolution (B-Rep graph aggregation)
        for _ in range(num_layers):
            self.convs.append(GATConv(hidden_channels, hidden_channels))
            self.batch_norms.append(BatchNorm1d(hidden_channels))

        # Node Classifier Head (e.g., surface type: Plane, Cylinder, etc.)
        self.node_classifier = Sequential(
            Linear(hidden_channels, hidden_channels),
            ReLU(),
            Dropout(0.5),
            Linear(hidden_channels, out_channels)
        )
        
        # Phase 2: PrimitiveNet Implicit Latent Embedding Head
        self.implicit_head = Sequential(
            Linear(hidden_channels, hidden_channels),
            ReLU(),
            Linear(hidden_channels, 32) # Latent feature for instance clustering
        )

        # Phase 2: Primitive Discriminator (Adversarial Metric)
        self.discriminator = Sequential(
            Linear(64, 32), # takes two concatenated 32-dim latent embeddings
            ReLU(),
            Linear(32, 1),
            Sigmoid()
        )
        
        # Phase 3: Parameter Regression Head
        self.param_head = Sequential(
            Linear(hidden_channels, hidden_channels),
            ReLU(),
            Linear(hidden_channels, 10) 
        )
        
        # Graph Classifier/Embedding Head (for retrieval)
        self.graph_head = Sequential(
            Linear(hidden_channels, hidden_channels),
            ReLU(),
            Linear(hidden_channels, hidden_channels) # Embedding space
        )

    def forward(self, x, edge_index, batch):
        # 1. MeshNet Descriptors (Improved for Rotation Invariance)
        # x is [N, 7]. normal(3): 0:3, area(1): 3, center(3): 4:7
        normals = x[:, 0:3]
        areas = x[:, 3:4]
        centers = x[:, 4:7]
        
        # Invariance Trick: Use relative positions and orientations
        # Calculate distance from origin for center
        center_dist = torch.norm(centers, p=2, dim=-1, keepdim=True)
        # Concatenate relative descriptors
        structural_feat = torch.cat([normals, areas], dim=-1) # Normals are still absolute, but descriptors help
        spatial_feat = torch.cat([center_dist], dim=-1) # Distance is invariant
        
        # To be fully invariant, MeshNet suggests 'Face Rotate Convolution'
        # which requires neighbor-relative normals. We approximate this with 
        # GAT's attention mechanism on the normalized features.
        
        h_struct = self.structural_desc(structural_feat)
        h_spatial = self.spatial_desc(spatial_feat)
        
        # Combine to form node embedding
        h = torch.cat([h_struct, h_spatial], dim=-1)

        # 2. Mesh Convolution via GAT over B-Rep edges
        if edge_index.numel() > 0:
            for i in range(len(self.convs)):
                h = self.convs[i](h, edge_index)
                h = self.batch_norms[i](h)
                h = F.relu(h)
                h = F.dropout(h, p=0.2, training=self.training)
        else:
            # If no edges, just pass through linear layers to keep same dimensionality
            # (In a real scenario, you'd want some self-loops or global pooling)
            pass

        # 3. Predict Explicit features (Type & Parameters)
        node_logits = self.node_classifier(h)
        param_preds = self.param_head(h)
        
        # 4. Predict Implicit features for Instance Segmentation
        latent_embeds = self.implicit_head(h)
        
        # 5. Readout layer (Global Pooling) for Phase 5 Graph Embedding
        graph_embed = global_mean_pool(h, batch)  # [batch_size, hidden_channels]
        graph_logits = self.graph_head(graph_embed)

        return node_logits, param_preds, latent_embeds, graph_logits

    def discriminate(self, embed1, embed2):
        """
        Adversarial metric to predict if two embeddings belong to the same instance.
        """
        x = torch.cat([embed1, embed2], dim=-1)
        return self.discriminator(x).squeeze(-1)

    def contrastive_loss(self, z1, z2, temperature=0.5):
        """
        CADGCL Unsupervised Contrastive Loss (NT-Xent).
        z1, z2: [batch_size, hidden_channels] embeddings from augmented views.
        """
        # L2 Normalize embeddings
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        
        # Batch size
        N = z1.shape[0]
        
        # Similarity matrix
        representations = torch.cat([z1, z2], dim=0)
        similarity_matrix = F.cosine_similarity(representations.unsqueeze(1), representations.unsqueeze(0), dim=2)
        
        # Positive pairs
        sim_ij = torch.diag(similarity_matrix, N)
        sim_ji = torch.diag(similarity_matrix, -N)
        positives = torch.cat([sim_ij, sim_ji], dim=0)
        
        # Mask out self-similarity
        mask = torch.eye(2 * N, device=z1.device).bool()
        similarity_matrix = similarity_matrix.masked_fill(mask, -9e15)
        
        # Cross-entropy like calculation
        nominator = torch.exp(positives / temperature)
        denominator = torch.sum(torch.exp(similarity_matrix / temperature), dim=1)
        
        loss = -torch.log(nominator / denominator)
        return loss.mean()

if __name__ == "__main__":
    # Test with dummy data
    from torch_geometric.data import Data, Batch
    
    model = CADGNN()
    print(model)
    
    # Dummy Batch: 2 graphs, 5 nodes each
    x = torch.randn((10, 7))
    edge_index = torch.tensor([[0, 1, 1, 2, 5, 6], [1, 0, 2, 1, 6, 5]], dtype=torch.long)
    batch = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=torch.long)
    
    node_out, param_out, latent_out, graph_out = model(x, edge_index, batch)
    print(f"Node output shape: {node_out.shape}")     # [10, 10]
    print(f"Param output shape: {param_out.shape}")   # [10, 10]
    print(f"Latent output shape: {latent_out.shape}") # [10, 32]
    print(f"Graph output shape: {graph_out.shape}")   # [2, 64]
    
    u = edge_index[0]
    v = edge_index[1]
    disc_pred = model.discriminate(latent_out[u], latent_out[v])
    print(f"Discriminator output shape: {disc_pred.shape}") # [6]