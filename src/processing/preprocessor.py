import os
import glob
import torch
import yaml
import numpy as np
from src.processing.mesh_extractor import BRepGraphExtractor
from torch_geometric.data import Data

class ABCPreprocessor:
    """
    Processes ABC Dataset chunks into graph data for PyTorch.
    Supports both OBJ and STEP files.
    """
    TYPE_MAP = {
        'Plane': 0,
        'Cylinder': 1,
        'Cone': 2,
        'Sphere': 3,
        'Torus': 4,
        'BSpline': 5,
        'Revolution': 6,
        'Extrusion': 7,
        'Other': 8
    }

    def __init__(self, chunk_dir, feat_dir, output_dir):
        self.chunk_dir = chunk_dir
        self.feat_dir = feat_dir
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

    def process_model(self, model_id, model_dir):
        """
        Processes a single model:
        1. Extract B-rep graph from geometry.
        2. Enrich with Labels (from feat.yml).
        3. Convert to PyTorch Geometric Data object.
        """
        # Look for geometry files (Prefer OBJ for ground truth labels)
        obj_files = glob.glob(os.path.join(model_dir, "*.obj"))
        step_files = glob.glob(os.path.join(model_dir, "*.step")) + glob.glob(os.path.join(model_dir, "*.stp"))
        
        geom_path = None
        if obj_files:
            geom_path = obj_files[0]
        elif step_files:
            geom_path = step_files[0]
        
        if not geom_path or not os.path.exists(geom_path):
            return None

        # Extract Graph
        extractor = BRepGraphExtractor(geom_path)
        if not extractor.load_data():
            return None
        
        graph = extractor.extract_graph()
        if not graph:
            return None

        # Node Features
        x = []
        for i in range(len(graph.nodes)):
            node = graph.nodes[i]
            feat = list(node['normal']) + [node['area']] + list(node['center'])
            x.append(feat)
        
        x = torch.tensor(x, dtype=torch.float)
        
        # Edges
        if not graph.edges:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        else:
            edge_index = []
            for u, v in graph.edges:
                edge_index.append([u, v])
                edge_index.append([v, u])
            edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()

        # Labels (from feat.yml)
        num_nodes = len(graph.nodes)
        y = torch.full((num_nodes,), self.TYPE_MAP['Other'], dtype=torch.long)
        inst = torch.full((num_nodes,), -1, dtype=torch.long)
        params = torch.zeros((num_nodes, 10), dtype=torch.float)
        
        # Find feat.yml for this model
        feat_model_dir = os.path.join(self.feat_dir, model_id)
        feat_files = glob.glob(os.path.join(feat_model_dir, "*_feat*.yml")) + glob.glob(os.path.join(feat_model_dir, "*features*.yml"))
        
        if feat_files:
            with open(feat_files[0], 'r') as f:
                try:
                    feat_data = yaml.safe_load(f)
                    patches = feat_data.get('patches') or feat_data.get('surfaces')
                    if patches:
                        # Build a triangle-to-surface map for quick lookup
                        tri_to_surf = {}
                        for s_id, patch in enumerate(patches):
                            for tri_idx in patch.get('face_indices', []):
                                tri_to_surf[tri_idx] = (s_id, patch)
                        
                        for i in range(num_nodes):
                            node = graph.nodes[i]
                            # Get triangle indices in this cluster
                            tri_indices = node.get('face_indices', [])
                            
                            # Majority vote for label/instance from triangles in cluster
                            votes = []
                            for tri_idx in tri_indices:
                                if tri_idx in tri_to_surf:
                                    votes.append(tri_to_surf[tri_idx])
                            
                            if votes:
                                # Pick the most frequent surface ID
                                from collections import Counter
                                s_ids = [v[0] for v in votes]
                                best_s_id = Counter(s_ids).most_common(1)[0][0]
                                
                                # Find the patch data for this surface
                                patch = next(v[1] for v in votes if v[0] == best_s_id)
                                
                                p_type = patch.get('type', 'Other')
                                label = self.TYPE_MAP.get(p_type, self.TYPE_MAP['Other'])
                                
                                loc = patch.get('location', [0.0, 0.0, 0.0])
                                z_axis = patch.get('z_axis', [0.0, 0.0, 0.0])
                                radius = patch.get('radius', 0.0)
                                
                                param_vec = [
                                    loc[0], loc[1], loc[2],
                                    z_axis[0], z_axis[1], z_axis[2],
                                    radius, 0.0, 0.0, 0.0
                                ]
                                
                                y[i] = label
                                params[i] = torch.tensor(param_vec, dtype=torch.float)
                                inst[i] = best_s_id
                except Exception as e:
                    print(f"Error parsing feat file for {model_id}: {e}")

        return Data(x=x, edge_index=edge_index, y=y, params=params, inst=inst, model_id=model_id)

    def process_all(self, limit=None):
        subdirs = [d for d in os.listdir(self.chunk_dir) if os.path.isdir(os.path.join(self.chunk_dir, d))]
        if limit:
            subdirs = subdirs[:limit]

        print(f"Processing {len(subdirs)} models...")
        for mid in subdirs:
            if mid == "00000000": continue
            print(f"Processing model {mid}...")
            model_dir = os.path.join(self.chunk_dir, mid)
            data = self.process_model(mid, model_dir)
            if data:
                torch.save(data, os.path.join(self.output_dir, f"{mid}.pt"))
                print(f"Saved {mid}.pt")

if __name__ == "__main__":
    processor = ABCPreprocessor(
        "data/abc_chunks/abc_0000_obj_v00", 
        "data/abc_chunks/abc_0000_feat_v00", 
        "data/processed_graphs"
    )
    processor.process_all(limit=100)
