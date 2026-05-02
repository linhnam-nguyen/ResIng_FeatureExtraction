import torch
import numpy as np
import networkx as nx

class BRepGraphGenerator:
    """
    Phase 5: B-Rep Generation and Attributed Graph Construction.
    Converts segmented primitive instances into a topological B-rep graph.
    """
    def __init__(self, angle_tolerance_deg=5.0):
        self.angle_tol = np.cos(np.radians(angle_tolerance_deg))

    def generate(self, instances, adjacency_matrix):
        """
        instances: List of dicts from CADFeatureExtractor.process_file
        adjacency_matrix: Boolean matrix of face-level adjacency
        Returns: nx.Graph (Nodes = Primitives, Edges = Topological Intersections)
        """
        G = nx.Graph()
        
        # 1. Add primitive nodes
        for i, inst in enumerate(instances):
            G.add_node(i, 
                       type=inst['type'], 
                       type_name=inst['type_name'],
                       params=inst['parameters'],
                       num_faces=inst['num_faces'])
            
        # 2. Add edges based on topological connectivity
        # If any face in Instance A is adjacent to any face in Instance B,
        # then Instance A and Instance B intersect in the B-rep.
        num_inst = len(instances)
        for i in range(num_inst):
            for j in range(i + 1, num_inst):
                # We need the original face indices to check adjacency_matrix
                # This requires passing face_to_inst mapping
                pass

        return G

    def extract_semantic_features(self, G):
        """
        Rule-based and GNN-ready semantic feature recognition.
        Detects higher-level CAD features.
        """
        features = []
        
        # 1. Rule: Countersunk Hole (Cylinder + Cone)
        # 2. Rule: Through Hole / Pattern (Adjacent Coaxial Cylinders)
        # 3. Rule: Fillet (Small radius cylinders adjacent to planes)
        
        node_indices = list(G.nodes())
        for i in range(len(node_indices)):
            for j in range(i + 1, len(node_indices)):
                u, v = node_indices[i], node_indices[j]
                if not G.has_edge(u, v): continue
                
                node_u = G.nodes[u]
                node_v = G.nodes[v]
                
                # Coaxial Check
                axis_u = torch.tensor(node_u['parameters'][3:6])
                axis_v = torch.tensor(node_v['parameters'][3:6])
                dot = torch.abs(torch.dot(axis_u, axis_v))
                coaxial = dot > self.angle_tol
                
                # Rule: Countersunk Hole
                if coaxial and ((node_u['type'] == 1 and node_v['type'] == 2) or \
                               (node_u['type'] == 2 and node_v['type'] == 1)):
                    features.append({'type': 'Countersunk Hole', 'components': [u, v]})
                
                # Rule: Fillet (Cylinder with small radius between two faces)
                if node_u['type'] == 1 and node_u['parameters'][6] < 0.1: # Threshold for fillet
                    features.append({'type': 'Fillet/Round', 'components': [u]})

        return features

if __name__ == "__main__":
    # Test stub
    gen = BRepGraphGenerator()
    print("BRepGraphGenerator ready for Phase 5.")
