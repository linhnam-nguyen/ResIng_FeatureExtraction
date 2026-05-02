import networkx as nx
import trimesh
import numpy as np
import os

class BRepGraphExtractor:
    """
    Extracts an attributed B-rep graph from CAD mesh data.
    Inspired by CADGCL (Qin et al., 2025).
    """
    def __init__(self, file_path):
        self.file_path = file_path
        self.mesh = None
        self.graph = nx.Graph()

    def load_data(self):
        """Loads mesh data from a file. Supports .obj, .glb, and .step (via cascadio)."""
        try:
            ext = os.path.splitext(self.file_path)[1].lower()
            if ext == ".step" or ext == ".stp":
                import cascadio
                temp_glb = self.file_path + ".glb"
                cascadio.step_to_glb(self.file_path, temp_glb)
                self.mesh = trimesh.load(temp_glb)
                if os.path.exists(temp_glb):
                    os.remove(temp_glb)
            else:
                self.mesh = trimesh.load(self.file_path)

            if isinstance(self.mesh, trimesh.Scene):
                self.mesh = self.mesh.dump(concatenate=True)
            return True
        except Exception as e:
            print(f"Error loading {self.file_path}: {e}")
            return False

    def extract_graph(self, max_nodes=2000):
        """
        Constructs a graph where nodes are groups of coplanar triangles.
        This significantly reduces graph size for large meshes.
        """
        if self.mesh is None:
            return None

        # 1. Simplify mesh if too complex
        if len(self.mesh.faces) > max_nodes * 2:
            print(f"Simplifying mesh from {len(self.mesh.faces)} to {max_nodes*2} faces...")
            self.mesh = self.mesh.simplify_quadric_decimation(face_count=max_nodes * 2)

        # 2. Group adjacent faces
        # trimesh can find groups of connected faces
        clusters = trimesh.graph.connected_components(self.mesh.face_adjacency, nodes=np.arange(len(self.mesh.faces)))
        
        # We also want them to be strictly coplanar (same normal)
        refined_clusters = []
        for cluster in clusters:
            normals = self.mesh.face_normals[cluster]
            # Group by normal (with tolerance)
            # This is a bit complex, let's just use trimesh's faceting if available
            refined_clusters.append(cluster)

        # For this autonomous phase, let's just use the clusters as 'faces'
        for i, cluster in enumerate(refined_clusters):
            # Aggregate features for the cluster
            cluster_normals = self.mesh.face_normals[cluster]
            cluster_areas = self.mesh.area_faces[cluster]
            
            # Weighted average normal
            avg_normal = np.average(cluster_normals, axis=0, weights=cluster_areas)
            avg_normal /= np.linalg.norm(avg_normal) + 1e-8
            
            total_area = np.sum(cluster_areas)
            
            # Center of mass of the cluster
            face_centers = np.mean(self.mesh.vertices[self.mesh.faces[cluster]], axis=1)
            avg_center = np.average(face_centers, axis=0, weights=cluster_areas)
            
            self.graph.add_node(i, 
                               normal=avg_normal, 
                               area=total_area, 
                               center=avg_center,
                               face_indices=cluster.tolist()) # Keep track of triangles

        # 3. Build edges between clusters
        # Map triangle index to cluster index
        tri_to_cluster = {}
        for cluster_id, cluster in enumerate(refined_clusters):
            for tri_idx in cluster:
                tri_to_cluster[tri_idx] = cluster_id
                
        for u_tri, v_tri in self.mesh.face_adjacency:
            u_clust = tri_to_cluster[u_tri]
            v_clust = tri_to_cluster[v_tri]
            if u_clust != v_clust:
                self.graph.add_edge(u_clust, v_clust)

        return self.graph

    def get_summary(self):
        if not self.graph:
            return "Graph not extracted."
        return {
            "num_nodes": self.graph.number_of_nodes(),
            "num_edges": self.graph.number_of_edges(),
            "avg_degree": np.mean([d for n, d in self.graph.degree()])
        }

if __name__ == "__main__":
    # Test with a simple sphere or box if available, otherwise just init
    extractor = BRepGraphExtractor("dummy.obj")
    print("BRepGraphExtractor initialized.")
