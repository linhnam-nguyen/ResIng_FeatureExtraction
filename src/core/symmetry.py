import torch
import numpy as np

class SymmetryDetector:
    """
    Implements Phase 4: Symmetry Detection and Topological Refinement.
    Analyzes fitted primitives to detect global and partial symmetries,
    and regularizes quasi-symmetric primitives to be perfectly symmetric.
    """
    def __init__(self, angle_tolerance_deg=5.0, distance_tolerance=0.05, radius_tolerance=0.05):
        self.angle_tol = np.cos(np.radians(angle_tolerance_deg))
        self.dist_tol = distance_tolerance
        self.rad_tol = radius_tolerance

    def _normalize_vector(self, v):
        norm = torch.norm(v, p=2, dim=-1, keepdim=True)
        # Avoid division by zero
        return v / torch.clamp(norm, min=1e-8)

    def _are_parallel(self, v1, v2):
        dot_product = torch.abs(torch.sum(v1 * v2, dim=-1))
        return dot_product > self.angle_tol

    def _are_orthogonal(self, v1, v2):
        dot_product = torch.abs(torch.sum(v1 * v2, dim=-1))
        return dot_product < (1.0 - self.angle_tol) # roughly ~0

    def regularize(self, node_preds, param_preds, edge_index=None):
        """
        Regularize parameters based on detected symmetries.
        node_preds: [N] tensor of predicted primitive types (0=Plane, 1=Cylinder, etc.)
        param_preds: [N, 10] tensor of geometric parameters
                     [loc_x, loc_y, loc_z, z_x, z_y, z_z, radius, p7, p8, p9]
        """
        N = node_preds.shape[0]
        reg_params = param_preds.clone()

        # Extract components
        locs = reg_params[:, 0:3]
        z_axes = self._normalize_vector(reg_params[:, 3:6])
        radii = reg_params[:, 6]

        # 1. Cylinder Regularization (Parallelism & Identical Radii)
        # Find all cylinders
        cyl_indices = (node_preds == 1).nonzero(as_tuple=True)[0]
        
        # Simple pairwise check for cylinders
        for i in range(len(cyl_indices)):
            for j in range(i + 1, len(cyl_indices)):
                idx1 = cyl_indices[i]
                idx2 = cyl_indices[j]

                # Check if parallel
                if self._are_parallel(z_axes[idx1], z_axes[idx2]):
                    # Make them perfectly parallel by averaging their axes
                    avg_axis = self._normalize_vector((z_axes[idx1] + z_axes[idx2]) / 2.0)
                    z_axes[idx1] = avg_axis
                    z_axes[idx2] = avg_axis
                    
                    # If they are parallel, check if they are coaxial (same line)
                    # Vector from loc1 to loc2 should be parallel to z_axis
                    loc_diff = self._normalize_vector(locs[idx2] - locs[idx1])
                    if torch.norm(locs[idx2] - locs[idx1]) < self.dist_tol or self._are_parallel(loc_diff, avg_axis):
                        # Make them coaxial (share same line)
                        # Project loc2 onto the line of loc1
                        diff = locs[idx2] - locs[idx1]
                        proj_len = torch.sum(diff * avg_axis)
                        proj_point = locs[idx1] + proj_len * avg_axis
                        # If distance to line is small, snap it
                        if torch.norm(locs[idx2] - proj_point) < self.dist_tol:
                            locs[idx2] = proj_point

                # Check for identical radii
                if torch.abs(radii[idx1] - radii[idx2]) < self.rad_tol:
                    avg_rad = (radii[idx1] + radii[idx2]) / 2.0
                    radii[idx1] = avg_rad
                    radii[idx2] = avg_rad

        # 2. Update params
        reg_params[:, 0:3] = locs
        reg_params[:, 3:6] = z_axes
        reg_params[:, 6] = radii

        return reg_params

if __name__ == '__main__':
    # Simple test
    detector = SymmetryDetector()
    node_preds = torch.tensor([1, 1]) # Two cylinders
    # Cylinder 1: radius 1.0, axis Z
    # Cylinder 2: radius 1.02, axis almost Z
    param_preds = torch.tensor([
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0,0,0],
        [0.0, 0.0, 5.0, 0.0, 0.05, 0.99, 1.02, 0,0,0]
    ])
    
    print("Original Params:")
    print(param_preds)
    reg_params = detector.regularize(node_preds, param_preds)
    print("\nRegularized Params:")
    print(reg_params)
