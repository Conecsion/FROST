import torch
import torch.nn.functional as F
import numpy as np
import math
from typing import Tuple, Optional, Union
from FROST.transforms.filter import lowpass_filter


def create_sphere_mask(volume: torch.Tensor,
                       radius: float,
                       center: Optional[Tuple[float, float, float]] = None,
                       edge_width: float = 3.0,
                       soft_mask: bool = True) -> torch.Tensor:
    '''
    Create a sphere mask

    Args:
        volume: the 3D volume (D, H, W)
        radius: Inner radius of sphere in voxels
        center: Center coordinates (z, y, x). If None, use volume center
        edge_width: Width of soft edge transition (raised cosine)
        soft_mask: Whether to use soft edges (True) or hard edges (False)

    Returns:
        Mask tensor with values in [0, 1]
    '''

    D, H, W = volume.shape
    device = volume.device

    # Create coordinate grids
    z, y, x = torch.meshgrid(torch.arange(D, device=device,
                                          dtype=torch.float32),
                             torch.arange(H, device=device,
                                          dtype=torch.float32),
                             torch.arange(W, device=device,
                                          dtype=torch.float32),
                             indexing='ij')

    # Set origin at center
    if center is None:
        center_z, center_y, center_x = D // 2, H // 2, W // 2
    else:
        center_z, center_y, center_x = center

    # Calculate distance from center
    dz = z - center_z
    dy = y - center_y
    dx = x - center_x
    distance = torch.sqrt(dz**2 + dy**2 + dx**2)

    # Create mask
    if soft_mask and edge_width > 0:
        # Soft mask with raised cosine edges
        outer_radius = radius + edge_width
        mask = torch.ones_like(distance)

        # Outside outer radius
        mask[distance > outer_radius] = 0.
        # Inside inner radius
        mask[distance < radius] = 1.0
        # Transition region with raised cosine
        transition_mask = (distance >= radius) & (distance <= outer_radius)
        if torch.any(transition_mask):
            # Raised cosine fromula: 0.5 - 0.5 * cos(π * (r_outer - d) / edge_width)
            d_trans = distance[transition_mask]
            raised_cosine = 0.5 - 0.5 * torch.cos(
                math.pi * (outer_radius - d_trans) / edge_width)
            mask[transition_mask] = raised_cosine

    else:
        # Hard mask
        mask = (distance <= radius).float()

    return mask


def automatic_threshold(volume: torch.Tensor,
                        method: str = 'otsu',
                        percentile: float = 95) -> float:
    '''
    Automatically determine threshold for mask generation
    '''

    volume_np = volume.cpu().numpy()
    if method == 'otsu':
        from skimage.filters import threshold_otsu
        threshold = threshold_otsu(volume_np)
    elif method == 'percentile':
        threshold = np.percentile(volume_np, percentile)
    elif method == 'adaptive':
        # mean + 2 * std
        threshold = np.mean(volume_np) + 2 * np.std(volume_np)
    else:
        raise ValueError(f"Unknown thresholding method: {method}")
    return float(threshold)


def add_soft_edges(mask: torch.Tensor, edge_width: float) -> torch.Tensor:
    '''
    Add soft edges to binary mask using distance transform

    Args:
        mask: Binary mask tensor
        edge_width: Width of soft edge transition

    Returns:
        Soft-edged mask
    '''
    from scipy.ndimage import distance_transform_edt as dte

    device = mask.device
    mask_np = mask.cpu().numpy()

    # Distance transform from mask boundary
    distance_inside = dte(mask_np)
    distance_outside = dte(1 - mask_np)

    # Create soft edge using sigmoid
    edge_region = (distance_inside <= edge_width) | (distance_outside
                                                     <= edge_width)
    soft_mask = np.zeros_like(mask_np)

    # Inside mask
    soft_mask[mask_np > 0.5] = 1.0

    # Edge region - smooth transition
    if np.any(edge_region):
        edge_distance = distance_inside[edge_region]
        edge_width = 1.0 / (1.0 + np.exp(-(edge_distance - edge_width / 2) /
                                         (edge_width / 6)))
        soft_mask[edge_region] = edge_width

    return torch.from_numpy(soft_mask).float().to(device)


def create_automatic_mask(volume: torch.Tensor,
                          voxel_size: float,
                          cutoff_resolution: float = 30,
                          threshold_method: str = 'otsu',
                          min_object_size: int = 1000,
                          soft_edge_width: float = 3.0,
                          filter_type: str = 'gaussian') -> torch.Tensor:
    '''
    Create automatic protein mask from volume.

    Args:
        volume: Input 3D tensor (D, H, W)
        voxel_size: float, size of each voxel in Angstrom
        cutoff_resolution: Lowpass filter cutoff resolution in Angstrom
        threshold_method: 'otsu' | 'percentile' | 'adaptive'
        min_object_size: Minimum size of connected components to keep
        soft_edge_width: Width of soft edge transition in voxels
        filter_type: 'gaussian' | 'butterworth' | 'ideal'
    '''
    # Step 1: Lowpass filter to isoloate protein density
    lowpass_volume = lowpass_filter(volume, voxel_size, cutoff_resolution,
                                    filter_type)

    # Step 2: Automatic thresholding
    threshold = automatic_threshold(lowpass_volume, threshold_method)
    binary_mask = (lowpass_volume > threshold).float()

    # Step 3: Add soft edges
    if soft_edge_width > 0:
        final_mask = add_soft_edges(binary_mask, soft_edge_width)
    else:
        final_mask = binary_mask
    
    return final_mask


def apply_mask(volume: torch.Tensor,
               mask: torch.Tensor,
               replace_with_mean: bool = True,
               mean_value: Optional[float] = None) -> torch.Tensor:
    assert volume.dim() == 3
    if replace_with_mean:
        if mean_value is None:
            protein_density = volume[mask >
                                     0.5]  # Use threshold to avoid edge effects
            background_value = torch.mean(protein_density) if len(
                protein_density) > 0 else 0.0
        else:
            background_value = mean_value
    else:
        background_value = 0.0

    # Apply mask: masked_volume = original * mask + background * (1 - mask)
    masked_volume = volume * mask + background_value * (1 - mask)
    return masked_volume


if __name__ == '__main__':
    import mrcfile
    with mrcfile.open('emd_15868.map') as mrc:
        ps = mrc.voxel_size.x
        data = np.array(mrc.data, dtype=np.float32)
    volume = torch.from_numpy(data)
    mask = create_automatic_mask(volume, voxel_size=ps, cutoff_resolution=10)
    filtered = apply_mask(volume, mask)
    filtered = filtered.cpu().numpy()
    # data = torch.from_numpy(data).cuda()
    # mask = create_sphere_mask((480,480,480), 100)
    # filtered = apply_mask(data, mask)
    # filtered = filtered.cpu().numpy()
    with mrcfile.new('masked_emd_15868_10A.map', overwrite=True) as mrc:
        mrc.set_data(filtered.astype(np.float32))
        mrc.voxel_size = ps
