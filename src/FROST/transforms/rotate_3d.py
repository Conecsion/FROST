import torch
import torch.nn.functional as F
from FROST.transforms.quaternion import quaternion_apply
from FROST.transforms.so3_transform import axisang_to_quat

def rotate_3d_axisang(volumes: torch.Tensor, axisang:torch.Tensor):
    q = axisang_to_quat(axisang)
    return rotate_3d_quat(volumes, q)


def rotate_3d_quat(volumes: torch.Tensor,
              quaternions: torch.Tensor,
              device: torch.device | str = 'cpu') -> torch.Tensor:
    '''
    Rotate 3D volumes using quaternions in real space

    Args:
        volumes: [B, 1, D, D, D] or [D, D, D]
        quaternions: [B, 4] or [4] (w, x, y, z)
    Returns:
        rotated_volumes: [B, 1, D, D, D]
    '''

    volumes = volumes.to(device)
    quaternions = quaternions.to(device)

    channel_squeezed = False
    if volumes.dim() == 3:
        channel_squeezed = True
        volumes = volumes.unsqueeze(0).unsqueeze(0)
        quaternions = quaternions.unsqueeze(0)

    B, D = volumes.shape[0], volumes.shape[2]
    assert volumes.shape == (B, 1, D, D, D)
    assert quaternions.shape == (B, 4)

    # Revert quaternions rotations
    # When use grid_sample, the rotation is in the opposite direction
    quaternions *= torch.tensor([1, -1, -1, -1], device=device)

    # Normalize quaternions
    quaternions = quaternions / quaternions.norm(dim=1,
                                                 keepdim=True).clamp_min(1e-8)

    xs = torch.linspace(-1, 1, D, device=device)
    ys = torch.linspace(-1, 1, D, device=device)
    zs = torch.linspace(-1, 1, D, device=device)

    zz, yy, xx = torch.meshgrid(zs, ys, xs,
                                indexing='ij')  # each of shape [D, D, D]
    grid = torch.stack([xx, yy, zz], dim=-1)  # [D, D, D, 3]
    grid = grid.view(1, D, D, D, 3).expand(B, D, D, D, 3)  # [B, D, D, D, 3]

    # Apply rotation
    quaternions = quaternions.view(B, 1, 1, 1, 4).expand(B, D, D, D, 4)
    grid = quaternion_apply(quaternions, grid)

    # Sample
    out = F.grid_sample(volumes,
                        grid,
                        mode='bilinear',
                        padding_mode='zeros',
                        align_corners=True)

    if channel_squeezed:
        out = out.squeeze(0).squeeze(0)

    return out

if __name__ == '__main__':
    import mrcfile
    import sys
    import numpy as np
    with mrcfile.open(sys.argv[1], permissive=True) as mrc:
        volume = torch.from_numpy(mrc.data.astype(np.float32))
        ps = mrc.voxel_size.x

    q = torch.tensor([0.92388, 0, 0.38268, 0])  # 45 degree around y
    volume = rotate_3d(volume, q, device='cuda')

    with mrcfile.new(sys.argv[2], overwrite=True) as mrc:
        mrc.set_data(volume.cpu().numpy().astype(np.float32))
        mrc.voxel_size = ps
