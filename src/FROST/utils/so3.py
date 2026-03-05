import torch


def quat_to_rotmat(q):
    # Convert a normalized quaternion to a rotation matrix
    # q: [B, 4] (w, x, y, z) normalized
    w, x, y, z = q.unbind(-1)
    B = q.shape[0]

    R = torch.stack([
        1 - 2 * (y**2 + z**2), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 *
        (x * y + z * w), 1 - 2 * (x**2 + z**2), 2 * (y * z - x * w), 2 *
        (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x**2 + y**2)
    ],
                    dim=-1).reshape(B, 3, 3)

    return R


def so3_log(R: torch.Tensor) -> torch.Tensor:
    '''
    Compute the logarithm map from SO(3) to so(3)

    Args:
        R: [B, 3, 3] rotation matrices
    Returns:
        omega: [B, 3] rotation vectors
    '''
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_theta = (trace - 1) / 2
    cos_theta = torch.clamp(cos_theta, -1 + 1e-6, 1 - 1e-6)

    theta = torch.acos(cos_theta)

    wx = R[..., 2, 1] - R[..., 1, 2]
    wy = R[..., 0, 2] - R[..., 2, 0]
    wz = R[..., 1, 0] - R[..., 0, 1]

    w = torch.stack([wx, wy, wz], dim=-1)

    sin_theta = torch.sin(theta)
    scale = theta / (2 * sin_theta)
    scale = torch.where(theta < 1e-5, torch.ones_like(scale), scale)

    return scale.unsqueeze(-1) * w


if __name__ == "__main__":
    q = torch.tensor([[1, 0, 0, 0]])
    R = quat_to_rotmat(q)
    print(R)
