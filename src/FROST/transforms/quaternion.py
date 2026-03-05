import torch
import kornia


# def quaternion_to_matrix(q: torch.Tensor) -> torch.Tensor:
#     '''
#     Convert quaternions to rotation matrices
#
#     Args:
#         q: (..., 4) quaternion, format (w, x, y, z)
#
#     Returns:
#         R: (..., 3, 3) rotation matrix
#     '''
#
#     # normalize for safety
#     q = q / q.norm(dim=-1, keepdim=True)
#
#     w, x, y, z = q.unbind(-1)
#
#     ww = w * w
#     xx = x * x
#     yy = y * y
#     zz = z * z
#
#     wx = w * x
#     wy = w * y
#     wz = w * z
#     xy = x * y
#     xz = x * z
#     yz = y * z
#
#     R = torch.stack([
#         ww + xx - yy - zz, 2 * (xy - wz), 2 * (xz + wy), 2 *
#         (xy + wz), ww - xx + yy - zz, 2 * (yz - wx), 2 * (xz - wy), 2 *
#         (yz + wx), ww - xx - yy + zz
#     ],
#                     dim=-1)
#
#     return R.reshape(q.shape[:-1] + (3, 3))  # (..., 3, 3)


def quaternion_apply(q: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    '''
    Apply quaternion rotation to 3D points

    Args:
        q: (..., 4) quaternion, format (w, x, y, z)
        points: (..., 3) 3D points

    Returns:
        rotated_points: (..., 3) rotated 3D points
    '''

    q = q.float()
    points = points.float()
    q = q / q.norm(dim=-1, keepdim=True)

    w = q[..., 0:1]  # (..., 1)
    v = q[..., 1:4]  # (..., 3)

    # cross product
    uv = torch.cross(v, points, dim=-1)  # (..., 3)
    uuv = torch.cross(v, uv, dim=-1)  # (..., 3)

    return points + 2. * (w * uv + uuv)  # (..., 3)

def random_quaternion(N:int, device='cpu') -> torch.Tensor:
    '''
    Generate N random unit quaternions
    Args:
        N: number of quaternions
    Returns:
        q: [N, 4] random unit quaternions
    '''
    q = torch.randn(N, 4).to(device)
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return q


# a = torch.randn(10,3)
# q = torch.randn(10, 4)
# q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
# print(quaternion_apply(q,a))
