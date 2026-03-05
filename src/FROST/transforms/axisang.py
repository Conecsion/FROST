import torch
from FROST.transforms.quaternion import random_quaternion, quaternion_apply
from FROST.transforms.so3_transform import quat_to_axisang, axisang_to_quat


def random_axisang(N: int, device='cpu'):
    q = random_quaternion(N, device=device)  # [N, 4]
    axisang = quat_to_axisang(q)  # [N, 3]
    return axisang


# def axisang_apply(axisang:torch.Tensor, points):
#     q = axisang_to_quat(axisang)
#     return quaternion_apply(q, points)


def axisang_apply(axisang: torch.Tensor,
                  pts: torch.Tensor,
                  eps: float = 1e-8) -> torch.Tensor:
    """
    Apply axis-angle rotation to points.
    axisang: (..., 3) rotation vector (axis * angle), radians
    pts: (..., 3)
    returns: rotated pts (..., 3)

    This is a Rodrigues implementation; fully differentiable.
    """

    def _safe_norm(x: torch.Tensor,
                   dim: int = -1,
                   eps: float = 1e-8,
                   keepdim: bool = False) -> torch.Tensor:
        return torch.sqrt(
            torch.clamp((x * x).sum(dim=dim, keepdim=keepdim), min=eps))

    # theta = ||a||
    theta = _safe_norm(axisang, dim=-1, eps=eps, keepdim=True)  # (...,1)
    axis = axisang / theta  # (...,3)

    # Rodrigues: p' = p*c + (k×p)*s + k*(k·p)*(1-c)
    c = torch.cos(theta)
    s = torch.sin(theta)

    k = axis
    p = pts

    kxp = torch.cross(k, p, dim=-1)
    kdp = (k * p).sum(dim=-1, keepdim=True)

    return p * c + kxp * s + k * kdp * (1.0 - c)
