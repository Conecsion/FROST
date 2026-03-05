import torch


def _safe_norm(x: torch.Tensor,
               dim: int = -1,
               eps: float = 1e-8,
               keepdim: bool = False) -> torch.Tensor:
    return torch.sqrt(
        torch.clamp((x * x).sum(dim=dim, keepdim=keepdim), min=eps))


def normalize_quat(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Normalize quaternion. q shape (..., 4), format (w, x, y, z).
    """
    return q / _safe_norm(q, dim=-1, eps=eps, keepdim=True)


def quat_to_rotmat(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    '''
    q: (..., 4) [w, x, y, z]
    returns R: (..., 3, 3)
    '''
    q = normalize_quat(q, eps=eps)
    w, x, y, z = q.unbind(dim=-1)

    # Compute entries
    ww = w * w
    xx = x * x
    yy = y * y
    zz = z * z

    wx = w * x
    wy = w * y
    wz = w * z
    xy = x * y
    xz = x * z
    yz = y * z

    # R = [[1-2(yy+zz), 2(xy-wz),   2(xz+wy)],
    #      [2(xy+wz),   1-2(xx+zz), 2(yz-wx)],
    #      [2(xz-wy),   2(yz+wx),   1-2(xx+yy)]]
    m00 = 1.0 - 2.0 * (yy + zz)
    m01 = 2.0 * (xy - wz)
    m02 = 2.0 * (xz + wy)

    m10 = 2.0 * (xy + wz)
    m11 = 1.0 - 2.0 * (xx + zz)
    m12 = 2.0 * (yz - wx)

    m20 = 2.0 * (xz - wy)
    m21 = 2.0 * (yz + wx)
    m22 = 1.0 - 2.0 * (xx + yy)

    R = torch.stack(
        [
            torch.stack([m00, m01, m02], dim=-1),
            torch.stack([m10, m11, m12], dim=-1),
            torch.stack([m20, m21, m22], dim=-1),
        ],
        dim=-2,
    )
    return R


def rotmat_to_quat(R: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Rotation matrix -> Quaternion (w, x, y, z).
    R: (..., 3, 3)
    returns q: (..., 4)
    Notes:
      - This is a standard branch-based stable conversion.
      - Output is normalized (up to numerical error).
    """
    # Ensure shape
    if R.shape[-2:] != (3, 3):
        raise ValueError(f"R must have shape (...,3,3), got {R.shape}")

    m00 = R[..., 0, 0]
    m11 = R[..., 1, 1]
    m22 = R[..., 2, 2]
    trace = m00 + m11 + m22

    # Allocate
    q = torch.empty((*R.shape[:-2], 4), dtype=R.dtype, device=R.device)

    # Branches
    cond0 = trace > 0.0

    # When trace > 0
    s0 = torch.sqrt(torch.clamp(trace + 1.0, min=eps)) * 2.0  # s = 4*w
    w0 = 0.25 * s0
    x0 = (R[..., 2, 1] - R[..., 1, 2]) / s0
    y0 = (R[..., 0, 2] - R[..., 2, 0]) / s0
    z0 = (R[..., 1, 0] - R[..., 0, 1]) / s0

    # Otherwise pick the largest diagonal
    cond1 = (m00 >= m11) & (m00 >= m22) & (~cond0)
    s1 = torch.sqrt(torch.clamp(1.0 + m00 - m11 - m22,
                                min=eps)) * 2.0  # s = 4*x
    w1 = (R[..., 2, 1] - R[..., 1, 2]) / s1
    x1 = 0.25 * s1
    y1 = (R[..., 0, 1] + R[..., 1, 0]) / s1
    z1 = (R[..., 0, 2] + R[..., 2, 0]) / s1

    cond2 = (m11 > m00) & (m11 >= m22) & (~cond0) & (~cond1)
    s2 = torch.sqrt(torch.clamp(1.0 + m11 - m00 - m22,
                                min=eps)) * 2.0  # s = 4*y
    w2 = (R[..., 0, 2] - R[..., 2, 0]) / s2
    x2 = (R[..., 0, 1] + R[..., 1, 0]) / s2
    y2 = 0.25 * s2
    z2 = (R[..., 1, 2] + R[..., 2, 1]) / s2

    cond3 = (~cond0) & (~cond1) & (~cond2)
    s3 = torch.sqrt(torch.clamp(1.0 + m22 - m00 - m11,
                                min=eps)) * 2.0  # s = 4*z
    w3 = (R[..., 1, 0] - R[..., 0, 1]) / s3
    x3 = (R[..., 0, 2] + R[..., 2, 0]) / s3
    y3 = (R[..., 1, 2] + R[..., 2, 1]) / s3
    z3 = 0.25 * s3

    # Select
    q0 = torch.stack([w0, x0, y0, z0], dim=-1)
    q1 = torch.stack([w1, x1, y1, z1], dim=-1)
    q2 = torch.stack([w2, x2, y2, z2], dim=-1)
    q3 = torch.stack([w3, x3, y3, z3], dim=-1)

    q = torch.where(cond0[..., None], q0, q)
    q = torch.where(cond1[..., None], q1, q)
    q = torch.where(cond2[..., None], q2, q)
    q = torch.where(cond3[..., None], q3, q)

    return normalize_quat(q, eps=eps)


def axisang_to_rotmat(axisang: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Axis-angle (rotation vector) -> Rotation matrix via Rodrigues.
    axisang: (..., 3), direction=axis, magnitude=angle (radians)
    returns R: (..., 3, 3)
    """
    if axisang.shape[-1] != 3:
        raise ValueError(
            f"axisang must have shape (...,3), got {axisang.shape}")

    theta = _safe_norm(axisang, dim=-1, eps=eps, keepdim=True)  # (...,1)
    axis = axisang / theta  # safe due to eps in norm

    ax, ay, az = axis.unbind(dim=-1)  # each (...)
    zeros = torch.zeros_like(ax)

    # Skew-symmetric K
    K = torch.stack(
        [
            torch.stack([zeros, -az, ay], dim=-1),
            torch.stack([az, zeros, -ax], dim=-1),
            torch.stack([-ay, ax, zeros], dim=-1),
        ],
        dim=-2,
    )  # (...,3,3)

    I = torch.eye(3, device=axisang.device,
                  dtype=axisang.dtype).expand(*axisang.shape[:-1], 3, 3)

    # Use stable sin(theta)/theta and (1-cos)/theta^2 for small angles
    th = theta[..., 0]  # (...)
    th2 = th * th

    # sinc = sin(th)/th
    sinc = torch.where(th2 > 1e-12,
                       torch.sin(th) / th, 1.0 - th2 / 6.0 + th2 * th2 / 120.0)
    # c = (1 - cos(th)) / th^2
    one_minus_cos_over_th2 = torch.where(
        th2 > 1e-12,
        (1.0 - torch.cos(th)) / th2,
        0.5 - th2 / 24.0 + th2 * th2 / 720.0,
    )

    sinc = sinc[..., None, None]
    one_minus_cos_over_th2 = one_minus_cos_over_th2[..., None, None]

    R = I + sinc * K + one_minus_cos_over_th2 * (K @ K)
    return R


def rotmat_to_axisang(R: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Rotation matrix -> axis-angle (rotation vector).
    R: (...,3,3)
    returns axisang: (...,3)
    Notes:
      - Uses log-map with care near 0 and near pi.
      - Output magnitude in [0, pi] (up to numerical issues).
    """
    if R.shape[-2:] != (3, 3):
        raise ValueError(f"R must have shape (...,3,3), got {R.shape}")

    # cos(theta) = (trace(R)-1)/2
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_theta = (tr - 1.0) * 0.5
    cos_theta = torch.clamp(cos_theta, -1.0 + 1e-6,
                            1.0 - 1e-6)  # avoid acos nan
    theta = torch.acos(cos_theta)  # (...)

    # vee(R - R^T) = 2 sin(theta) * axis
    rx = R[..., 2, 1] - R[..., 1, 2]
    ry = R[..., 0, 2] - R[..., 2, 0]
    rz = R[..., 1, 0] - R[..., 0, 1]
    v = torch.stack([rx, ry, rz], dim=-1)  # (...,3)

    sin_theta = torch.sin(theta)

    # General case: axis = v / (2 sin(theta))
    denom = 2.0 * torch.clamp(sin_theta, min=eps)
    axis_general = v / denom[..., None]
    axisang_general = axis_general * theta[..., None]

    # Near zero: use first-order approx axisang ≈ 0.5 * vee(R - R^T)
    small = theta < 1e-4
    axisang_small = 0.5 * v

    # Near pi: need special handling because sin(theta) ~ 0
    # Use diagonal elements to recover axis; choose the largest component for stability.
    near_pi = (torch.pi - theta) < 1e-3

    # Compute axis from (R + I)/2 = axis axis^T when theta ~ pi
    RpI = 0.5 * (R + torch.eye(3, device=R.device, dtype=R.dtype).expand_as(R))
    # Extract candidate axis from columns/rows of RpI
    axis_pi = torch.empty_like(v)
    # pick the largest diagonal
    diag = torch.stack([RpI[..., 0, 0], RpI[..., 1, 1], RpI[..., 2, 2]],
                       dim=-1)  # (...,3)
    idx = torch.argmax(diag, dim=-1)  # (...,)

    # gather the corresponding column as axis (since RpI ≈ axis axis^T)
    # Build three candidates
    c0 = RpI[..., :, 0]
    c1 = RpI[..., :, 1]
    c2 = RpI[..., :, 2]
    # select by idx
    axis_pi = torch.where((idx == 0)[..., None], c0,
                          torch.where((idx == 1)[..., None], c1, c2))
    axis_pi = axis_pi / _safe_norm(axis_pi, dim=-1, eps=eps, keepdim=True)

    # Fix sign ambiguity using v (which is ~ 0) is not reliable; keep as-is.
    axisang_pi = axis_pi * theta[..., None]

    # Combine
    axisang = torch.where(small[..., None], axisang_small, axisang_general)
    axisang = torch.where(near_pi[..., None], axisang_pi, axisang)
    return axisang


def axisang_to_quat(axisang: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Axis-angle (rotation vector) -> quaternion (w,x,y,z).
    axisang: (...,3)
    returns q: (...,4)
    """
    theta = _safe_norm(axisang, dim=-1, eps=eps, keepdim=True)  # (...,1)
    half = 0.5 * theta
    axis = axisang / theta  # safe due to eps in norm

    # Stable sin(half)/theta for small theta
    th = theta[..., 0]
    half_th = half[..., 0]
    # sin(half)/theta = 0.5 * sinc(half) with sinc(half)=sin(half)/half
    half2 = half_th * half_th
    sinc_half = torch.where(half2 > 1e-12,
                            torch.sin(half_th) / half_th,
                            1.0 - half2 / 6.0 + half2 * half2 / 120.0)
    sin_over_theta = 0.5 * sinc_half  # since sin(half)/theta = sin(half)/(2*half)

    w = torch.cos(half_th)
    xyz = axis * sin_over_theta[..., None]
    q = torch.cat([w[..., None], xyz], dim=-1)
    return normalize_quat(q, eps=eps)


def quat_to_axisang(q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Quaternion (w,x,y,z) -> axis-angle (rotation vector).
    q: (...,4)
    returns axisang: (...,3)
    """
    q = normalize_quat(q, eps=eps)

    # Enforce w >= 0 to keep angle in [0, pi] (optional but common)
    sign = torch.where(q[..., :1] < 0, -1.0, 1.0)
    q = q * sign

    w = torch.clamp(q[..., 0], -1.0 + 1e-6, 1.0 - 1e-6)
    xyz = q[..., 1:4]

    theta = 2.0 * torch.acos(w)  # (...)
    sin_half = torch.sqrt(torch.clamp(1.0 - w * w, min=0.0))  # (...)

    # axis = xyz / sin_half
    axis = xyz / torch.clamp(sin_half[..., None], min=eps)

    axisang = axis * theta[..., None]

    # Small-angle: theta ~ 0, xyz ~ 0.5*axisang
    small = theta < 1e-4
    axisang_small = 2.0 * xyz  # since xyz = axis * sin(theta/2) ~ axis*(theta/2)
    axisang = torch.where(small[..., None], axisang_small, axisang)
    return axisang
