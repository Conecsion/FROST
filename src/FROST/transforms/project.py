import torch
from torch.fft import fftshift, ifftshift, fftn, rfftn, ifftn, fft2, ifft2, fftfreq
import torch.nn.functional as F
from FROST.transforms.quaternion import quaternion_apply
from FROST.transforms.axisang import axisang_apply
import math


def project(
    volume: torch.Tensor,
    quaternions: torch.Tensor,
    pixel_size: float = 1.0,
    padding_factor: float = 2.0,
    in_plane_shifts: torch.Tensor | None = None,
    ctf: torch.Tensor | None = None,
    snr: float | torch.Tensor | None = None,
    device: torch.device | str = 'cpu',
) -> torch.Tensor:
    '''
    Central-slice projection using grid_sample

    Conventions:
        - volume dims [Z, Y, X]
        - align_corners = True
        - Shift 
            S = fftshift( fftn( fftshift(volume) ) )
        - inverse 2D:
            img = ifftshift( ifft2( ifftshift(slice) ) )

    Args:
        volume: [D, D, D], real-valued
        quaternions: [N, 4], project directions represented by quaternions
        pixel_size: float, used for in-plane shifts
        padding_factor: float, volume is zero-padded to D * padding_factor before fftn; this is necessary to prevent fft rotation aliases
        in_plane_shifts: [N, 2] in Angstrom; (x, y)
        ctf: [N, D, D], complex-valued CTFs for each projection
        snr: float or tensor shaped [N,] , Var(signal) / Var(noise)

    Returns:
        slice: [N, D, D], real-valued projections
    '''

    D = volume.shape[0]
    original_size = D
    N = quaternions.shape[0]
    volume = volume.to(device)
    quaternions = quaternions.to(device)

    # Pad volume in real space
    target_size = int(D * padding_factor)
    pad_before = (target_size - D) // 2
    pad_after = target_size - D - pad_before
    padding = (pad_before, pad_after, pad_before, pad_after, pad_before,
               pad_after)
    volume = F.pad(volume, padding, mode='constant', value=0.)
    D = target_size

    volume = fftshift(volume, dim=(-3, -2, -1))
    volume = fftn(volume, dim=(-3, -2, -1), norm='ortho')
    volume = fftshift(volume, dim=(-3, -2, -1))

    # grid_sample doesn't support complex
    # sample real/imag as 2 channels
    # volume: [Z, Y, X] -> [1, 2, Z, Y, X] float
    volume = torch.view_as_real(volume)  # [Z, Y, X, 2]
    volume = volume.permute(3, 0, 1, 2).contiguous()  # [2, Z, Y, X]
    volume = volume.unsqueeze(0)  # [1, 2, Z, Y, X]
    volume = volume.expand(N, -1, -1, -1, -1)  # [N, 2, Z, Y, X]

    # build centered plane coords (kx, ky, kz=0) in index units
    k = (torch.arange(D, device=device) - (D // 2))
    ky, kx = torch.meshgrid(k, k, indexing='ij')  # [D, D]
    kz = torch.zeros_like(kx)  # [D, D]
    coords = torch.stack([kx, ky, kz], dim=-1).reshape(-1, 3)  # [D*D, 3]

    # Apply rotation to centred slices coords
    quaternions *= torch.tensor([1, -1, -1, -1], device=device)
    coords = quaternion_apply(quaternions[:, None, :],
                              coords[None, :, :].float())  # [N, D*D, 3]

    # map centered k coords -> array indices -> normalized [-1, 1] for grid_sample
    # index = k + D//2
    x_idx = coords[..., 0] + (D // 2)
    y_idx = coords[..., 1] + (D // 2)
    z_idx = coords[..., 2] + (D // 2)

    # align_corners=True mapping: u = 2*idx/(D-1) - 1
    scale = 2.0 / (D - 1)
    x = x_idx * scale - 1.0
    y = y_idx * scale - 1.0
    z = z_idx * scale - 1.0

    # grid for 5D grid_sample: [N, D_out, H_out, W_out, 3]
    # For one plane: D_out=1, H_out=D, W_out=D
    grid = torch.stack([x, y, z], dim=-1).view(N, 1, D, D, 3)

    # sample Fourier volume
    # output: [N, 2, 1, D, D] -> [N, 2, D, D]
    slice = F.grid_sample(volume,
                          grid,
                          mode='bilinear',
                          padding_mode='zeros',
                          align_corners=True).squeeze(2)
    slice = torch.complex(slice[:, 0], slice[:, 1])  # [N, D, D]

    # Crop to original size if padded
    if padding_factor > 1.0:
        slice = ifft2(ifftshift(slice, dim=(-2, -1)),
                      dim=(-2, -1),
                      norm='ortho')
        slice = ifftshift(slice, dim=(-2, -1)).real  # back to real space
        slice = slice[:, pad_before:-pad_after, pad_before:-pad_after]
        slice = fftshift(slice, dim=(-2, -1))
        slice = fftshift(fft2(slice, dim=(-2, -1), norm='ortho'), dim=(-2, -1))

    D = original_size

    # Apply in-plane shifts if given
    if in_plane_shifts is not None:
        in_plane_shifts = in_plane_shifts.to(device)  # [N, 2]
        in_plane_shifts /= pixel_size  # convert to pixels
        dx = in_plane_shifts[:, 0].view(N, 1, 1)  # [N, 1, 1]
        dy = in_plane_shifts[:, 1].view(N, 1, 1)  # [N, 1, 1]
        shift_freq = fftfreq(D, device=device)  # [-0.5, 0.5)
        shift_freq = fftshift(shift_freq)
        shift_fy, shift_fx = torch.meshgrid(shift_freq,
                                            shift_freq,
                                            indexing='ij')  # each [D, D]
        shift_angle = -2.0 * torch.pi * (
            shift_fx[None, :, :] * dx + shift_fy[None, :, :] * dy
        )  # [N, D, D], real
        shift_phase = torch.polar(torch.ones_like(shift_angle),
                                  shift_angle)  # exp(i*angle), complex
        slice *= shift_phase

    if ctf is not None:
        ctf = ctf.to(device)
        slice = slice * ctf

    slice = ifft2(ifftshift(slice, dim=(-2, -1)), dim=(-2, -1), norm='ortho')
    slice = ifftshift(slice, dim=(-2, -1)).real

    if snr is not None:
        if isinstance(snr, float):
            snr = torch.ones(N, device=device) * snr  # [N, ]
        else:
            snr = snr.to(device)
        x0 = slice - slice.mean(dim=(-2, -1), keepdim=True)  # [N, D, D]
        var_s = (x0**2).mean(dim=(-2, -1))  # [N,]
        var_n = var_s / (snr + 1e-8)  # [N, ]
        sigma_n = torch.sqrt(torch.clamp(var_n, min=1e-8))
        sigma_n = sigma_n.view(N, 1, 1)
        noise = torch.randn_like(slice) * sigma_n
        slice += noise

    # norm='ortho' in 2D IFFT gives extra factor of 1/sqrt(D)
    return slice * math.sqrt(D)


def project_real(
    volume: torch.Tensor,  # [D, D, D]
    axisang: torch.Tensor,  #[..., 3]
    shift_A: torch.Tensor,  # [..., 2]
    pixel_size: float = 1.0,
    ctf: torch.Tensor | None = None,
    snr: float | torch.Tensor | None = None,
    align_corners=True,
    device: torch.device | str = 'cpu',
) -> torch.Tensor:
    # TODO: 目前实空间投影精度比不上中央截面定理投影方法，会有部分高频信号丢失，推测要先进行上采样再做旋转
    '''
    Projection in real space using sum(dim=0)

    Conventions:
        - volume dims [Z, Y, X]
        - align_corners = True

    Args:
        volume: [D, D, D], real-valued
        axisang: [..., 3], project directions represented by axis-angle
        pixel_size: float, used for in-plane shifts
        shift_A: [N, 2] in-plane shifts in XY directions in Angstrom; (x, y)
        ctf: [N, D, D], complex-valued CTFs for each projection
        snr: float or tensor shaped [N,] , Var(signal) / Var(noise)

    Returns:
        slice: [N, D, D], real-valued projections
    '''

    D = volume.shape[0]
    volume = volume.to(device)
    axisang = axisang.to(device)
    shift_A = shift_A.to(device)
    if ctf is not None:
        ctf = ctf.to(device)

    dtype_vol = volume.dtype

    # ---- Broadcast batch shape
    batch_shape = torch.broadcast_shapes(axisang.shape[:-1], shift_A.shape[:-1])
    axisang_b = axisang.expand(batch_shape + (3,)).to(device)
    shift_A_b = shift_A.expand(batch_shape + (2,)).to(device)

    # Flatten batch for grid_sample's N
    N = int(
        torch.tensor(batch_shape).prod().item()) if len(batch_shape) > 0 else 1
    axisang_f = axisang_b.reshape(N, 3)
    shift_A_f = shift_A_b.reshape(N, 2)

    # ---- Prepare input volume to (N, C, D, H, W) = (N,1,D,D,D)
    vol_5d = volume[None, None, ...].expand(N, 1, D, D, D)

    # ---- Base grid in normalized coords [-1,1] with order (x,y,z) == (W,H,D)
    g_dtype = torch.float32  # keep grid math stable under AMP
    xs = torch.linspace(-1.0, 1.0, D, device=device, dtype=g_dtype)
    ys = torch.linspace(-1.0, 1.0, D, device=device, dtype=g_dtype)
    zs = torch.linspace(-1.0, 1.0, D, device=device, dtype=g_dtype)

    zz, yy, xx = torch.meshgrid(zs, ys, xs, indexing="ij")  # (D,D,D)
    base = torch.stack([xx, yy, zz], dim=-1)  # (D,D,D,3) -> (x,y,z)
    base = base[None, ...].expand(N, D, D, D, 3)  # (N,D,D,D,3)

    # ---- Convert shift from Angstrom to normalized grid units
    # shift_vox = shift_A / pixel_size  (in voxels, along x/y)
    shift_vox = (shift_A_f.to(dtype=g_dtype) / float(pixel_size))  # (N,2)

    if align_corners:
        # x_norm step corresponds to 2/(D-1)
        denom = max(D - 1, 1)
        shift_norm = 2.0 * shift_vox / denom
    else:
        # x_norm step corresponds to 2/D
        shift_norm = 2.0 * shift_vox / D

    # shift_norm: (N,2) -> (N,1,1,1,3) with z shift = 0
    shift_norm_3 = torch.zeros((N, 3), device=device, dtype=g_dtype)
    shift_norm_3[:, 0:2] = shift_norm
    shift_norm_3 = shift_norm_3[:, None, None, None, :]  # (N,1,1,1,3)

    # ---- Build sampling grid:
    # We want: V'(p) = V( R^{-1} (p - t) )
    # grid_sample does out(p) = in(grid(p)), so grid(p)=R^{-1}(p - t)
    inv_axisang = (-axisang_f).to(dtype=g_dtype)  # inverse rotation
    pts = base - shift_norm_3  # (p - t)
    grid = axisang_apply(inv_axisang[:, None, None, None, :], pts,
                         eps=1e-8)  # R^{-1}(p - t)

    # ---- Periodic wrap-around: map any coord to [-1,1] on a torus
    # grid in normalized coords; period length is 2.0
    # grid = torch.remainder(grid + 1.0, 2.0) - 1.0

    # grid_sample wants grid float (fp16 ok too). Keep fp32 for stability, but fp16 also works.
    # Using fp32 tends to be safer under AMP; grid_sample accepts fp32 grid even if vol is fp16.
    # We'll keep fp32.
    # ---- Sample (trilinear if mode="bilinear" with 5D input)
    rotated_shifted = F.grid_sample(
        vol_5d,
        grid,
        mode='bilinear',
        padding_mode="zeros",  # doesn't matter because we already wrapped
        align_corners=align_corners,
    )  # (N,1,D,D,D)

    # ---- Sum along z axis (the first of last 3 dims): dim = 2 in (N,1,D,D,D)
    proj = rotated_shifted.sum(dim=2)  # (N,1,D,D)
    proj = proj[:, 0]  # (N,D,D)

    # ---- Reshape back to batch shape
    out = proj.reshape(batch_shape + (D, D)).to(dtype=dtype_vol)
    return out


if __name__ == "__main__":
    import mrcfile
    import numpy as np
    from FROST.utils.ctf import ctf_2d, ctf_correction_2d
    from FROST.transforms.so3_transform import quat_to_axisang
    from FROST.transforms.quaternion import random_quaternion
    from FROST.transforms.masker import *
    with mrcfile.open('/home/shaodi/Work/CaveShadow/bin4_emd_19110.map') as mrc:
        data = np.asarray(mrc.data).copy()
        ps = mrc.voxel_size.x.item()

    # q = torch.tensor([[0.92388, 0, 0., 0.38268], [1., 0, 0, 0], [1., 0, 0, 0]])
    q = random_quaternion(16)
    axisang = quat_to_axisang(q)
    # shifts = torch.tensor([[0., 0], [10., 10], [-30., -100]])
    # shifts = torch.zeros((16, 2))
    sh = 150
    sl = -sh
    shifts = torch.rand(16,2) * (sh-sl) + sl
    # v = torch.randn(64, 64, 64)
    v = torch.from_numpy(data.astype(np.float32))
    D, H, W = v.shape
    mask = create_sphere_mask(v, radius=D//2)
    v = apply_mask(v, mask)
    # f = D / 256.
    # pixel_size = ps * f
    # v = F.interpolate(v.unsqueeze(0).unsqueeze(0),
    #                   size=(256, 256, 256),
    #                   mode='trilinear',
    #                   align_corners=False).squeeze(0).squeeze(0)
    # D = 256
    # ctf = ctf_2d(
    #     shape=D,
    #     pixel_size=pixel_size,
    #     df1_A=12000.,
    #     phase_shift_rad=0,
    #     device='cuda',
    # )
    pixel_size = ps
    # ctf[:, D // 2, D // 2] = 0.0  # zero the center to avoid large DC term
    p = project(v,
                q,
                pixel_size=pixel_size,
                in_plane_shifts=shifts,
                device='cuda',
                ctf=None)
    # p = project(v, q, device='cuda')
    pp = project_real(v, axisang, shifts, pixel_size=pixel_size, device='cuda')

    def zscore(x, eps=1e-8):
        mu = x.mean(dim=(-2,-1), keepdim=True)
        sd = x.std(dim=(-2,-1), keepdim=True, unbiased=False).clamp_min(eps)
        return (x - mu) / sd

    p = zscore(p)
    pp = zscore(pp)
    print(p.mean())
    print(pp.mean())
    print(p.std())
    print(pp.std())

    print(torch.nn.MSELoss()(p, pp))

    def tmpnorm(i):
        lo = i.min()
        hi = i.max()
        i = (i - lo) / (hi - lo + 1e-8)
        return (i * 255.0).round().clamp(0, 255).to(torch.uint8)

    p = tmpnorm(p)
    pp = tmpnorm(pp)


    # t = v.sum(dim=0)
    # print(torch.nn.MSELoss()(x.cpu(), t.cpu()))
    # lo = t.min()
    # hi = t.max()
    # t = (t - lo) / (hi - lo + 1e-8)
    # t = (t * 255.0).round().clamp(0,255).to(torch.uint8)

    from PIL import Image
    Image.fromarray(p[2].cpu().numpy(),
                    mode="L").save('/home/shaodi/Work/FROST/proj_fourier.png')
    Image.fromarray(pp[2].cpu().numpy(),
                    mode="L").save('/home/shaodi/Work/FROST/proj_real.png')

    import matplotlib.pyplot as plt
    def visualize_16_pairs(tensor_a, tensor_b):
        # 确保数据在 CPU 上并转为 numpy
        img_a = tensor_a.detach().cpu().numpy()
        img_b = tensor_b.detach().cpu().numpy()
        
        # 创建 4行8列 的布局 (每行展示 4 对)
        # 这样布局比较扁平，适合屏幕查看
        fig, axes = plt.subplots(4, 8, figsize=(20, 10))
        
        for i in range(16):
            # 计算在 4x8 网格中的行和列索引
            row = i // 4
            col_base = (i % 4) * 2  # 每对占用两列
            
            # 展示第一张图 (Source)
            axes[row, col_base].imshow(img_a[i], cmap='gray')
            axes[row, col_base].axis('off')
            if row == 0: axes[row, col_base].set_title(f"A_{i}")
            
            # 展示第二张图 (Target)
            axes[row, col_base + 1].imshow(img_b[i], cmap='gray')
            axes[row, col_base + 1].axis('off')
            if row == 0: axes[row, col_base + 1].set_title(f"B_{i}")

        plt.tight_layout()
        plt.suptitle("16 Pairs Comparison (A vs B)", fontsize=16, y=1.02)
        plt.show()

    visualize_16_pairs(p, pp)
