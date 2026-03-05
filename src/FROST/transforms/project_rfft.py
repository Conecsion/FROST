## TODO: 目前CTF不兼容rfft
import torch
import torch.nn.functional as F
from torch.fft import rfftn, rfft2, irfftn, irfft2, fftfreq, fftshift, ifftshift
from FROST.transforms.quaternion import quaternion_apply
import math


def project(
    volume: torch.Tensor,
    quaternions: torch.Tensor,
    padding_factor: float = 2.0,
    ctf: torch.Tensor | None = None,
    chunk_size: int | None = None,
    device='cpu',
) -> torch.Tensor:
    D = volume.shape[0]
    N = quaternions.shape[0]
    assert volume.ndim == 3, "Volume must be a 3D tensor"
    assert volume.shape[1] == D and volume.shape[2] == D, "Volume must be cubic"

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
    Dx = D // 2 + 1  # rfft last-dim size

    # fftshift in real space to prevent phase error
    volume = fftshift(volume, dim=(-3, -2, -1))

    # rfft
    volume = rfftn(volume, dim=(-3, -2, -1), norm='ortho')
    volume = fftshift(
        volume,
        dim=(-3,
             -2))  # DO NOT shift Xh; center only Z, Y for easier signed coords

    volume = torch.view_as_real(volume)  # [Z, Y, Xh, 2]
    volume = volume.permute(3, 0, 1, 2).contiguous()  # [2, Z, Y, Xh]
    volume = volume.unsqueeze(0)  # [1, 2, Z, Y, Xh]

    # Base plane coords in centered index units: k in [-D//2, ..., D//2-1]
    k = (torch.arange(D, device=device) - (D // 2))
    ky, kx = torch.meshgrid(k, k, indexing='ij')  # [D, D]
    kz = torch.zeros_like(kx)
    coords = torch.stack((kx, ky, kz), dim=-1).reshape(-1, 3)  # [D*D, 3]

    def _run_block(q_block: torch.Tensor,
                   ctf_block: torch.Tensor | None) -> torch.Tensor:
        n = q_block.shape[0]

        # rotate plane points: [n, D*D, 3]
        coords_rot = quaternion_apply(q_block[:, None, :], coords[None, :, :])
        kx_r = coords_rot[..., 0]
        ky_r = coords_rot[..., 1]
        kz_r = coords_rot[..., 2]

        # Hermitian mapping for rFFT half-spectrum along X:
        # if kx<0: F(kx,ky,kz) = conj(f(-kx,-ky,-kz))
        neg = (kx_r < 0)
        kx_s = torch.where(neg, -kx_r, kx_r)
        ky_s = torch.where(neg, -ky_r, ky_r)
        kz_s = torch.where(neg, -kz_r, kz_r)

        # Map signed (centered) ky/kz -> shifted indices in [0, D-1]
        y_idx = ky_s + (D // 2)
        z_idx = kz_s + (D // 2)

        # Map kx (nonnegative) -> rFFT index in [0, D-1]
        x_idx = kx_s  # should land in [0, D/2]

        # Normalize to [-1,1] with align_corners=True
        x = 2.0 * x_idx / (Dx - 1) - 1.0
        y = 2.0 * y_idx / (D - 1) - 1.0
        z = 2.0 * z_idx / (D - 1) - 1.0

        grid = torch.stack([x, y, z], dim=-1).view(n, 1, D, D,
                                                   3)  # [n, 1, D, D, 3]
        neg_img = neg.view(n, D, D)

        # grid_sample expects input batch == grid batch
        inp = volume.expand(n, -1, -1, -1, -1)
        slice = F.grid_sample(
            inp,
            grid,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=True,
        ).squeeze(2)

        slice = torch.complex(slice[:, 0], slice[:, 1])  # [n, D, D]
        # Apply conjugation where we used Hermitian mapping
        slice = torch.where(neg_img, slice.conj(), slice)

        # Apply CTF in Half-Spectrum layout to save memory
        slice = ifftshift(slice, dim=(-2, -1))  # unshifted full [n, D, D]
        slice = slice[..., :Dx]  # rfft2 layout [n, D, Dx]
        print(slice.shape)
        print(ctf_block.shape)

        if ctf_block is not None:
            # ctf = ifftshift(ctf_block, dim=(-2, -1))
            # ctf = ctf[..., :Dx]
            slice *= ctf_block

        # inverse real FFT to projection
        slice = irfft2(slice, s=(D, D), norm='ortho')
        slice = ifftshift(slice, dim=(-2, -1))
        return slice * math.sqrt(D)

    if chunk_size is None or chunk_size >= N:
        ctf_blk = None
        if ctf is not None:
            ctf_blk = ctf.to(device=device)
            if ctf_blk.ndim == 2:
                ctf_blk = ctf_blk[None, ...]
            if ctf_blk.shape[0] == 1 and N > 1:
                ctf_blk = ctf_blk.expand(N, -1, -1)
        return _run_block(quaternions, ctf_blk)

    # Chunked processing
    outs = []
    for s in range(0, N, chunk_size):
        e = min(N, s + chunk_size)
        ctf_blk = None
        if ctf is not None:
            ctf_blk = ctf.to(device=device)
            if ctf_blk.ndim == 2:
                ctf_blk = ctf_blk[None, ...]
            if ctf_blk.shape[0] == 1:
                ctf_blk = ctf_blk.expand(e - s, -1, -1)
            else:
                ctf_blk = ctf_blk[s:e]

        outs.append(_run_block(quaternions[s:e], ctf_blk))
    return torch.cat(outs, dim=0)

if __name__ == "__main__":
    import mrcfile
    import numpy as np
    from FROST.utils.ctf import ctf_2d
    with mrcfile.open('/home/shaodi/Work/FROST/emd_19110.map') as mrc:
        data = np.asarray(mrc.data).copy()
        ps = mrc.voxel_size.x.item()

    q = torch.tensor([[0.92388, 0, 0., 0.38268], [1., 0, 0, 0], [1., 0, 0, 0]])
    shifts = torch.tensor([[0., 0], [10., 10], [-30., -100]])
    # v = torch.randn(64, 64, 64)
    v = torch.from_numpy(data.astype(np.float32))
    D, H, W = v.shape
    ctf = ctf_2d(
        shape=2*D,
        pixel_size=ps,
        defocus_u=12000.,
        phase_shift_rad=0,
        device='cuda',
    )
    # ctf[:, D // 2, D // 2] = 0.0  # zero the center to avoid large DC term
    # p = project(v, q, pixel_size=0.72, in_plane_shifts=shifts, device='cuda', ctf=ctf, snr=5e-2)
    # p = project(v, q, device='cuda')
    p = project(v, q, ctf=None, device='cuda')

    x = p[1].detach().float()

    lo = x.min()
    hi = x.max()
    x = (x - lo) / (hi - lo + 1e-8)
    x = (x * 255.0).round().clamp(0, 255).to(torch.uint8)

    # t = v.sum(dim=0)
    # print(torch.nn.MSELoss()(x.cpu(), t.cpu()))
    # lo = t.min()
    # hi = t.max()
    # t = (t - lo) / (hi - lo + 1e-8)
    # t = (t * 255.0).round().clamp(0,255).to(torch.uint8)

    from PIL import Image
    Image.fromarray(x.cpu().numpy(),
                    mode="L").save('/home/shaodi/Work/FROST/proj_rot.png')
    # Image.fromarray(t.cpu().numpy(), mode="L").save('/home/shaodi/Work/FROST/true_proj.png')
