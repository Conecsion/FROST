import torch
import torch.fft as fft


def resample3d(vol: torch.Tensor,
               orig_apix: float,
               target_apix: float = 2.0) -> torch.Tensor:
    '''
    Resample a 3D density map to target Angstrom/pixel using Fourier resampling

    Args:
        vol: (D, H, W) or (1, D, H, W)
        orig_apix: Oirginal voxel size
        target_apix: target voxel size, default 2.0 A/voxel

    Returns:
        Resampled volume
    '''

    device = vol.device
    squeeze_channel = False
    if vol.dim() == 4:
        vol = vol.squeeze(0)
        squeeze_channel = True

    D, H, W = vol.shape

    # Scaling factor
    scale = orig_apix / target_apix

    new_D = int(round(D * scale))
    new_H = int(round(H * scale))
    new_W = int(round(W * scale))

    # FFT
    vol_ft = fft.fftn(vol, dim=(-3, -2, -1))
    vol_ft = fft.fftshift(vol_ft)

    # Prepare target Fourier grid
    out_ft = torch.zeros((new_D, new_H, new_W),
                         dtype=vol_ft.dtype,
                         device=device)

    # Compute copy ranges
    def copy_slice(old, new):
        min_size = min(old, new)
        old_start = old // 2 - min_size // 2
        new_start = new // 2 - min_size // 2
        return slice(old_start,
                     old_start + min_size), slice(new_start,
                                                  new_start + min_size)

    sz_d_old, sz_d_new = copy_slice(D, new_D)
    sz_h_old, sz_h_new = copy_slice(H, new_H)
    sz_w_old, sz_w_new = copy_slice(W, new_W)

    out_ft[sz_d_new, sz_h_new, sz_w_new] = vol_ft[sz_d_old, sz_h_old, sz_w_old]

    # Inverse FFT
    out_fz = fft.ifftshift(out_ft)
    out = fft.ifftn(out_fz, dim=(-3, -2, -1)).real

    if squeeze_channel:
        out = out.unsqueeze(0)

    return out
