import torch
from typing import Optional, Tuple, Union
import math


def _electron_wave_angstrom(voltage_kv: float) -> float:
    '''
    Compute the electron wavelength in angstroms given the accelerating voltage in kV.
    '''
    V = voltage_kv * 1e3  # Convert kV to V
    h = 6.62607015e-34  # Planck's constant in J·s
    m = 9.1093837015e-31  # Electron rest mass in kg
    e = 1.602176634e-19  # Elementary charge in C
    c = 299792458.0  # Speed of light in m/s
    lam_m = h / math.sqrt(2 * m * e * V * (1 + (e * V) /
                                           (2 * m * c**2)))  # in meters
    return lam_m * 1e10  # Convert to angstroms


def ctf_2d(
    *,
    shape: Tuple[int, int] | int,
    pixel_size: float,
    df1_A: torch.Tensor | float,
    df2_A: Optional[torch.Tensor] = None,
    df_angle_rad: Optional[torch.Tensor] = None,
    voltage_kv: float = 300.,
    cs_mm: float = 2.7,
    amp_contrast: float | torch.Tensor = 0.07,
    phase_shift_rad: float | torch.Tensor = 0.,
    b_factor: Optional[float | torch.Tensor] = None,
    fftshift: bool = True,
    rfft: bool = False,
    device: Optional[torch.device | str] = 'cpu',
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Return complex CTF tensor of shape [N, H, W] (complex64/complex128).

    Conventions:
    - Spatial frequency k in 1/Angstrom, from fftfreq with d=pixel_size (unshifted).
    - Defocus in Angstrom, positive means underfocus.
    - Phase function:
        gamma(k,theta) = pi * lambda * df(theta) * k^2  -  0.5*pi * Cs * lambda^3 * k^4  + phase_shift
    - CTF (real-valued, but returned as complex dtype):
        CTF = - ( sqrt(1-A^2)*sin(gamma) + A*cos(gamma) ) * envelope

    Args:
        df1_A: [N, ] or float
        amp_contrast: [N, ] or scalar
        phase_shift_rad: [N, ] or scalar
        fftshift: if True, return fftshifted CTF, with zero frequency locates at center
        rfft: if True, use rfft frequencies (only non-negative fx)

    Returns:
        ctf: [N, H, W] or [N, H, W//2+1] if rfft=True
    """

    H, W = shape if isinstance(shape, tuple) else (shape, shape)

    if torch.is_tensor(df1_A):
        N = df1_A.shape[0]
    else:
        N = 1

    df1_A = torch.as_tensor(df1_A, dtype=dtype)
    if df2_A is None:
        df2_A = df1_A.to(device)
    else:
        df2_A = torch.as_tensor(df2_A, dtype=dtype)

    df_angle_rad = torch.as_tensor(
        df_angle_rad,
        dtype=dtype).to(device) if df_angle_rad is not None else None

    df1_A = df1_A.to(device)

    if df_angle_rad is None:
        df_angle_rad = torch.zeros((N,), device=device)
    else:
        df_angle_rad = df_angle_rad.to(device)

    # amplitude contrast + phase shift can be scalar to [N]
    if isinstance(amp_contrast, torch.Tensor):
        A = amp_contrast.to(device).view(N, 1, 1)
    else:
        A = torch.tensor(float(amp_contrast), device=device)

    if isinstance(phase_shift_rad, torch.Tensor):
        phi = phase_shift_rad.to(device).view(N, 1, 1)
    else:
        phi = torch.tensor(float(phase_shift_rad), device=device)

    # Frequency grid
    fx = torch.fft.fftfreq(W, d=pixel_size).to(device)  # [W, ]
    fy = torch.fft.fftfreq(H, d=pixel_size).to(device)  # [H, ]
    yy, xx = torch.meshgrid(fy, fx, indexing='ij')  # [H, W]
    k2 = xx**2 + yy**2  # [H, W]
    theta = torch.atan2(yy, xx)  # [H, W]

    # Astigmatic defocus df(theta)
    df_mean = 0.5 * (df1_A + df2_A)  # [N, ]
    df_diff = 0.5 * (df1_A - df2_A)  # [N, ]
    df_theta = df_mean.view(N, 1, 1) + df_diff.view(N, 1, 1) * torch.cos(
        2.0 * (theta.view(1, H, W) - df_angle_rad.view(N, 1, 1)))

    # physical params
    lam = _electron_wave_angstrom(voltage_kv)  # in angstroms
    Cs_a = cs_mm * 1e7  # in angstroms

    # Phase function gamma
    k2_b = k2.view(1, H, W)
    gamma = (math.pi * lam * df_theta * k2_b -
             0.5 * math.pi * Cs_a * lam**3 * k2_b**2 + phi)

    # CTF
    # sqrt(1-A^2)
    sqrt_term = torch.sqrt(torch.clamp(1.0 - A * A, min=0.0))
    ctf = -(sqrt_term * torch.sin(gamma) + A * torch.cos(gamma))

    # Optional envelope
    if b_factor is not None:
        if isinstance(b_factor, torch.Tensor):
            b = b_factor.to(device).view(N, 1, 1)
        else:
            b = torch.tensor(float(b_factor), device=device)
        envelope = torch.exp(-b * k2_b / 4.0)
        ctf = ctf * envelope

    if rfft:
        ctf = ctf[:, :, :W // 2 + 1]

    if fftshift:
        if rfft:
            ctf = torch.fft.fftshift(ctf, dim=-2)
        else:
            ctf = torch.fft.fftshift(ctf, dim=(-2, -1))

    return ctf


def ctf_correction_2d(
    imgs: torch.Tensor,
    pixel_size: float,
    df1_A: torch.Tensor,
    df2_A: torch.Tensor,
    df_angle_rad: torch.Tensor,
    voltage_kv: float = 300.,
    cs_mm: float = 2.7,
    amp_contrast: float | torch.Tensor = 0.07,
    phase_shift_rad: float | torch.Tensor = 0.,
    b_factor: Optional[float | torch.Tensor] = None,
    eps: float = 0.001,
    method: str = 'phase_flip',
    device: torch.device | str = 'cpu',
) -> Tuple[torch.Tensor, torch.Tensor]:
    '''
    Perform CTF correction on a batch of 2D images

    Args:
        imgs: [N, H, W], input images
        method: 'phase_flip' or 'wiener'
        
    Returns:
        corrected_imgs: [N, H, W], CTF corrected images
        ctfs: [N, H, W]
    '''
    N, H, W = imgs.shape
    imgs = imgs.to(device)
    assert H == W, "Only square images are supported"
    ctfs = ctf_2d(shape=H,
                  pixel_size=pixel_size,
                  df1_A=df1_A,
                  df2_A=df2_A,
                  df_angle_rad=df_angle_rad,
                  voltage_kv=voltage_kv,
                  cs_mm=cs_mm,
                  amp_contrast=amp_contrast,
                  phase_shift_rad=phase_shift_rad,
                  b_factor=b_factor,
                  fftshift=False,
                  device=device)  # [N, H, W]

    imgs = torch.fft.fft2(imgs, dim=(-2, -1), norm='ortho')

    if method == 'phase_flip':
        s = torch.sign(ctfs.real)
        s = torch.where(s == 0, torch.ones_like(s), s)
        imgs *= s

    elif method == 'wiener':
        # ctfs2 = ctfs**2
        # W = ctfs.conj() / (ctfs2 + eps)
        W = ctfs / (ctfs**2 + eps)
        imgs *= W

    imgs = torch.fft.ifft2(imgs, dim=(-2, -1), norm='ortho').real
    ctfs = torch.fft.fftshift(ctfs, dim=(-2, -1))
    return imgs, ctfs


if __name__ == "__main__":
    ctf = ctf_2d(shape=256,
                 pixel_size=1.0,
                 df1_A=2.0,
                 phase_shift_rad=0,
                 device='cuda',
                 rfft=False,
                 fftshift=True)
    ctf = ctf[0]

    x = ctf.clamp(-1, 1)
    x = ((x + 1.0) * 127.5).round().to(torch.uint8)

    from PIL import Image
    img = Image.fromarray(x.cpu().numpy(), mode="L")
    img.save('/home/shaodi/Work/FROST/ctf.png')
