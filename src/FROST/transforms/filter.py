import torch


def lowpass_filter(volume:torch.Tensor,
                   voxel_size:float,
                   cutoff_resolution:float,
                   filter_type='ideal') -> torch.Tensor:
    """
    Apply low-pass filter to a 3D volume

    Args:
        volume: Input 3D tensor (D, H, W)
        voxel_size: float, size of each voxel in Angstrom
        cutoff_resolution: in Angstrom
        filter_type: 'gaussian' | 'butterworth' | 'ideal'

    Return:
        low-pass filtered volume (D, H, W)
    """
    D, H, W = volume.shape
    device = volume.device

    freq_z = torch.fft.fftfreq(D, device=device)
    freq_y = torch.fft.fftfreq(H, device=device)
    freq_x = torch.fft.fftfreq(W, device=device)

    fz, fy, fx = torch.meshgrid(freq_z, freq_y, freq_x, indexing='ij')
    freq_magnitude = torch.sqrt(fz**2 + fy**2 + fx**2)

    cutoff_freq = voxel_size / cutoff_resolution

    if filter_type == 'gaussian':
        filter_kernel = torch.exp(-(freq_magnitude**2) / (2 * (cutoff_freq**2)))
    elif filter_type == 'butterworth':
        order = 2
        filter_kernel = 1 / (1 + (freq_magnitude / cutoff_freq)**(2 * order))
    elif filter_type == 'ideal':
        # Hard cutoff lowpass filter
        filter_kernel = (freq_magnitude <= cutoff_freq).float()
    else:
        raise ValueError(f"Unknown filter type: {filter_type}")

    volume_fft = torch.fft.fftn(volume)
    volume_fft = volume_fft * filter_kernel
    return torch.fft.ifftn(volume_fft).real
