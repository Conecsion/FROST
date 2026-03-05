import torch
import torch.nn.functional as F


def pad_or_crop_3d(vol: torch.Tensor,
                   target_size: int = 256,
                   pad_value: float = 0.) -> torch.Tensor:
    '''
    Pad or crop a cubic 3D tensor to target_size^3 (center-aligned)

    Args:
        vol: (D, H, W) or (1, D, H, W)
    '''

    squeeze_channel = False
    if vol.ndim == 4:
        vol = vol.squeeze(0)
        squeeze_channel = True

    D = vol.shape[0]
    assert vol.shape[1] == D and vol.shape[2] == D, "Input volume must be cubic"

    # Crop
    if D > target_size:
        start = (D - target_size) // 2
        end = start + target_size
        vol = vol[start:end, start:end, start:end]
        D = target_size

    # Pad
    if D < target_size:
        pad_total = target_size - D
        pad_before = pad_total // 2
        pad_after = pad_total - pad_before

        vol = F.pad(vol, (pad_before, pad_after, pad_before, pad_after,
                          pad_before, pad_after),
                    mode='constant',
                    value=pad_value)

    if squeeze_channel:
        vol = vol.unsqueeze(0)

    return vol
