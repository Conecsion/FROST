import torch
import torch.nn.functional as F


def multiscale_l1_loss_3d(x, x_hat, scales=(1, 2, 4), weights=(1.0, 0.5, 0.25)):
    '''
    Calculate L1 loss in bin1, bin2, bin4

    x, x_hat: [B, 1, D, H, W]
    scales: downsample factors
    '''
    if weights is None:
        weights = [1.0 / s for s in scales]

    loss = 0.0
    for s, w in zip(scales, weights):
        if s > 1:
            x_s = F.avg_pool3d(x, kernel_size=s, stride=s)
            xh_s = F.avg_pool3d(x_hat, kernel_size=s, stride=s)
        else:
            x_s, xh_s = x, x_hat
        loss += w * F.l1_loss(x_s, xh_s)
    return loss
