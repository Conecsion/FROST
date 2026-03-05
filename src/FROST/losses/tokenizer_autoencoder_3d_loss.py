import torch


def masked_l1(pred, target, mask, eps=1e-6):
    '''
    pred, target, mask: [B, 1, D, D, D]
    mask ∈ [0, 1]
    '''
    diff = (pred - target).abs()
    loss = (diff * mask).sum() / (mask.sum() + eps)
    return loss


def masked_mse(pred, target, mask, eps=1e-6):
    diff2 = (pred - target)**2
    loss = (diff2 * mask).sum() / (mask.sum() + eps)
    return loss


def tokenizer_autoencoder_3d_loss(pred, target, mask, lambda_mse=0.05, rms_eps=1e-6):
    sigma = torch.sqrt((target**2 * mask).sum() / (mask.sum() + rms_eps))
    pred = pred / sigma
    target = target / sigma
    l1 = masked_l1(pred, target, mask)
    mse = masked_mse(pred, target, mask)
    return l1 + lambda_mse * mse
