import torch
from FROST.utils.so3 import so3_log


def rotation_nll(rot_mu, rot_logvar, R_pred, R_gt_set):
    '''
    Compute the negative log-likelihood loss for rotation predictions.
    Args:
        rot_mu: [B, 3] predicted rotation mean in so(3)
        rot_logvar: [B, 3] predicted rotation log-variance in so(3)
        R_pred: [B, 3, 3] predicted rotation matrices
        R_gt_set: list of [Ki, 3, 3] ground truth rotation matrices (K samples per instance)
    '''

    B = rot_mu.shape[0]
    losses = []

    for i in range(B):
        log_probs = []

        for R_gt in R_gt_set[i]:
            # relative rotation
            R_rel = R_pred[i].transpose(-1, -2) @ R_gt
            delta = so3_log(R_rel)

            var = torch.exp(rot_logvar[i])
            logp = -0.5 * ((delta**2 / var).sum() + rot_logvar[i].sum())

            log_probs.append(logp)

        log_probs = torch.stack(log_probs)  # [K]
        losses.append(-torch.logsumexp(log_probs, dim=0))

    return torch.stack(losses).mean()

