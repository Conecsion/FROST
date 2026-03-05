import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- frequency utilities ----------
def make_radial_grid(h: int, w: int, device=None):
    fy = torch.fft.fftfreq(h, d=1.0, device=device)          # [-0.5, 0.5)
    fx = torch.fft.rfftfreq(w, d=1.0, device=device)         # [0, 0.5]
    yy, xx = torch.meshgrid(fy, fx, indexing="ij")
    rr = torch.sqrt(xx * xx + yy * yy)                       # [H, W//2+1]
    return rr

@torch.no_grad()
def make_band_masks(h: int, w: int, num_bands: int, f_min=0.0, f_max=0.5, device=None):
    rr = make_radial_grid(h, w, device=device)
    edges = torch.linspace(f_min, f_max, steps=num_bands + 1, device=device)
    masks = []
    for i in range(num_bands):
        lo, hi = edges[i].item(), edges[i+1].item()
        masks.append(((rr >= lo) & (rr < hi)).float())
    return torch.stack(masks, dim=0)  # [K, H, W//2+1]

def smooth_avgpool(x, k=5):
    if k <= 1:
        return x
    return F.avg_pool2d(x, kernel_size=k, stride=1, padding=k//2)


# ---------- tokenizer that preserves shift info (grid tokens) ----------
class ConvTokenizer(nn.Module):
    """
    Input: [B, C_in, H, W]  (multi-band energy maps stacked as channels)
    Output tokens: [B, T, D] where T = (H/patch)*(W/patch)
    """
    def __init__(self, c_in: int, d: int = 256, patch: int = 16):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(c_in, d//2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(d//2, d//2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(d//2, d, 3, padding=1),
            nn.GELU(),
        )
        self.patchify = nn.Conv2d(d, d, kernel_size=patch, stride=patch)  # patch tokens
        self.patch = patch
        self.d = d

    def forward(self, x):
        f = self.enc(x)                 # [B, D, H, W]
        p = self.patchify(f)            # [B, D, Hp, Wp]
        tokens = p.flatten(2).transpose(1, 2)  # [B, T, D]
        return tokens, p.shape[-2:], f  # (Hp,Wp), full-res feature map


# ---------- simple masked-model (encoder + lightweight decoder) ----------
class MaskedTokenModel(nn.Module):
    def __init__(self, d=256, depth=4, nhead=8):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=nhead, batch_first=True)
        self.tr = nn.TransformerEncoder(layer, num_layers=depth)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.mask_token, std=0.02)

    def forward(self, tokens, mask_bool):
        """
        tokens: [B,T,D]
        mask_bool: [B,T] True means masked
        """
        B, T, D = tokens.shape
        mask_tok = self.mask_token.expand(B, T, D)
        x = torch.where(mask_bool[..., None], mask_tok, tokens)
        y = self.tr(x)  # [B,T,D]
        return y


# ---------- pretext target head: reconstruct multi-band energy patches ----------
class PatchReconHead(nn.Module):
    def __init__(self, d=256, out_ch=6, patch=16):
        super().__init__()
        self.out_ch = out_ch
        self.patch = patch
        # Predict per-patch summary (not raw pixels) to avoid copying noise:
        # Here we predict per-patch mean energy for each band -> [out_ch]
        self.proj = nn.Linear(d, out_ch)

    def forward(self, y):
        return self.proj(y)  # [B,T,out_ch]


# ---------- helper: build multi-band energy maps (no shift/rot aug) ----------
def multiband_energy_maps(x, num_bands=6, pool_k=5, f_min=0.0, f_max=0.5):
    """
    x: [B,1,H,W] noisy (optionally CTF-corrected)
    returns e: [B,K,H,W] (energy maps per band, smoothed & normalized)
    """
    B, _, H, W = x.shape
    device = x.device
    X = torch.fft.rfft2(x.squeeze(1), norm="ortho")  # [B,H,W//2+1], complex
    masks = make_band_masks(H, W, num_bands, f_min=f_min, f_max=f_max, device=device)  # [K,H,W//2+1]

    bands = []
    for k in range(num_bands):
        Xk = X * masks[k][None, :, :]
        bk = torch.fft.irfft2(Xk, s=(H, W), norm="ortho")  # [B,H,W]
        ek = (bk ** 2).unsqueeze(1)                        # [B,1,H,W]
        ek = smooth_avgpool(ek, k=pool_k)
        # per-image normalize each band to reduce scale mismatch
        std = ek.flatten(1).std(dim=1, keepdim=True).clamp_min(1e-6)
        ek = ek / std[:, None, None, None]
        bands.append(ek)
    return torch.cat(bands, dim=1)  # [B,K,H,W]


# ---------- helper: make random patch mask ----------
def random_patch_mask(B, Hp, Wp, mask_ratio=0.5, device=None):
    T = Hp * Wp
    num_mask = int(T * mask_ratio)
    mask = torch.zeros(B, T, dtype=torch.bool, device=device)
    for b in range(B):
        idx = torch.randperm(T, device=device)[:num_mask]
        mask[b, idx] = True
    return mask  # [B,T]


# ---------- training step (self-supervised, no clean needed) ----------
def pretrain_step(model_tok, model_masked, head, x, num_bands=6, patch=16, mask_ratio=0.5):
    """
    x: [B,1,H,W] noisy real data
    """
    # Build stable targets (multi-band energy)
    e = multiband_energy_maps(x, num_bands=num_bands, pool_k=5)  # [B,K,H,W]

    # Tokenize (preserves shift info via grid tokens)
    tokens, (Hp, Wp), _ = model_tok(e)  # tokens [B,T,D]
    B, T, D = tokens.shape

    # Create mask on patch grid (no rotation/translation augmentation)
    mask = random_patch_mask(B, Hp, Wp, mask_ratio=mask_ratio, device=x.device)

    # Encode with masked transformer
    y = model_masked(tokens, mask)  # [B,T,D]

    # Predict per-patch per-band mean energy (avoid pixel-level noise copying)
    pred = head(y)  # [B,T,K]

    # Build target per patch: mean over pixels in each patch for each band
    # target: [B,T,K]
    K = num_bands
    # reshape e to patches
    B, K, H, W = e.shape
    assert H % patch == 0 and W % patch == 0
    e_p = e.view(B, K, H//patch, patch, W//patch, patch).mean(dim=(3,5))  # [B,K,Hp,Wp]
    tgt = e_p.flatten(2).transpose(1, 2)  # [B,T,K]

    # Loss only on masked patches
    loss = F.mse_loss(pred[mask], tgt[mask])
    return loss


# ---------- example wiring ----------
if __name__ == "__main__":
    B, H, W = 4, 256, 256
    num_bands = 6
    patch = 16

    x = torch.randn(B, 1, H, W)  # replace with your real noisy particles (CTF-corrected ok)

    tok = ConvTokenizer(c_in=num_bands, d=256, patch=patch)
    masked = MaskedTokenModel(d=256, depth=4, nhead=8)
    head = PatchReconHead(d=256, out_ch=num_bands, patch=patch)

    loss = pretrain_step(tok, masked, head, x, num_bands=num_bands, patch=patch, mask_ratio=0.6)
    print("loss:", float(loss))
