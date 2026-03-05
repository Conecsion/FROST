import torch


class PixelUnshuffle3D:
    '''
    Downsample 3D tensors and expand channels
    Make sure D==H==W and D%f==0
    '''

    def __init__(self, downsample_factor: int = 2):
        super().__init__()
        self.f = downsample_factor

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        '''
        Args:
            x: [B, C, D, H, W]
        
        Returns:
            [B, C*f^3, D//f, H//f, W//f]
        '''
        f = self.f
        N, C, D, H, W = x.shape
        assert D == H == W, "Input density map must be a cubic, ie. D=H=W"
        assert D % f == 0, "Input density map must be divisible by downsample factor"
        x = x.view(N, C, D // f, f, H // f, f, W // f, f)
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        return x.view(N, C * f**3, D // f, H // f, W // f)


class PixelShuffle3D:
    '''
    Upsample 3D tensors and reduce channels
    '''

    def __init__(self, upsample_factor: int = 2):
        super().__init__()
        self.f = upsample_factor

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        f = self.f
        N, C, D, H, W = x.shape
        assert C % (f**3) == 0, "Channels not divisible by factor^3"
        x = x.view(N, C // f**3, f, f, f, D, H, W)
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        return x.view(N, C // f**3, D * f, H * f, W * f)
