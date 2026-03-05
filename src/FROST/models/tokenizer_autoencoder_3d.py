'''
Tokenize 3D volumes

Inputs:
    x: [B, C, D, D, D]

'''
# TODO: 如果下游任务效果不好可尝试增加token数量,目前为3个
import torch
import torch.nn as nn
import torch.nn.functional as F
from FROST.transforms.pixelshuffle_3d import PixelShuffle3D, PixelUnshuffle3D


class ResBlock3D(nn.Module):

    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv3d(c, c, 3, padding=1)
        self.conv2 = nn.Conv3d(c, c, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, c)
        self.norm2 = nn.GroupNorm(8, c)

    def forward(self, x):
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.silu(h + x)


class Encoder3D(nn.Module):

    def __init__(self):
        super().__init__()
        self.pixelunshuffle = PixelUnshuffle3D(
            2)  # [B, 1, 256, 256, 256] -> [B, 8, 128, 128, 128]
        self.stem = nn.Conv3d(8, 32, 3, padding=1)

        self.stage1 = nn.Sequential(
            ResBlock3D(32),
            nn.Conv3d(32, 64, 3, stride=2, padding=1),  # D / 2
        )  # [B, 64, 64, 64, 64]

        self.stage2 = nn.Sequential(
            ResBlock3D(64),
            nn.Conv3d(64, 128, 3, stride=2, padding=1),  # D / 4
        )  # [B, 128, 32, 32, 32]

        self.stage3 = nn.Sequential(
            ResBlock3D(128),
            nn.Conv3d(128, 256, 3, stride=2, padding=1),  # D / 8
        )  # [B, 256, 16, 16, 16]

        self.stage4 = nn.Sequential(
            ResBlock3D(256),
            nn.Conv3d(256, 256, 3, stride=2, padding=1),  # D / 16
        )  # [B, 256, 8, 8, 8]

    def forward(self, x):
        x = self.pixelunshuffle(x)
        x = self.stem(x)
        f1 = self.stage1(x)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        return f2, f3, f4


class AttentionPool3D(nn.Module):

    def __init__(self, in_channels, d_model):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, d_model))
        self.key = nn.Conv3d(in_channels, d_model, 1)
        self.value = nn.Conv3d(in_channels, d_model, 1)

    def forward(self, x):
        '''
        x: [B, C, D, H, W]
        return: [B, d_model]
        '''
        B = x.shape[0]
        k = self.key(x).flatten(2)  # [B, d_model, D*H*W]
        v = self.value(x).flatten(2)  # [B, d_model, D*H*W]

        q = self.query.expand(B, -1).unsqueeze(1)  # [B, 1, d_model]
        attn = torch.softmax(torch.bmm(q, k) / (k.shape[1]**0.5),
                             dim=-1)  # [B, 1, D*H*W]
        pooled = torch.bmm(attn, v.transpose(1, 2)).squeeze(1)  # [B, d_model]
        return pooled


class VolumeTokenizer(nn.Module):

    def __init__(self, d_model=256):
        super().__init__()
        self.encoder = Encoder3D()
        self.pool2 = AttentionPool3D(128, d_model)
        self.pool3 = AttentionPool3D(256, d_model)
        self.pool4 = AttentionPool3D(256, d_model)

    def forward(self, x):
        f2, f3, f4 = self.encoder(x)

        t2 = self.pool2(f2)
        t3 = self.pool3(f3)
        t4 = self.pool4(f4)

        tokens = torch.stack([t2, t3, t4], dim=1)
        return tokens  # [B, 3, d_model]


class TokenTransformer(nn.Module):

    def __init__(self, d_model=256, n_heads=4, n_layers=2):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

    def forward(self, x):
        return self.encoder(x)


# class Decoder3D(nn.Module):
#
#     def __init__(self, d_model=256):
#         super().__init__()
#         self.fc = nn.Linear(d_model * 3, 256 * 8 * 8 * 8)
#
#         self.net = nn.Sequential(
#             nn.ConvTranspose3d(256, 128, 4, stride=2, padding=1),
#             nn.SiLU(),
#             nn.ConvTranspose3d(128, 64, 4, stride=2, padding=1),
#             nn.SiLU(),
#             nn.ConvTranspose3d(64, 32, 4, stride=2, padding=1),
#             nn.SiLU(),
#             nn.ConvTranspose3d(32, 8, 4, stride=2, padding=1),
#         )
#
#         self.pixelshuffle = PixelShuffle3D(2)
#
#     def forward(self, tokens):
#         B = tokens.shape[0]
#         x = tokens.flatten(1)
#         x = self.fc(x).view(B, 256, 8, 8, 8)
#         x = self.net(x)
#         return self.pixelshuffle(x)
class FiLM3D(nn.Module):
    '''
    Feature modulation layer for 3D volumes
    Convert token to gamma and beta
    '''

    def __init__(self, n_tokens, d_model, n_channels):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(n_tokens * d_model, 512), nn.SiLU(),
                                 nn.Linear(512, 2 * n_channels))

    def forward(self, tokens, x):
        '''
        tokens: [B, n_tokens=3, d_model=256]
        x: [B, C, D, H, W]
        '''
        B, C = x.shape[:2]
        h = tokens.flatten(1)
        gamma, beta = self.mlp(h).chunk(2, dim=-1)  # [B, C], [B, C]
        gamma = gamma.view(B, C, 1, 1, 1)
        beta = beta.view(B, C, 1, 1, 1)
        return gamma * x + beta


class Decoder3D(nn.Module):

    def __init__(self, d_model=256, n_tokens=3):
        super().__init__()

        # Start from f4: [B, 256, 8, 8, 8]
        self.up1 = nn.ConvTranspose3d(256, 256, 4, stride=2,
                                      padding=1)  # 8 -> 16
        self.up2 = nn.ConvTranspose3d(256, 128, 4, stride=2,
                                      padding=1)  # 16 -> 32
        self.up3 = nn.ConvTranspose3d(128, 64, 4, stride=2,
                                      padding=1)  # 32 -> 64
        self.up4 = nn.ConvTranspose3d(64, 32, 4, stride=2,
                                      padding=1)  # 64 -> 128

        self.film1 = FiLM3D(n_tokens, d_model, 256)
        self.film2 = FiLM3D(n_tokens, d_model, 128)
        self.film3 = FiLM3D(n_tokens, d_model, 64)
        self.film4 = FiLM3D(n_tokens, d_model, 32)

        self.act = nn.SiLU()

        self.to_voxel = nn.Conv3d(32, 8, 3, padding=1)
        self.pixelshuffle = PixelShuffle3D(2)  # 128 -> 256

    def forward(self, f4, tokens):
        x = self.up1(f4) # [B, 256, 16, 16, 16]
        x = self.act(self.film1(tokens, x))

        x = self.up2(x)  # [B, 128, 32, 32, 32]
        x = self.act(self.film2(tokens, x))

        x = self.up3(x)
        x = self.act(self.film3(tokens, x))

        x = self.up4(x)
        x = self.act(self.film4(tokens, x)) # [B, 32, 128, 128, 128]

        x = self.to_voxel(x) # [B, 8, 128, 128, 128]
        x = self.pixelshuffle(x) # [B, 1, 256, 256, 256]
        return x


class tokenizer_autoencoder_3d(nn.Module):

    def __init__(self, d_model=256):
        super().__init__()
        self.tokenizer = VolumeTokenizer(d_model)
        self.token_mixer = TokenTransformer(d_model)
        self.decoder = Decoder3D(d_model)

    def forward(self, x):
        # tokens = self.tokenizer(x)
        # tokens = self.token_mixer(tokens)
        # recon = self.decoder(tokens)
        # return recon, tokens
        f2, f3, f4 = self.tokenizer.encoder(x)
        tokens = self.tokenizer(x)
        tokens = self.token_mixer(tokens)
        recon = self.decoder(f4, tokens)
        return recon, tokens


if __name__ == "__main__":
    x = torch.randn(2, 1, 256, 256, 256).to('cuda')
    model = tokenizer_autoencoder_3d().to('cuda')
    recon, tokens = model(x)
    print(recon.shape)
    print(tokens.shape)
