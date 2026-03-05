import torch
import webdataset as wds
import numpy as np
import os
import argparse
import deepspeed
from torch.utils.tensorboard import SummaryWriter

from FROST.models.tokenizer_autoencoder_3d import tokenizer_autoencoder_3d
from FROST.losses.tokenizer_autoencoder_3d_loss import tokenizer_autoencoder_3d_loss


def decode_sample(sample, augment_func):
    half1 = torch.from_numpy(sample['half1.npy']).float()
    half2 = torch.from_numpy(sample['half2.npy']).float()
    mask = torch.from_numpy(sample['mask.npy']).float()

    # [D, D, D] -> [1, D, D, D]
    hafl1 = half1.unsqueeze(0)
    hafl2 = half2.unsqueeze(0)
    mask = mask.unsqueeze(0)

    # Augmentation
    half1, half2 = augment_func(half1, half2)

    return {
        'half1': half1,
        'half2': half2,
        'mask': mask,
    }


def build_dataloader(
    shards,
    batch_size,
    num_workers,
    shuffle=True,
    repeat=True,
):
    dataset = (wds.WebDataset(shards, shardshuffle=shuffle).shuffle(
        100 if shuffle else 0).decode("numpy").map(decode_sample))

    if repeat:
        dataset = dataset.repeat()

    loader = wds.WebLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
    )

    return loader


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_shards", type=str, required=True)
    parser.add_argument("--val_shards", type=str, required=True)

    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=50)

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lambda_mse", type=float, default=0.05)

    parser.add_argument("--log_dir", type=str, default="runs/ae_pretrain")
    parser.add_argument("--save_dir", type=str, default="checkpoints")

    parser.add_argument("--local_rank", type=int, default=-1)
    return parser.parse_args()


def main():
    args = parse_args()

    deepspeed.init_distributed()

    model = tokenizer_autoencoder_3d()

    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=args.lr,
                                  weight_decay=1e-4)

    model, optimizer, _, _ = deepspeed.initialize(
        model=model,
        optimizer=optimizer,
        config='configs/deepspeed/pretrain_tokenizer_ae_3d_ds_config.json',
    )

    train_loader = build_dataloader(
        args.train_shards,
        args.batch_size,
        args.num_workers,
        shuffle=True,
    )
