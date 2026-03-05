'''
Preprocess cryoEM density maps (.map) to trainable .pt tensor files

1. Read map files and check if cubic
2. Scale to 2 Å/voxel
3. Crop or pad to 256³ voxels
4. Generate and apply soft-edged spherical mask with radius 128
5. Generate and apply lowpass mask
6. Normalize
7. Convert to float16
'''
import torch
import mrcfile
import numpy as np
from scipy.ndimage import zoom
from FROST.transforms.masker import create_sphere_mask, create_automatic_mask, apply_mask
from FROST.transforms.pad_or_crop_3d import pad_or_crop_3d
from pathlib import Path
import multiprocessing as mp
import webdataset as wds


def _collect_half_map_pairs(root):
    root = Path(root)
    pairs = []

    for p in root.glob('emd_*_half_map_1.map'):
        p2 = p.with_name(p.name.replace('_1.map', '_2.map'))
        if p2.exists():
            pairs.append((p, p2))


def _process_one_pair(args):
    half1_path, half2_path = args
    target_voxel_size = 2.0

    try:
        # check half map pair
        if not _check_half_map_pair(half1_path, half2_path):
            return None

        # Load maps
        vol1, vs = _load_mrc(half1_path)
        vol2, _ = _load_mrc(half2_path)

        # scale to 2 Å/voxel
        vol1 = _scale_voxel_size(vol1, vs, target_vs=target_voxel_size)
        vol2 = _scale_voxel_size(vol2, vs, target_vs=target_voxel_size)

        # pad or crop to 256³
        vol1 = pad_or_crop_3d(vol1, target_size=256, pad_value=0.0)
        vol2 = pad_or_crop_3d(vol2, target_size=256, pad_value=0.0)

        # mask
        spherical_mask = create_sphere_mask(vol1, radius=128, edge_width=3.)
        lowpass_mask = create_automatic_mask(vol1,
                                             voxel_size=vs,
                                             cutoff_resolution=30,
                                             soft_edge_width=3.)
        mask = torch.min(spherical_mask, lowpass_mask)
        vol1 = apply_mask(vol1, mask)
        vol2 = apply_mask(vol2, mask)

        # Normalize
        vol1 = _masked_RMS_norm(vol1, mask)
        vol2 = _masked_RMS_norm(vol2, mask)

        # Convert to float16
        vol1 = vol1.to(torch.float16)
        vol2 = vol2.to(torch.float16)
        mask = mask.to(torch.float16)

        vol1 = vol1.numpy()
        vol2 = vol2.numpy()
        mask = mask.numpy()

        return {
            "__key__": half1_path.stem.replace("_half_map_1", ""),
            "half1.npy": vol1,
            "half2.npy": vol2,
            "mask.npy": mask,
            "meta.json": {
                "id": half1_path.stem.replace("_half_map_1", ""),
                "original_voxel_size": vs,
                "voxel_size": 2.0,
            }
        }

    except Exception as e:
        return None


def _check_mrc_shape(fpath):
    try:
        with mrcfile.open(fpath, permissive=True, header_only=True) as mrc:
            D, H, W = int(mrc.header.nz), int(mrc.header.ny), int(mrc.header.nx)
            if D == H == W:
                return fpath
    except Exception:
        return None


def _check_half_map_pair(path1, path2):
    try:
        with mrcfile.open(path1, permissive=True, header_only=True) as mrc1, \
             mrcfile.open(path2, permissive=True, header_only=True) as mrc2:
            D1, H1, W1 = int(mrc1.header.nz), int(mrc1.header.ny), int(
                mrc1.header.nx)
            D2, H2, W2 = int(mrc2.header.nz), int(mrc2.header.ny), int(
                mrc2.header.nx)
            vs1 = float(mrc1.voxel_size.x)
            vs2 = float(mrc2.voxel_size.x)
            if D1 == H1 == W1 and D2 == H2 == W2 and D1 == D2 and vs1 == vs2:
                return True
    except Exception:
        return False


def _load_mrc(path):
    with mrcfile.open(path, permissive=True) as mrc:
        data = np.asarray(mrc.data, dtype=np.float32).copy()
        voxel_size = float(mrc.voxel_size.x)
    vol = torch.from_numpy(data)  # (D, H, W)
    return vol, voxel_size


def _scale_voxel_size(x: torch.Tensor,
                      vs: float,
                      target_vs: float = 2.0) -> torch.Tensor:
    '''
    Args:
        x: (D, H, W) input tensor
        vs: original voxel sizes in Å/voxel
        target_vs: target voxel size in Å/voxel

    Returns:
        (D, H, W)
    '''
    scale = vs / target_vs
    if abs(scale - 1.0) < 1e-3:
        return x
    x_np = x.numpy()
    zoomed_x = zoom(x_np, zoom=scale, order=1)  # trilinear
    return torch.from_numpy(zoomed_x)


def _masked_RMS_norm(x: torch.Tensor,
                     mask: torch.Tensor,
                     eps: float = 1e-6) -> torch.Tensor:
    '''
    Normalize
    '''

    valid = mask > 0
    scale = torch.sqrt(torch.mean(x[valid]**2))
    return x / (scale + eps)


def _masked_mean_std_norm(x: torch.Tensor,
                          mask: torch.Tensor,
                          eps: float = 1e-6) -> torch.Tensor:
    '''
    Normalize
    '''
    valid = mask > 0
    mean = torch.mean(x[valid])
    std = torch.std(x[valid])
    return (x - mean) / (std + eps)


def save_pt(data: torch.Tensor, meta: dict, out_path: str):
    '''
    Save preprocessed tensor and metadata to .pt file
    '''
    torch.save({'data': data, 'meta': meta}, out_path)


# def _write_webdataset(pairs, out_pattern):
#     with wds.ShardWriter(out_pattern, maxcount=1,
#                          compress=True) as sink, mp.Pool(6) as pool:
#         for sample in pool.imap_unordered(
#                 _process_one_pair,
#                 pairs,
#                 chunksize=2,
#         ):
#             if sample is None:
#                 continue
#             sink.write(sample)


def write_webdataset(
    tasks,
    out_dir,
    num_workers=6,
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pattern = str(out_dir / 'emd_%05d.tar')

    with wds.ShardWriter(
            pattern,
            maxcount=1,
            compress=True,
    ) as sink, mp.Pool(num_workers) as pool:
        for sample in pool.imap_unordered(
                _process_one_pair,
                tasks,
                chunksize=1,
        ):
            if sample is None:
                # print("N!")
                continue
            sink.write(sample)


if __name__ == "__main__":
    # pool = mp.Pool(processes=6)
    # h1p = '/Data/emdbs/test/emd_74526_half_map_1.map'
    # h2p = '/Data/emdbs/test/emd_74526_half_map_2.map'
    # d = _process_one_pair((Path(h1p), Path(h2p)))
    # print(d['__key__'])
    # print(d['mask.npy'].shape)
    # print(d['meta.json']['voxel_size'])
    # data = d['half1.npy']
    # with mrcfile.new('./preprocessed_map.map', overwrite=True) as mrc:
    #     mrc.set_data(data)
    #     mrc.voxel_size = 2.0

    # with wds.TarWriter("tete.tar") as sink:
    #     sink.write(d)

    root = Path('/Data/emdbs/test')

    tasks = []
    for p in root.glob('emd_*_half_map_1.map'):
        p2 = p.with_name(p.name.replace('_1.map', '_2.map'))
        if p2.exists():
            tasks.append((p, p2))
        # print(p)
        # print(p2)

    write_webdataset(
        tasks,
        out_dir='/Data/emdbs/shards',
        num_workers=6,
    )
