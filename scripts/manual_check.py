'''
Manual check webdataset volume data
'''

import tarfile
import io
import numpy as np


def load_volume_from_tar(tar_path, suffix):
    with tarfile.open(tar_path, 'r') as tar:
        matches = [
                m for m in tar.getmembers()
                if m.name.endswith(suffix)
                ]
        if len(matches) == 0:
            raise FileNotFoundError(f"No file ending with {suffix} in {tar_path}")
        if len(matches) > 1:
            raise RuntimeError(
                    f"Multiple {suffix} files in {tar_path}: {[m.name for m in matches]}"
                    )
        member = matches[0]
        f = tar.extractfile(member)
        return np.load(io.BytesIO(f.read()))


def three_view(vol):
    return {
        "xy": vol.max(axis=0),
        "xz": vol.max(axis=1),
        "yz": vol.max(axis=2),
    }


import streamlit as st
import matplotlib.pyplot as plt
import glob
from pathlib import Path
import shutil

def list_shards(shard_dir, suffix='.tar'):
    shard_dir = Path(shard_dir)
    return sorted(shard_dir.glob(f"*{suffix}"))

def mark_reject(shard):
    shutil.move(shard, '/Data/emdbs/rejected_shards/')

st.set_page_config(layout='wide')

shards = sorted(list_shards('/Data/emdbs/shards/'))

N = 16
start = st.session_state.get('start', 0)
batch = shards[start:start + N]

for shard in batch:
    st.subheader(shard.name)

    half1 = load_volume_from_tar(shard, '.half1.npy')
    half2 = load_volume_from_tar(shard, '.half2.npy')
    mask = load_volume_from_tar(shard, '.mask.npy')

    cols = st.columns(3)
    for col, vol in zip(cols, [half1, half2, mask]):
        views = three_view(vol)
        fig, axs = plt.subplots(1, 3, figsize=(6,2))
        for ax, img in zip(axs, views.values()):
            ax.imshow(img, cmap='gray')
            ax.axis('off')
        col.pyplot(fig)

    c1, c2 = st.columns(2)
    if c1.button("KEEP", key=shard.name+"_k"):
        pass
    if c2.button("REJECT", key=shard.name+"_r"):
        mark_reject(shard)

if st.button("NEXT"):
    st.session_state["start"] = start + N

