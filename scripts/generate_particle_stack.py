import numpy as np
import torch
from FROST.utils.ctf import ctf_2d
from FROST.transforms.project import project
from FROST.transforms.quaternion import random_quaternion
import argparse
import sys
import mrcfile
import starfile
import pandas as pd

# with mrcfile.open(sys.argv[1], permissive=True) as mrc:
#     volume = mrc.data.astype(np.float32).copy()
#     ps = mrc.voxel_size.x.item()

N = 30000
# N = sys.argv[2]

q = random_quaternion(N, device='cuda')

# volume = torch.from_numpy(volume).to('cuda')


# ctf params
def random_normal_tensor(shape, mean, std, min_val, max_val):
    tensor = torch.normal(mean=mean, std=std, size=shape)
    tensor = torch.clamp(tensor, min=min_val, max=max_val)
    return tensor


df1_A = random_normal_tensor((N,),
                             mean=15536.,
                             std=50.,
                             min_val=10000.,
                             max_val=20000.)
df2_A = random_normal_tensor((N,),
                             mean=15536.,
                             std=50.,
                             min_val=10000.,
                             max_val=20000.)
df_angle_deg = random_normal_tensor((N,),
                                    mean=30.,
                                    std=5.,
                                    min_val=0.,
                                    max_val=90.)
df_angle_rad = df_angle_deg / 180. * np.pi

df = starfile.read('./particles.star')
optics = pd.DataFrame(columns=df['optics'].columns.tolist())
particles = pd.DataFrame(columns=df['particles'].columns.tolist())
particles['rlnDefocusU'] = df1_A.cpu().numpy()
particles['rlnDefocusV'] = df2_A.cpu().numpy()
particles['rlnDefocusAngle'] = df_angle_deg.cpu().numpy()
# projs = project(volume, q, pixel_size=ps, )
