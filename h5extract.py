import numpy as np
import h5py # type: ignore
import tifffile
from multiprocessing import Process, Queue, cpu_count
import rq
import redis

# Path to HDF5 file
h5_file = '/mnt/g/BAMline_25_03/AA6014-V2211291_6D/00175_AA6014-V2211291_6D_____Z20_Y17600_24000eV_10x_200ms/segmentation v3/v3_2.h5'


# Convert to tiff
with h5py.File(h5_file, 'r') as f:
    for i in range(f['images'].shape[0]):
        img_arr = f['images'][i, :]
        cv2.imwrite(f'test_img_{i:03}.tiff', img_arr)

# Implement chunking
