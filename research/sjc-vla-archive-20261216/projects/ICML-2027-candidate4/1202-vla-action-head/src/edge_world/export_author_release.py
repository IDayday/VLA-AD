"""Read part two and the final author selections on the admitted release node."""

from concurrent.futures import ThreadPoolExecutor
import os
import socket

import torch

from export_canonical import CUDA_COUNT, canonical


if __name__ == '__main__':
    node = 'dlch36bkb1sl1c3u-master-0'
    if (socket.gethostname() != node or os.environ.get('COMPUTE_POOL_NODE') != node
            or not os.environ.get('COMPUTE_POOL_TASK') or torch.cuda.device_count() != CUDA_COUNT):
        raise RuntimeError('Expected 16 PPUs on the approved release node')
    torch.set_num_threads(1)
    with ThreadPoolExecutor(max_workers=CUDA_COUNT) as executor:
        canonical('full-fit-part-2', executor)
        canonical('full-fit', executor)
