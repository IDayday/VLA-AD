"""Candidate engineering: identical per-patch transforms, four CPU workers."""
from ob_common_v1 import *
from concurrent.futures import ThreadPoolExecutor


class ParallelImage:
 def __init__(self,workers=4):
  import model.utils.internvl_preprocess as original
  self.original=original;self.pool=ThreadPoolExecutor(workers)
 def __call__(self,image_file,input_size=448,max_num=12):
  import numpy as np,torch
  from PIL import Image
  image=(Image.fromarray(image_file.astype(np.uint8)) if isinstance(image_file,np.ndarray) else Image.open(image_file)).convert('RGB')
  transform=self.original.build_transform(input_size=input_size)
  images=self.original.dynamic_preprocess(image,image_size=input_size,use_thumbnail=True,max_num=max_num)
  values=list(self.pool.map(transform,images))
  return torch.stack(values)
 def close(self):self.pool.shutdown(wait=True)


def make_runtime():
 setup('main_cpu4')
 from runtime_perf import Runtime as Original
 import model.utils.internvl_preprocess as module
 entry=read(S2/'manifests/PROTOCOL.json')['entries']['K32_MAIN'];model=Original(entry)
 transform=ParallelImage(4);original=module.load_image;module.load_image=transform
 model.stage3_parallel_transform=transform;model.stage3_old_load_image=original
 return model


def close_runtime(model):
 import model.utils.internvl_preprocess as module
 module.load_image=model.stage3_old_load_image;model.stage3_parallel_transform.close();model.pool.shutdown(wait=True)


def CPU_check():
 setup('CPU_pixel_check')
 import torch,numpy as np,io
 from PIL import Image
 torch.set_num_threads(1)
 import model.utils.internvl_preprocess as module
 transform=ParallelImage(4);p=read(S2/'manifests/PROTOCOL.json');rows=[]
 for case in p['cases'][::10]:
  image=np.asarray(Image.open(io.BytesIO(Path(case['images'][0]).read_bytes())).convert('RGB'))
  left=time.perf_counter();expected=module.load_image(image,max_num=12);middle=time.perf_counter();actual=transform(image,max_num=12);end=time.perf_counter()
  assert torch.equal(actual,expected),case['index']
  rows.append(dict(index=case['index'],shape=list(actual.shape),exact=True,serial_ms=1000*(middle-left),parallel_ms=1000*(end-middle)))
 transform.close()
 save(ROOT/'engineering/CPU_PATCH_TRANSFORM_EXACT_V1.json',dict(status='PASS_DSW_CPU_ONLY_IDENTICAL_PATCH_TRANSFORMS',time=stamp(),rows=rows,
  not_GPU_or_formal_latency_result=True,transforms_and_pixel_math_unchanged=True,four_workers=True))
 print('B21_S3_CPU_PIXEL_CHECK',np.median([v['serial_ms'] for v in rows]),np.median([v['parallel_ms'] for v in rows]),flush=True)


if __name__=='__main__':CPU_check()
