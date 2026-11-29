"""Enumerate EGL devices and DRM PCI links without creating any GL context."""
import ctypes,json,os,subprocess
from pathlib import Path
from OpenGL import EGL
from fast_gauss import egl_utils as u
Query=ctypes.CFUNCTYPE(ctypes.c_char_p,ctypes.c_void_p,ctypes.c_int)
addr=EGL.eglGetProcAddress('eglQueryDeviceStringEXT');query=Query(addr) if addr else None
rows=[]
devices=u.eglQueryDevicesEXT(max_devices=128)
if len(devices)==128: raise RuntimeError("device list may be truncated")
for i,device in enumerate(devices):
 v=ctypes.c_longlong(-1);ok=bool(u.eglQueryDeviceAttribEXT(device,u.EGL_CUDA_DEVICE_NV,ctypes.byref(v)));path=query(device,0x3377) if query else None;path=path.decode() if path else None
 links=[]
 if path:
  for p in Path('/dev/dri/by-path').glob('*'):
   if p.resolve()==Path(path).resolve():links.append(p.name)
 rows.append({'egl_enumeration_index':i,'cuda_ordinal_attribute':v.value if ok else None,'drm_render_node':path,'drm_pci_links':links})
gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,pci.bus_id','--format=csv,noheader'],text=True).splitlines();out={'status':'egl_devices_enumerated_no_context','hostname':os.uname().nodename,'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES'),'EGL_DEVICE_ID_after_import':os.environ.get('EGL_DEVICE_ID'),'devices':rows,'nvidia_smi_gpu_mapping':gpus,'scope':'Enumerates EGL device attributes only, without initializing EGL displays or creating OpenGL/CUDA context. Does not prove CUDA interop or EGL mapping on its own.'};p=Path('/mnt/project/navhard-recovery-research-20261124T170555Z/operations/streetworld_egl_probe_full_20261125/RESULT.json');p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
