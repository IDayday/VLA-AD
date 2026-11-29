"""Fail-closed EGL device selection for task-local single-GPU StreetWorld pilots.

Install before creating any GL context. Does not alter upstream source. Selection
uses both physical PCI identity and the visible CUDA ordinal, not EGL list index.
"""
import ctypes
import os
from pathlib import Path
import re
import subprocess


def select_unique(rows, expected_pci):
    matches = [r for r in rows if expected_pci.lower() in r['pci'] and r['cuda_ordinal'] == 0]
    if len(matches) != 1:
        raise RuntimeError(f'unsafe EGL mapping: {expected_pci}: {matches}')
    return matches[0]['device']


def install(expected_index, expected_uuid, expected_pci):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(expected_index):
        raise RuntimeError('single physical CUDA_VISIBLE_DEVICES index required')
    smi = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,pci.bus_id',
                                   '--format=csv,noheader'], text=True)
    lines = [tuple(x.strip() for x in line.split(',')) for line in smi.splitlines()]
    matched = [x for x in lines if x[0] == str(expected_index)]
    if len(matched) != 1 or matched[0][1] != expected_uuid or not matched[0][2].lower().endswith(expected_pci.lower()):
        raise RuntimeError('nvidia-smi GPU identity mismatch')
    from fast_gauss import egl_utils as u, gl_utils
    egl = u.egl
    if gl_utils.eglctx is not None or bool(egl.eglGetCurrentContext()) or bool(egl.eglGetCurrentDisplay()):
        raise RuntimeError('EGL was already initialized in the current thread')
    addr = egl.eglGetProcAddress('eglQueryDeviceStringEXT')
    if not addr:
        raise RuntimeError('EGL device string extension missing')
    query = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)(addr)

    def guarded_display():
        rows = []
        devices = u.eglQueryDevicesEXT(max_devices=128)
        if len(devices) == 128:
            raise RuntimeError('EGL device enumeration may be truncated')
        for device in devices:
            val = ctypes.c_longlong(-1)
            ok = u.eglQueryDeviceAttribEXT(device, u.EGL_CUDA_DEVICE_NV, ctypes.byref(val))
            egl.eglGetError()  # Unsupported device attributes may leave an EGL error.
            raw = query(device, 0x3377)  # EGL_DRM_RENDER_NODE_FILE_EXT
            egl.eglGetError()
            node = Path(raw.decode()) if raw else None
            names = []
            if node is not None and node.exists():
                for path in Path('/dev/dri/by-path').glob('pci-*-render'):
                    if path.resolve() == node.resolve():
                        m = re.fullmatch(r'pci-([0-9a-fA-F:.]+)-render', path.name)
                        if m:
                            names.append(m.group(1).lower())
            rows.append({'device': device, 'pci': names, 'cuda_ordinal': val.value if ok else None})
        device = select_unique(rows, expected_pci)
        egl.eglGetError()  # Clear any residual enumeration error before display creation.
        display = u.eglGetPlatformDisplayEXT(u.EGL_PLATFORM_DEVICE_EXT, device, None)
        if display == egl.EGL_NO_DISPLAY or egl.eglGetError() != egl.EGL_SUCCESS:
            raise RuntimeError('failed to obtain display for authorized GPU')
        if egl.eglInitialize(display, None, None) != egl.EGL_TRUE or egl.eglGetError() != egl.EGL_SUCCESS:
            raise RuntimeError('failed to initialize authorized display')
        return display

    original_context_init = u.eglContextManager.__init__

    def guarded_context_init(self, *args, **kwargs):
        # Upstream otherwise silently reuses an already-current context.
        if bool(egl.eglGetCurrentContext()) or bool(egl.eglGetCurrentDisplay()):
            raise RuntimeError('refusing to reuse an unverified EGL context')
        return original_context_init(self, *args, **kwargs)

    u.create_initialized_egl_device_display = guarded_display
    u.eglContextManager.__init__ = guarded_context_init
    return {'expected_index': expected_index, 'expected_uuid': expected_uuid,
            'expected_pci': expected_pci, 'guard_installed': True}
