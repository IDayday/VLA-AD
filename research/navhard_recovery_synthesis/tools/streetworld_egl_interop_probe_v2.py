"""One 4 KiB GL buffer and CUDA interop, on a guarded task GPU only."""
import ctypes
import json
from pathlib import Path
import time

from streetworld_egl_guard import install

OUT = Path(__file__).resolve().parents[1] / 'operations/streetworld_egl_interop_v2_20261126/results'


def cuda_ok(result):
    if int(result[0]) != 0:
        raise RuntimeError(f'CUDA interop failed: {result}')
    return result[1:]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t = time.monotonic()
    guard = install(1, 'GPU-c976d64e-44ea-d8bd-a026-d1c1f14d4db6', '0000:16:00.0')
    from cuda import cuda, cudart
    cuda_ok(cuda.cuInit(0))  # Driver init does not create a device context.
    context = cuda_ok(cuda.cuCtxGetCurrent())[0]
    if int(context) != 0:
        raise RuntimeError("unexpected CUDA context before device identity check")
    from fast_gauss import egl_utils as u
    from OpenGL import GL
    pci = cuda_ok(cudart.cudaDeviceGetPCIBusId(64, 0))[0].split(b'\0', 1)[0].decode('ascii').lower()
    if pci != '0000:16:00.0':
        raise RuntimeError(f'CUDA PCI mismatch: {pci}')
    cuda_ok(cudart.cudaSetDevice(0))
    ctx = u.eglContextManager(W=16, H=16)
    buffer = None
    resource = None
    mapped = False
    try:
        egl = u.egl
        address = egl.eglGetProcAddress('eglQueryDisplayAttribEXT')
        if not address:
            raise RuntimeError('EGL display query extension missing')
        query_display = ctypes.CFUNCTYPE(egl.EGLBoolean, egl.EGLDisplay, egl.EGLint, ctypes.POINTER(ctypes.c_ssize_t))(address)
        dev = ctypes.c_ssize_t(0)
        if not query_display(ctx.egl_display, 0x322C, ctypes.byref(dev)):
            raise RuntimeError('EGL_DEVICE_EXT query failed')
        query = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)(egl.eglGetProcAddress('eglQueryDeviceStringEXT'))
        node = query(ctypes.c_void_p(dev.value), 0x3377)
        if not node:
            raise RuntimeError('current EGL display has no DRM render node')
        node = Path(node.decode()).resolve()
        target = Path('/dev/dri/by-path/pci-0000:16:00.0-render')
        if not target.exists() or node != target.resolve():
            raise RuntimeError(f'actual EGL display device mismatch: {node}')
        renderer = GL.glGetString(GL.GL_RENDERER).decode()
        buffer = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, buffer)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, 4096, None, GL.GL_DYNAMIC_DRAW)
        GL.glFinish()
        resource = cuda_ok(cudart.cudaGraphicsGLRegisterBuffer(buffer, 0))[0]
        cuda_ok(cudart.cudaGraphicsMapResources(1, resource, 0)); mapped = True
        pointer, size = cuda_ok(cudart.cudaGraphicsResourceGetMappedPointer(resource))
        if not int(pointer) or size != 4096:
            raise RuntimeError('unexpected CUDA mapped pointer or size')
        cuda_ok(cudart.cudaGraphicsUnmapResources(1, resource, 0)); mapped = False
        cuda_ok(cudart.cudaGraphicsUnregisterResource(resource)); resource = None
        result = {'status': 'passed', 'guard': guard, 'actual_egl_render_node': str(node),
                  'cuda_visible_device_0_pci': pci, 'gl_renderer': renderer, 'buffer_bytes': int(size),
                  'wall_seconds': time.monotonic()-t,
                  'scope': 'minimal CUDA/GL registration, mapping and release; no model, scene, pixels or training'}
    finally:
        errors = []
        if mapped:
            try:
                cuda_ok(cudart.cudaGraphicsUnmapResources(1, resource, 0)); mapped = False
            except Exception as exc:
                errors.append(f'unmap: {exc!r}')
        if resource is not None:
            try:
                cuda_ok(cudart.cudaGraphicsUnregisterResource(resource)); resource = None
            except Exception as exc:
                errors.append(f'unregister: {exc!r}')
        if buffer is not None and resource is None:
            try:
                GL.glDeleteBuffers(1, [buffer])
            except Exception as exc:
                errors.append(f'buffer delete: {exc!r}')
        try:
            ctx.close()
        except Exception as exc:
            errors.append(f'context close: {exc!r}')
        if errors:
            raise RuntimeError('cleanup failed: ' + '; '.join(errors))
    (OUT/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
