"""No-context unit checks for fail-closed EGL guard branches."""
import os
import sys
import types
import unittest
from unittest.mock import patch

import streetworld_egl_guard as guard


class FakeEGL:
    EGL_TRUE = 1
    EGL_SUCCESS = 0x3000
    EGL_NO_DISPLAY = 0
    EGLBoolean = int
    EGLDisplay = int
    EGLint = int
    def __init__(self): self.context = 0; self.display = 0; self.initialize_ok = True
    def eglGetCurrentContext(self): return self.context
    def eglGetCurrentDisplay(self): return self.display
    def eglGetProcAddress(self, _): return 1
    def eglGetError(self): return self.EGL_SUCCESS
    def eglInitialize(self, *_): return int(self.initialize_ok)


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.egl = FakeEGL()
        self.mod = types.ModuleType('fast_gauss')
        self.u = types.SimpleNamespace(egl=self.egl, EGL_CUDA_DEVICE_NV=123,
            EGL_PLATFORM_DEVICE_EXT=123, eglQueryDevicesEXT=lambda **kw: [1],
            eglQueryDeviceAttribEXT=lambda *args: False,
            eglGetPlatformDisplayEXT=lambda *args: 3)
        class Context:
            def __init__(self): pass
        self.u.eglContextManager = Context
        self.mod.egl_utils = self.u
        self.mod.gl_utils = types.SimpleNamespace(eglctx=None)
        self.mock = [patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES':'1'}),
            patch.dict(sys.modules, {'fast_gauss':self.mod}),
            patch.object(guard.subprocess, 'check_output', return_value='1, GPU-ok, 00000000:16:00.0\n'),
            patch.object(guard.ctypes, 'CFUNCTYPE', return_value=lambda addr: lambda *a: None)]
        for p in self.mock: p.start(); self.addCleanup(p.stop)

    def install(self): return guard.install(1, 'GPU-ok', '0000:16:00.0')

    def test_match_uniqueness(self):
        row={'device':1,'pci':['0000:16:00.0'],'cuda_ordinal':0}
        self.assertEqual(guard.select_unique([row, dict(row,device=14,cuda_ordinal=None)],'0000:16:00.0'),1)
        for rows in ([], [row,row], [dict(row,cuda_ordinal=None)], [dict(row,pci=['0000:10:00.0'])]):
            with self.assertRaises(RuntimeError): guard.select_unique(rows,'0000:16:00.0')

    def test_identity_and_visibility_fail(self):
        with self.assertRaises(RuntimeError): guard.install(1, 'GPU-wrong','0000:16:00.0')
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES':'0'}):
            with self.assertRaises(RuntimeError): self.install()

    def test_existing_context_and_cache_fail(self):
        self.egl.context=5
        with self.assertRaises(RuntimeError): self.install()
        self.egl.context=0;self.mod.gl_utils.eglctx=object()
        with self.assertRaises(RuntimeError): self.install()

    def test_truncation_fails(self):
        self.install();self.u.eglQueryDevicesEXT=lambda **kw: list(range(128))
        with self.assertRaises(RuntimeError):self.u.create_initialized_egl_device_display()

    def test_context_reuse_fails(self):
        self.install();self.egl.context=5
        with self.assertRaises(RuntimeError):self.u.eglContextManager()

    def test_display_and_initialize_fail(self):
        self.install()
        with patch.object(guard,'select_unique',return_value=1):
            self.u.eglGetPlatformDisplayEXT=lambda *a:0
            with self.assertRaises(RuntimeError):self.u.create_initialized_egl_device_display()
            self.u.eglGetPlatformDisplayEXT=lambda *a:3;self.egl.initialize_ok=False
            with self.assertRaises(RuntimeError):self.u.create_initialized_egl_device_display()


if __name__ == '__main__': unittest.main()
