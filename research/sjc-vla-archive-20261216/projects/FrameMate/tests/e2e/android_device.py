"""Run an isolated acceptance APK on a dedicated emulator."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import subprocess

import uiautomator2 as u2

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "cn.framemate.acceptance"
APK = ROOT / "app/build/outputs/apk/debug/app-debug.apk"


@contextmanager
def test_install(serial, apk=APK, grant_runtime=False):
    sdk = os.environ.get("ANDROID_HOME") or str(Path(os.environ["LOCALAPPDATA"])/"Android/Sdk")
    adb = str(Path(sdk)/"platform-tools/adb.exe")
    os.environ["ADBUTILS_ADB_PATH"] = adb
    def command(*args2):
        return subprocess.check_output([adb, "-s", serial, *args2], text=True, encoding="utf8").strip()
    assert command("shell","getprop","ro.kernel.qemu") == "1", "An emulator is required"
    assert not command("shell","pm","list","packages",PACKAGE), "Acceptance package already installed; use a fresh test emulator"
    aapt = Path(sdk)/"build-tools/35.0.0/aapt.exe"
    info = subprocess.check_output([str(aapt),"dump","badging",str(apk)],encoding="utf8")
    assert f"package: name='{PACKAGE}'" in info, "Build using -PacceptanceApp"
    flags = ["-g"] if grant_runtime else []
    command("install", *flags, str(apk))
    try:
        device = u2.connect(serial)
        device.screen_on()
        yield device
    finally:
        # Remove only MediaStore rows whose UUID and URI are recorded by this fresh test install.
        listing = subprocess.run([adb, "-s", serial, "shell", "run-as", PACKAGE, "ls", "files/works"],
                                 capture_output=True, text=True)
        work_ids = listing.stdout.splitlines() if listing.returncode == 0 else []
        for work_id in work_ids:
            if not re.fullmatch(r"[0-9a-f-]{36}", work_id):
                continue
            record = json.loads(command("shell", "run-as", PACKAGE, "cat", f"files/works/{work_id}/work.json"))
            uri = record["albumUri"]
            if record["id"] == work_id and re.fullmatch(r"content://media/external_primary/images/media/[0-9]+", uri):
                command("shell", "content", "delete", "--uri", uri)
        command("uninstall",PACKAGE)
