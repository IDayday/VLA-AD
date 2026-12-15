"""Fetch the pinned Qwen-Drive planning release over the workspace senior route."""

import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


TASK = Path(__file__).resolve().parents[1]
TARGET = TASK.parent / "weights/Qwen-Drive-1.0-4B"
REPO = "Qwen/Qwen-Drive-1.0-4B"
REVISION = "28484089a7cc8c335cf5089fb0745cf7c49b6eaa"
CURL = [
    "/mnt/workspace/net-run", "senior", "--", "curl", "--fail",
    "--silent", "--show-error", "--location", "--retry", "4",
    "--retry-all-errors", "--connect-timeout", "20", "--max-time", "300",
]


def git_digest(path, size):
    digest = hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def valid(path, entry):
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return False
    if "lfs" in entry:
        with path.open("rb") as source:
            return hashlib.file_digest(source, "sha256").hexdigest() == entry["lfs"]["oid"]
    return git_digest(path, entry["size"]) == entry["oid"]


def fetch_large(url, partial, size):
    # HF's Xet CDN serves bounded byte ranges. Keep the prefix from earlier
    # transfers and use stable, individually restartable ranges after it.
    part_size = 512 * 1024**2
    partial.touch()
    prefix = partial.stat().st_size
    if prefix % part_size:
        prefix -= prefix % part_size
        with partial.open("r+b") as stream:
            stream.truncate(prefix)

    def fetch_range(start):
        end = min(start + part_size, size)
        expected = end - start
        path = partial.with_name(f"{partial.name}.{start:012d}")
        if not path.is_file() or path.stat().st_size != expected:
            code = subprocess.check_output(CURL + [
                "--range", f"{start}-{end - 1}", "--max-filesize", str(expected),
                "--output", str(path), "--write-out", "%{http_code}", url + "?download=true",
            ]).decode()
            if code != "206" or path.stat().st_size != expected:
                path.unlink(missing_ok=True)
                raise ValueError(f"Invalid byte range {start}-{end - 1}: HTTP {code}")
            print(f"downloaded {partial.name} range {start}-{end - 1}", flush=True)
        return path

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for path in pool.map(fetch_range, range(prefix, size, part_size)):
            with partial.open("ab") as output, path.open("rb") as source:
                shutil.copyfileobj(source, output, length=4 * 1024**2)
            path.unlink()


def fetch(entry):
    name = entry["path"]
    final = TARGET / name
    final.parent.mkdir(parents=True, exist_ok=True)
    shared_file = Path("/mnt/LLM_weight/Qwen-Drive-1.0-4B") / name
    if name.endswith(".safetensors") and not final.exists() and shared_file.is_file():
        if not valid(shared_file, entry):
            raise RuntimeError(f"Shared weight failed verification: {shared_file}")
        temp_link = final.with_name(final.name + ".link")
        temp_link.unlink(missing_ok=True)
        temp_link.symlink_to(shared_file)
        temp_link.replace(final)
        return name
    if not valid(final, entry):
        if final.is_symlink():
            raise RuntimeError(f"Shared model file is missing or corrupt: {final}")
        partial = final.with_name(final.name + ".partial")
        if partial.is_file() and partial.stat().st_size >= entry["size"]:
            if valid(partial, entry):
                partial.replace(final)
                return name
            partial.unlink()
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
        if entry["size"] >= 1024**3:
            fetch_large(url, partial, entry["size"])
        else:
            subprocess.run(CURL + ["--continue-at", "-", "--output", str(partial), url], check=True)
        if not valid(partial, entry):
            raise ValueError(f"HF digest mismatch: {name}")
        partial.replace(final)
    return name


def main():
    import fcntl

    TARGET.mkdir(parents=True, exist_ok=True)
    with (TARGET / ".fetch.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        shared = Path("/mnt/LLM_weight/Qwen-Drive-1.0-4B")
        if (shared / "manifest.json").is_file():
            release = json.loads((shared / "manifest.json").read_text())
            if release["revision"] != REVISION or release["repo"] != REPO:
                raise RuntimeError("Shared Qwen-Drive release does not match the pinned project revision")
            tree = release["files"]
        else:
            url = f"https://huggingface.co/api/models/{REPO}/tree/{REVISION}?recursive=true"
            tree = json.loads(subprocess.check_output(CURL + [url]))
        entries = [
            entry for entry in tree
            if entry["type"] == "file"
            and (entry["path"].startswith(("planner-sft/", "planner-rl/"))
                 or ("/" not in entry["path"]
                     and entry["path"].endswith((".json", ".jinja", ".txt", ".safetensors"))))
        ]
        expected = {"model.safetensors", "planner-sft/model.safetensors", "planner-rl/model.safetensors"}
        if not expected.issubset({entry["path"] for entry in entries}):
            raise ValueError("Pinned release is missing a planning checkpoint")
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for name in pool.map(fetch, entries):
                print(f"verified {name}", flush=True)
        receipt = {"repo": REPO, "revision": REVISION, "files": entries}
        temporary = TARGET / "manifest.json.partial"
        temporary.write_text(json.dumps(receipt, indent=2) + "\n")
        temporary.replace(TARGET / "manifest.json")


if __name__ == "__main__":
    main()
