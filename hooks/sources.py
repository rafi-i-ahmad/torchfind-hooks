"""Download library *source* (no binaries, nothing imported) so docstrings can be read statically.

Only needed where the libraries are not installed. In an environment that already has
torch, transformer_lens and the rest (for example an ARENA environment), `hooks docs`
reads docstrings by importing them and this step can be skipped.

  python -m hooks sources            # torch source subset + the wheels listed in config.SOURCE_PACKAGES
"""
from __future__ import annotations

import json
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

from . import config


def site_dir() -> Path:
    d = config.VENDOR / "site"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _want_torch(name: str) -> bool:
    if not name.endswith((".py", ".pyi")):
        return False
    if name in config.TORCH_KEEP:
        return True
    if any(name.startswith(d) for d in config.TORCH_KEEP_DIRS):
        return True
    parts = name.split("/")
    return config.TORCH_KEEP_TOP and (len(parts) == 2 or (len(parts) == 3 and parts[1] == "nn"))


def fetch_torch(version: str | None = None) -> int:
    """Pull Python sources and stubs out of a torch wheel with HTTP range requests (needs `remotezip`)."""
    from remotezip import RemoteZip

    url = "https://pypi.org/pypi/torch/json" if version is None else f"https://pypi.org/pypi/torch/{version}/json"
    meta = json.load(urllib.request.urlopen(url, timeout=60))
    wheels = [f for f in meta["urls"] if f["filename"].endswith(".whl")]
    wheel = min(wheels, key=lambda f: f["size"])  # sources are identical across platforms; take the smallest
    n = 0
    with RemoteZip(wheel["url"]) as z:
        for name in z.namelist():
            if _want_torch(name):
                dst = site_dir() / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(z.read(name))
                n += 1
    (config.VENDOR / "torch_version.txt").write_text(meta["info"]["version"] + "\n")
    print(f"torch {meta['info']['version']}: {n} source files from {wheel['filename']}")
    return n


def fetch_wheels(packages: dict[str, str] | None = None) -> dict[str, str]:
    """`pip download --no-deps` each package and unpack only .py / .pyi files. Returns {import_name: status}."""
    packages = packages or config.SOURCE_PACKAGES
    wheels = config.VENDOR / "wheels"
    wheels.mkdir(parents=True, exist_ok=True)
    status = {}
    for import_name, pypi in packages.items():
        if (site_dir() / import_name).exists():
            status[import_name] = "already present"
            continue
        before = set(wheels.glob("*.whl"))
        r = subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--no-deps", "--only-binary=:all:",
                            "-d", str(wheels), pypi], capture_output=True, text=True)
        new = set(wheels.glob("*.whl")) - before
        if r.returncode != 0 or not new:
            status[import_name] = "download failed"
            continue
        whl = next(iter(new))
        with zipfile.ZipFile(whl) as z:
            names = [n for n in z.namelist() if n.endswith((".py", ".pyi")) and ".." not in n and not n.startswith("/")]
            for n in names:
                dst = site_dir() / n
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(z.read(n))
        whl.unlink()
        status[import_name] = f"{len(names)} files from {whl.name}"
    return status


def main(torch_version: str | None = None, skip_torch: bool = False) -> None:
    if not skip_torch:
        fetch_torch(torch_version)
    for k, v in fetch_wheels().items():
        print(f"{k:18s} {v}")
