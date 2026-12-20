"""Project paths and automatic LIBERO setup. Import before simulator libraries."""

import os
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text())
TRAIN = CONFIG["training"]
DATA, CKPT, RESULTS = [
    ROOT / Path(CONFIG["paths"][key]).expanduser()
    for key in ("datasets", "checkpoints", "results")
]
REV = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
CACHE = ROOT / ".cache"
LIBERO = CACHE / ("LIBERO-" + REV)
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")

for key, value in dict(
    MUJOCO_GL="egl",
    PYOPENGL_PLATFORM="egl",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    HF_HUB_DISABLE_XET="1",
    HF_HUB_DOWNLOAD_TIMEOUT="120",
).items():
    os.environ.setdefault(key, value)


def require_gpu(training=False):
    import torch

    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA unavailable. Check the NVIDIA driver and install CUDA-enabled torch and torchvision."
        )
    if training and not torch.cuda.is_bf16_supported():
        raise SystemExit("Training requires a BF16-capable CUDA device.")


def checkpoint():
    path = CKPT / "best.pt"
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Run python train.py or place best.pt there.")
    return path


def setup_libero():
    """Called by the parent before evaluation workers inherit sys.path and config."""
    CACHE.mkdir(exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    if not LIBERO.exists():
        print("Downloading LIBERO simulator assets...", flush=True)
        url = f"https://codeload.github.com/Lifelong-Robot-Learning/LIBERO/tar.gz/{REV}"
        with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
            with (
                urllib.request.urlopen(url, timeout=120) as response,
                tarfile.open(fileobj=response, mode="r|gz") as archive,
            ):
                archive.extractall(tmp, filter="data")
            (Path(tmp) / LIBERO.name).rename(LIBERO)
    base = LIBERO / "libero/libero"
    paths = dict(
        benchmark_root=base,
        bddl_files=base / "bddl_files",
        init_states=base / "init_files",
        assets=base / "assets",
        datasets=DATA,
    )
    for path in paths.values():
        if not path.is_dir():
            raise SystemExit(
                f"Missing LIBERO directory {path}. Check the simulator cache."
            )
    config = CACHE / "config.yaml"
    config.write_text(yaml.safe_dump({k: str(v) for k, v in paths.items()}))
    os.environ["LIBERO_CONFIG_PATH"] = str(CACHE)
    sys.path.insert(0, str(LIBERO))
    return base
