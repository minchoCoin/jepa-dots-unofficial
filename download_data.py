import time
from concurrent.futures import ThreadPoolExecutor

import h5py
from huggingface_hub import hf_hub_download, list_repo_files

from jepa_dots.utils import DATA, SUITES, require_gpu, setup_libero

repo = "yifengzhu-hf/LIBERO-datasets"


def fetch(name):
    for attempt in range(5):
        try:
            path = hf_hub_download(repo, name, repo_type="dataset", local_dir=DATA)
            with h5py.File(path) as f:
                data = f["data"]
                assert len(data) == 50, name
                return sum(len(d["actions"]) for d in data.values())
        except Exception as exc:
            if attempt == 4:
                raise
            print(name, type(exc).__name__)
            time.sleep(3 * 2**attempt)


def main():
    require_gpu()
    base = setup_libero()
    files = sorted(
        n
        for n in list_repo_files(repo, repo_type="dataset")
        if n.split("/")[0] in SUITES and n.endswith(".hdf5")
    )
    assert len(files) == 40, files
    frames = 0
    with ThreadPoolExecutor(5) as pool:
        for i, count in enumerate(pool.map(fetch, files), 1):
            frames += count
            print(f"{i}/40 {files[i - 1]} ({frames} total frames)", flush=True)
    import torch
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    print(torch.__version__, torch.cuda.get_device_name())
    task = benchmark.get_benchmark_dict()[SUITES[0]]().get_task(0)
    env = OffScreenRenderEnv(
        bddl_file_name=str(base / "bddl_files" / task.problem_folder / task.bddl_file),
        camera_heights=128,
        camera_widths=128,
    )
    try:
        env.reset()
        obs = env.step([0.0] * 6 + [-1.0])[0]
        print({k: v.shape for k, v in obs.items()})
    finally:
        env.close()


if __name__ == "__main__":
    main()
