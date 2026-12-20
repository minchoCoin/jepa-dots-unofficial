import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch

from jepa_dots.model import Dots
from jepa_dots.utils import RESULTS, SUITES, checkpoint, require_gpu, setup_libero


def snapshot(o):
    from robosuite.utils.transform_utils import quat2axisangle

    x = np.stack([o["agentview_image"], o["robot0_eye_in_hand_image"]])
    p = np.concatenate(
        [
            o["robot0_joint_pos"],
            o["robot0_gripper_qpos"],
            o["robot0_eef_pos"],
            quat2axisangle(o["robot0_eef_quat"].copy()),
        ]
    )
    return x, p.astype("f")


def encode(env, states, path):
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "768x768",
        "-r",
        "20",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i, stored in enumerate(states):
            env.sim.set_state_from_flattened(stored)
            env.sim.forward()
            frame = env.sim.render(width=768, height=768, camera_name="agentview")[
                ::-1
            ].tobytes()
            proc.stdin.write(
                frame * (11 if i == 0 else 21 if i == len(states) - 1 else 1)
            )
    if proc.returncode:
        raise RuntimeError("encoding failed")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-f", "null", "-"],
        check=True,
    )


@torch.inference_mode()
def record(suite, index, model, mean, std, text, rows, out, digest):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bench = benchmark.get_benchmark_dict()[suite]()
    task = bench.get_task(index)
    with torch.serialization.safe_globals(
        [
            np.core.multiarray._reconstruct,
            np.ndarray,
            np.dtype,
            type(np.dtype("float64")),
            type(np.dtype("float32")),
        ]
    ):
        states = bench.get_task_init_states(index)
    assert len(states) >= 50
    env = OffScreenRenderEnv(
        bddl_file_name=str(
            Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        ),
        camera_heights=128,
        camera_widths=128,
    )

    try:
        candidates = sorted(
            [
                r
                for r in rows
                if r["success"] and r["suite"] == suite and r["index"] == index
            ],
            key=lambda r: r["steps"],
        )
        for r in candidates[:10]:
            episode = r["episode"]
            stream, init = divmod(episode, 50)
            seed = 50000 * (stream + 1) + index * 1000 + init
            env.seed(seed)
            env.reset()
            env.set_init_state(np.asarray(states[init]))
            for _ in range(10):
                obs = env.step([0.0] * 6 + [-1.0])[0]
            prev, _ = snapshot(obs)
            success = False
            steps = 0
            history = [env.get_sim_state().copy()]
            while steps < 600 and not success:
                cur, p = snapshot(obs)

                x = torch.from_numpy(np.stack([prev, cur])[None]).cuda()
                y = torch.from_numpy(p[None]).cuda()
                ctx = model.encode(
                    x, (y - mean[:15]) / std[:15], text[task.name][None].cuda()
                )[0]
                a = torch.randn(
                    1,
                    8,
                    7,
                    generator=torch.Generator().manual_seed(seed * 1000 + steps),
                ).cuda()
                clean = torch.zeros_like(a[:, :2])
                for k in range(8):
                    a = a + model(ctx, clean, a, a.new_full((1,), k / 8))[1] / 8
                for action in (
                    (a[:, :2] * std[15:] + mean[15:]).clamp(-1, 1)[0].cpu().numpy()
                ):
                    prev = cur
                    obs = env.step(action)[0]
                    cur, p = snapshot(obs)
                    history.append(env.get_sim_state().copy())
                    steps += 1
                    success = bool(env.check_success())
                    if success:
                        break
            if success:
                assert r["seed"] == seed and r["task"] == task.name
                path = out / (suite + ".mp4")
                encode(env, history, path)
                item = dict(
                    **r,
                    recorded_steps=steps,
                    confirmed=True,
                    model_sha256=digest,
                    video_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
                print(item)
                return item
        raise RuntimeError(suite)
    finally:
        env.close()


def main():
    ck = checkpoint()
    digest = hashlib.sha256(ck.read_bytes()).hexdigest()
    log = RESULTS / ("eval-" + digest[:12]) / "episodes.jsonl"
    if not log.is_file():
        raise SystemExit("No matching episode log. Run python evaluate.py first.")
    if not shutil.which("ffmpeg"):
        raise SystemExit("Install FFmpeg with libx264 support to render videos.")
    require_gpu()
    setup_libero()
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    out = RESULTS / "policy-videos"
    out.mkdir(parents=True, exist_ok=True)
    state = torch.load(ck, map_location="cpu", weights_only=True)
    model = Dots()
    model.load_state_dict(state["model"])
    model.cuda().eval()
    mean, std = [v.cuda() for v in state["stats"]]
    text = dict(zip(state["tasks"], state["embeddings"]))
    results = []

    for suite, index in zip(SUITES, [3, 4, 3, 2]):
        item = record(suite, index, model, mean, std, text, rows, out, digest)
        results.append(item)
        (out / "manifest.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
