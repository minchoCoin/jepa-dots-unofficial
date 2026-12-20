"""LIBERO closed-loop evaluation with batched policy inference."""

import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from jepa_dots.utils import RESULTS, SUITES, checkpoint, require_gpu, setup_libero


def worker(conn):
    import torch
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.transform_utils import quat2axisangle

    def snapshot(o):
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

    while True:
        spec = conn.recv()
        if spec is None:
            break
        suite, index, jobs = spec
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
                Path(get_libero_path("bddl_files"))
                / task.problem_folder
                / task.bddl_file
            ),
            camera_heights=128,
            camera_widths=128,
        )
        try:
            for episode in jobs:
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
                while steps < 600 and not success:
                    cur, p = snapshot(obs)
                    conn.send(
                        ("query", task.name, seed, steps, np.stack([prev, cur]), p)
                    )
                    for action in conn.recv():
                        prev = cur
                        obs = env.step(action)[0]
                        cur, p = snapshot(obs)
                        steps += 1
                        success = bool(env.check_success())
                        if success:
                            break
                conn.send(
                    (
                        "result",
                        dict(
                            suite=suite,
                            index=index,
                            task=task.name,
                            episode=episode,
                            stream=stream,
                            init=init,
                            seed=seed,
                            steps=steps,
                            success=success,
                        ),
                    )
                )
        finally:
            env.close()
        conn.send(("done",))


def main():
    from multiprocessing.connection import wait

    import torch

    from jepa_dots.model import Dots

    ck = checkpoint()
    require_gpu()
    setup_libero()
    digest = hashlib.sha256(ck.read_bytes()).hexdigest()
    out = RESULTS / ("eval-" + digest[:12])
    out.mkdir(parents=True, exist_ok=True)
    print("Checkpoint", digest)
    state = torch.load(ck, map_location="cpu", weights_only=True)
    model = Dots()
    model.load_state_dict(state["model"])
    model.cuda().eval()
    mean, std = [v.cuda() for v in state["stats"]]
    text = dict(zip(state["tasks"], state["embeddings"]))
    print("epoch", state["epoch"], "validation", state["val_loss"])
    path = out / "episodes.jsonl"
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            rows[r["suite"], r["index"], r["episode"]] = r
    wins = sum(r["success"] for r in rows.values())
    print(f"Completed {len(rows)}/4000 episodes", flush=True)
    ctx = mp.get_context("spawn")
    pool = []
    try:
        for _ in range(10):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=worker, args=(child,))
            proc.start()
            child.close()
            pool.append((parent, proc))
        with path.open("a", buffering=1) as f, torch.inference_mode():
            for suite in SUITES:
                for index in range(10):
                    active = []
                    for rank, (conn, _) in enumerate(pool):
                        jobs = [
                            i
                            for i in range(rank, 100, 10)
                            if (suite, index, i) not in rows
                        ]
                        if jobs:
                            conn.send((suite, index, jobs))
                            active.append(conn)
                    while active:
                        batch = []
                        ready = wait(active, timeout=180)
                        if not ready:
                            raise TimeoutError("no simulator response in 180 seconds")
                        others = [c for c in active if c not in ready]
                        if others:
                            ready += wait(others, timeout=0.004)
                        for conn in ready:
                            msg = conn.recv()
                            if msg[0] == "done":
                                active.remove(conn)
                            elif msg[0] == "result":
                                r = msg[1]
                                print(json.dumps(r), file=f)
                                rows[suite, index, r["episode"]] = r
                                wins += r["success"]
                                if len(rows) % 10 == 0:
                                    print(
                                        f"{len(rows)}/4000 | success {wins / len(rows):.2%}",
                                        flush=True,
                                    )
                            else:
                                batch.append((conn, *msg[1:]))
                        if not batch:
                            continue
                        x = torch.from_numpy(np.stack([q[4] for q in batch])).cuda()
                        p = torch.from_numpy(np.stack([q[5] for q in batch])).cuda()
                        e = torch.stack([text[q[1]] for q in batch]).cuda()
                        ctx_tokens, _, _ = model.encode(
                            x, (p - mean[:15]) / std[:15], e
                        )
                        a = torch.stack(
                            [
                                torch.randn(
                                    8,
                                    7,
                                    generator=torch.Generator().manual_seed(
                                        seed * 1000 + steps
                                    ),
                                )
                                for _, _, seed, steps, _, _ in batch
                            ]
                        ).cuda()
                        clean = torch.zeros_like(a[:, :2])
                        for k in range(8):
                            t = a.new_full((len(a),), k / 8)
                            a = a + model(ctx_tokens, clean, a, t)[1] / 8
                        actions = (
                            (a[:, :2] * std[15:] + mean[15:]).clamp(-1, 1).cpu().numpy()
                        )
                        if not np.isfinite(actions).all():
                            raise ValueError("nonfinite actions")
                        for q, act in zip(batch, actions):
                            q[0].send(act)
                    print(
                        suite,
                        index,
                        sum(rows[suite, index, i]["success"] for i in range(100)),
                        "/100",
                    )
        assert len(rows) == 4000
        summary = dict(
            sha256=digest,
            epoch=state["epoch"],
            success=wins / 4000,
            wins=wins,
            episodes=len(rows),
            suites={
                s: sum(r["success"] for r in rows.values() if r["suite"] == s) / 1000
                for s in SUITES
            },
        )
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(summary)
    finally:
        for conn, proc in pool:
            if proc.is_alive():
                try:
                    conn.send(None)
                except OSError:
                    pass
        for conn, proc in pool:
            proc.join(2)
            if proc.is_alive():
                proc.terminate()
            conn.close()


if __name__ == "__main__":
    main()
