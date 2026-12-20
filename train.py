import json
import math
import os
import time

import torch

from jepa_dots.dataset import Data
from jepa_dots.model import Dots
from jepa_dots.utils import CKPT, RESULTS, require_gpu
from jepa_dots.utils import TRAIN as cfg


def losses(net, batch):
    x, p, e, a, valid = batch
    noise = torch.randn_like(a)
    t = torch.rand(len(x), 1, 1, device=x.device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ctx, z, target = net.encode(x, p, e)
        w, v = net(ctx, a[:, :2], noise.lerp(a, t), t)
    flow = ((v.float() - a + noise).square().mean(-1) * valid).sum() / valid.sum()
    world = (w.float() - target.float()).square().mean()
    reg = (
        net.regularize(torch.cat([z, target], 1))
        if net.training
        else flow.new_zeros(())
    )
    return torch.stack([flow, world, reg])


@torch.no_grad()
def check(net, batch):
    net.eval()
    x, p, e, a, _ = batch
    ctx, z, _ = net.encode(x[:4, :2], p[:4], e[:4])
    alt, z2, _ = net.encode(x[:4, :2], p[:4], -e[:4])
    torch.testing.assert_close(z, z2)
    t = torch.zeros(4, device="cuda")
    w, v = net(ctx, a[:4, :2], a[:4], t)
    w2, _ = net(alt, a[:4, :2], -a[:4], t + 1)
    torch.testing.assert_close(w, w2)
    noisy = a[:4].clone()
    noisy[:, 4:] *= -1
    _, v2 = net(ctx, -a[:4, :2], noisy, t)
    torch.testing.assert_close(v[:, :4], v2[:, :4])
    print("PASS world isolation, action causality and clean-action isolation")


def save(obj, name):
    torch.save(obj, CKPT / (name + ".tmp"))
    os.replace(CKPT / (name + ".tmp"), CKPT / name)


def main():
    require_gpu(training=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    epochs, batches, size, accum = (
        cfg[k]
        for k in ("epochs", "batches_per_epoch", "batch_size", "accumulation_steps")
    )
    if (
        min(epochs, batches, size, accum) < 1
        or batches % accum
        or cfg["warmup_epochs"] < 0
    ):
        raise ValueError(
            "Use positive counts, whole accumulation groups and nonnegative warmup."
        )
    warmup = min(cfg["warmup_epochs"], epochs) * batches // accum
    total = epochs * batches // accum
    torch.manual_seed(cfg["seed"])
    data = Data()
    net = Dots().cuda().to(memory_format=torch.channels_last)
    print("trainable", sum(p.numel() for p in net.parameters()))
    check(net, data.batch(data.val[:32]))
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
        fused=True,
    )
    meta = dict(
        training_config=cfg,
        stats=data.stats,
        tasks=data.names,
        language=data.text,
        embeddings=data.emb,
        validation=data.split,
    )
    best, start = float("inf"), 0
    path = CKPT / "last.pt"
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        assert state["validation"] == data.split and state["tasks"] == data.names
        if state.get("training_config", cfg) != cfg:
            raise SystemExit(
                "Training settings changed. Choose a new checkpoint directory in config.yaml."
            )
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        start, best = state["epoch"], state["best"]
    for epoch in range(start, epochs):
        net.train()
        start_time = time.monotonic()
        acc = torch.zeros(3, device="cuda")
        for j, i in enumerate(data.sample(batches * size).split(size), 1):
            step = batches * epoch + j
            u = (step - 1) // accum + 1
            lr = cfg["learning_rate"] * (
                u / warmup
                if u <= warmup
                else 0.5 * (1 + math.cos(math.pi * (u - warmup) / (total - warmup)))
            )
            opt.param_groups[0]["lr"] = lr
            l = losses(net, data.batch(i))
            (
                (
                    l[0]
                    + cfg["world_weight"] * l[1]
                    + cfg["regularization_weight"] * l[2]
                )
                / accum
            ).backward()
            acc += l.detach()
            if j % accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), cfg["gradient_clip"], error_if_nonfinite=True
                )
                opt.step()
                opt.zero_grad(set_to_none=True)
            if j % 50 == 0 or j == batches:
                flow, world, reg = (acc / j).tolist()
                print(
                    f"Epoch {epoch + 1}/{epochs} batch {j}/{batches} flow={flow:.5f} world={world:.5f} reg={reg:.4f} lr={lr:.2g}",
                    flush=True,
                )
        net.eval()
        with torch.no_grad(), torch.random.fork_rng(devices=[0]):
            torch.cuda.manual_seed(123)
            val = torch.stack(
                [losses(net, data.batch(i)) for i in data.val.split(size)]
            ).mean(0)
        score = val[0].item()
        assert math.isfinite(score)
        payload = dict(**meta, model=net.state_dict(), epoch=epoch + 1, val_loss=score)
        if score < best:
            best = score
            save(payload, "best.pt")
        save(
            dict(
                **payload,
                best=best,
                optimizer=opt.state_dict(),
                rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(),
            ),
            "last.pt",
        )
        metrics = dict(
            loss=flow,
            val_loss=score,
            val_world=val[1].item(),
            seconds=time.monotonic() - start_time,
        )
        print(f"Validation flow MSE {score:.6f} | best {best:.6f}", flush=True)
        with open(RESULTS / "history.jsonl", "a") as f:
            print(json.dumps(dict(epoch=epoch + 1, **metrics)), file=f)
    print("Best validation flow MSE", best)


if __name__ == "__main__":
    main()
