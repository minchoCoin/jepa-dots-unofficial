import hashlib
import json

import h5py
import numpy as np
import torch
from torch.nn.functional import normalize

from .utils import DATA

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@torch.no_grad()
def language(text):
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    enc = AutoModel.from_pretrained(MODEL).eval()
    tokens = tok(text, padding=True, truncation=True, return_tensors="pt")
    mask = tokens.attention_mask.unsqueeze(-1)
    x = enc(**tokens).last_hidden_state
    print("MiniLM", enc.config._commit_hash, sum(p.numel() for p in enc.parameters()))
    return normalize((x * mask).sum(1) / mask.sum(1), dim=1)


class Data:
    """Keep uint8 observations in host RAM. Sample whole windows without disk copies."""

    def __init__(self):
        files = sorted(DATA.glob("libero_*/*.hdf5"))
        if len(files) != 40:
            raise SystemExit(
                "Expected 40 HDF5 files. Run python download_data.py first."
            )
        self.names = [f.stem.removesuffix("_demo") for f in files]
        self.split = {}
        train, val = [], []
        text = []
        size = 0
        for file in files:
            with h5py.File(file) as f:
                size += sum(len(d["actions"]) for d in f["data"].values())
        self.x = torch.empty(size, 2, 128, 128, 3, dtype=torch.uint8)
        state = np.empty((size, 22), np.float32)
        end = torch.empty(size, dtype=torch.long)
        task = torch.empty_like(end)
        idx = 0
        for i, file in enumerate(files):
            with h5py.File(file) as f:
                data = f["data"]
                text.append(
                    json.loads(data.attrs["problem_info"])["language_instruction"]
                )
                names = sorted(
                    data,
                    key=lambda k: hashlib.sha256(
                        f"42/{file.stem}/{k}".encode()
                    ).digest(),
                )
                self.split[file.stem] = names[:5]
                tt, vv = [], []
                for j, k in enumerate(names):
                    d = data[k]
                    o = d["obs"]
                    n = len(d["actions"])
                    target = slice(idx, idx + n)
                    for v, c in enumerate(("agentview_rgb", "eye_in_hand_rgb")):
                        self.x[target, v].copy_(torch.from_numpy(o[c][:]))
                    state[target] = np.concatenate(
                        [
                            o["joint_states"][:],
                            o["gripper_states"][:],
                            o["ee_pos"][:],
                            o["ee_ori"][:],
                            d["actions"][:],
                        ],
                        1,
                    )
                    end[target] = idx + n
                    task[target] = i
                    (vv if j < 5 else tt).extend(range(idx + 1, idx + n - 2))
                    idx += n
                train.append(torch.tensor(tt))
                val.append(torch.tensor(vv)[torch.randperm(len(vv))[:24]])
            print(f"Cached {i + 1}/40 tasks", flush=True)
        self.text = text
        self.emb = language(text)
        self.val = torch.cat(val)
        self.train = torch.cat(train)
        self.start = torch.tensor([0] + [len(t) for t in train]).cumsum(0)
        raw = torch.from_numpy(state)
        std, mean = torch.std_mean(raw[self.train], dim=0, correction=0)
        self.stats = (mean, std.clamp_min(1e-6))
        self.y = (raw - mean) / self.stats[1]
        self.end, self.task = end, task
        print("windows", len(self.train), len(self.val), "frames", size)
        assert len(self.val) == 960 and torch.isfinite(self.y).all()

    def sample(self, count):
        t = torch.randint(40, (count,))
        offset = (torch.rand(len(t)) * (self.start[t + 1] - self.start[t])).long()
        return self.train[self.start[t] + offset]

    def batch(self, i):
        j = i[:, None] + torch.arange(8)
        valid = j < self.end[i, None]
        a = self.y[j.masked_fill(~valid, 0), 15:] * valid[:, :, None]
        x = self.x[i[:, None] + torch.tensor([-1, 0, 2])]
        return tuple(
            v.cuda() for v in (x, self.y[i, :15], self.emb[self.task[i]], a, valid)
        )
