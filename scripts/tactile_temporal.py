"""Offline temporal ablation. No environment, action execution or policy updates."""

import argparse
import json
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import joint_reintegration as r

d = r.dyn
X = r.OUT.parent / "tactile-temporal-encoder-ablation-v1"
ROWS = d.ROWS
ARCH = "ABCDE"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def name(i):
    return d.NAMES[i][:-4]


def context(i):
    with np.load(r.old.OUT / "context" / d.NAMES[i]) as f:
        return [torch.from_numpy(f[k]).cuda() for k in ("real", "prior", "low")]


def tokens(enc, rgb, low):
    return torch.cat([enc.frame_tokens(x, u) for x, u in zip(rgb.split(64), low.split(64))])


def cache():
    _, w = r.locked()
    dst = X / "space"
    dst.mkdir(exist_ok=True, parents=True)
    with r.loop.gx.once.frozen_source() as (_, models, _, _):
        enc = models["encoder"]
        head = r.make_head(w, "B").requires_grad_(False)
        for i in sorted(range(len(ROWS)), key=lambda i: i not in d.LIDS):
            path = dst / (name(i) + ".npy")
            if path.exists():
                continue
            obs, ref, low = context(i)
            n = ROWS[i]["steps"]
            assert low.shape == (n, 21)
            with np.load(d.replay.paths(ROWS[i])[0]) as raw:
                assert np.flatnonzero(raw["reset"]).tolist() == [0] and len(raw["action"]) == n
            first, u = head.initialize(enc, obs[:1], ref[:1], low[:1])
            assert not head.initialize(enc, ref[:1], ref[:1], low[:1])[1].any()
            x = torch.stack([tokens(enc, rgb, low) for rgb in (obs, ref)], 1)
            assert x.shape == (n, 2, 397, 128) and torch.isfinite(x).all()
            z = (x[:, 0, :396] - x[:, 1, :396]).flatten(1)
            expected = d.feature(i, "current_J")
            err = np.max(abs((z - z[:1]).cpu().numpy() - expected))
            print(i, name(i), n, err, flush=True)
            assert err == 0
            np.savez(dst / d.NAMES[i], first=first.cpu().numpy()[0], u=u.cpu().numpy()[0], error=err)
            np.save(dst / "part", x.cpu().numpy())
            (dst / "part.npy").replace(path)


EPOCHS = 4
BS = 16
SEED = 71
TESTS = ("real", "repeat", "shuffle", "rgb0", "low0")
PAIRS = ("BA", "CA", "DA", "EA", "CB", "DB", "EB", "ED")


def manifest():
    assert len(ROWS) == 261 and sum(k["steps"] for k in ROWS) == 66007
    assert {int(k["seed"]): k["arm"] for k in ROWS if k["reason"] == "grasp_slip"} == d.replay.SLIPS
    for fold in d.FOLDS:
        assert [len(fold[k]) for k in ("train", "val", "test")] == [18, 6, 6]
        assert len(set(sum(fold.values(), []))) == 30
    for i, k in enumerate(ROWS):
        assert sum(k["seed"] in f["test"] for f in d.FOLDS) == 1
        assert k["arm"] != "L" or (k["reason"] == "success" and k["steps"] == 255)
    return dict(
        source=str(r.loop.SOURCE),
        sha256=d.SPEC["sha256"],
        prior=d.SPEC["prior"],
        first=r.loop.digest(r.cont.OUT / "locked.npz"),
        first_key="current_B_fixed",
        rows=ROWS,
        folds=d.FOLDS,
        fit="L only",
        history=30,
        times=d.TRAIN.tolist(),
        seed=SEED,
        epochs=EPOCHS,
        batch=BS,
        steps=[EPOCHS * ((len(d.ids(f, "train")) * 25 + BS - 1) // BS) for f in d.FOLDS],
        order="fold, ABCDE; per fold identical CPU randperm, include short last batch",
        architecture=[
            "A native length one",
            "B native global",
            "C shared causal k2 stride2 x5 with terminal FF384",
            "D two temporal causal",
            "E causal temporal then current spatial",
        ],
        init="Xavier uniform, zero bias, unit LN, lag N(0,.02), identical zero linear heads",
        optimizer="AdamW lr 0.0002 wd 0.001 clip 1 FP32",
        scale=r.old.SCALE.tolist(),
        loss="seed-balanced MSE, equivalent microns / training target RMS, input divided by training spatial delta RMS",
        selection="every 2 epochs, L full validation seed balanced mean 6-axis equivalent MAE, earlier tie; also final epoch",
        reference="archived OOF current D with common first",
        tests=TESTS,
        shuffle="numpy [71,index], prior RGB only",
        metrics="OOF separate sources, all & post-contact pre-insert dynamic CAD ADD, previous-action stages, |x| <=50/250/750/above, static adj_ADD<=1, slip n-30/15/5/1",
        contrasts=PAIRS,
        intervention="best validation model real minus repeat",
        bootstrap=[20261216, 20000],
    )


def lock():
    spec = json.dumps(manifest(), indent=2)
    file = X / "manifest.json"
    if not file.exists():
        file.write_text(spec)
    assert file.read_text() == spec


class Causal(nn.Module):
    """Self-attention on the time axis of each site, never across episodes."""

    def __init__(self):
        super().__init__()
        self.pre = nn.LayerNorm(128)
        self.qkv = nn.Linear(128, 384)
        self.proj = nn.Linear(128, 128)
        self.ff = ff(256)

    def forward(self, x, valid, last=False):
        b, t, s, c = x.shape
        q, k, v = self.qkv(self.pre(x)).view(b, t, s, 3, 4, 32).permute(3, 0, 2, 4, 1, 5).unbind(0)
        if last:
            q = q[:, :, :, -1:]
            x = x[:, -1:]
            mask = valid
        else:
            mask = valid[:, None, :] & torch.ones(t, t, dtype=torch.bool, device=x.device).tril()
        # Rows with no legal keys are padded. They cannot be keys in the next layer.
        mask = mask.view(b, 1, 1, -1, t)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(y.permute(0, 3, 1, 2, 4).reshape(b, -1, s, c))
        return x + self.ff(x)


def ff(width):
    return nn.Sequential(nn.LayerNorm(128), nn.Linear(128, width), nn.SiLU(), nn.Linear(width, 128))


class Temporal(nn.Module):
    def __init__(self, key):
        super().__init__()
        from pose_while_inserting.first_frame_pose import Config, ReadMemory

        self.key = key
        if key != "C":
            self.lag = nn.Embedding(30, 128)
        if key in "AB":
            self.temporal = nn.ModuleList(ReadMemory(Config(), self_attention=False) for _ in range(2))
        elif key == "C":
            self.conv = nn.ModuleList(nn.Conv1d(128, 128, 2, stride=2) for _ in range(5))
            self.norm = nn.ModuleList(nn.LayerNorm(128) for _ in self.conv)
            self.ff = ff(384)
        else:
            self.time = Causal()
            self.last = Causal() if key == "D" else ReadMemory(Config(), self_attention=False)
        self.out = nn.LayerNorm(128)
        self.head = nn.Linear(50688, 6, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
        nn.init.zeros_(self.head.weight)

    def forward(self, x, valid):
        from pose_while_inserting.first_frame_pose import Encoder

        b, t, s, c = x.shape
        if self.key == "A":
            x, valid, t = x[:, -1:], valid[:, -1:], 1
        lag = torch.arange(t - 1, -1, -1, device=x.device)
        if self.key in "AB":
            pad = None if t == 1 else (~valid).repeat_interleave(s, 1)
            return Encoder.history_memory(self, x, lag, pad)[0]
        if self.key == "C":
            # Endpoint-aligned strided causal temporal convolutions, receptive field 32.
            x = F.pad(x.masked_fill(~valid[:, :, None, None], 0), (0, 0, 0, 0, 32 - t, 0))
            valid = F.pad(valid, (32 - t, 0))
            for layer, norm in zip(self.conv, self.norm):
                u = norm(x).masked_fill(~valid[:, :, None, None], 0)
                u = layer(u.permute(0, 2, 3, 1).reshape(b * s, c, -1))
                valid = valid[:, 1::2]
                x = x[:, 1::2] + F.silu(u.view(b, s, c, -1).permute(0, 3, 1, 2))
                x = x.masked_fill(~valid[:, :, None, None], 0)
            x = x[:, 0]
            return self.out(x + self.ff(x))
        x = self.time(x + self.lag(lag)[None, :, None, :], valid)
        if self.key == "D":
            return self.out(self.last(x, valid, True)[:, 0])
        x = x[:, -1]
        return self.out(self.last(x, x))

    def pair(self, x, valid):
        b, t = x.shape[:2]
        pair = x.transpose(1, 2).reshape(2 * b, t, 397, 128)
        return self(pair, valid.repeat_interleave(2, 0)).view(b, 2, 397, 128)

    def read(self, z, anchor, scale):
        return self.head(((z - anchor)[:, :396] / scale).flatten(1))


def window(key, t):
    ix = t[:, None] - torch.arange(0 if key == "A" else 29, -1, -1, device=t.device)
    return ix.clamp_min(0), ix >= 0


def delta(x):
    return x[:, 0] - x[:, 1]


def tensor(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


def predict(net, space, ids, t, scale):
    ix, valid = window(net.key, t)
    anchor = delta(net.pair(space[ids, :1], valid[:, -1:]))
    z = delta(net.pair(space[ids[:, None], ix], valid))
    return net.read(z, anchor, scale)


@torch.no_grad()
def validate(net, space, y, ids, scale, unit):
    net.eval()
    values = []
    for i in ids:
        # Frame 0 is the anchor itself.
        prediction = torch.cat(
            [
                predict(net, space, torch.full_like(t, i), t, scale)
                for t in torch.arange(1, 255, device="cuda").split(BS)
            ]
        )
        values.append((prediction * unit - y[i, 1:]).abs().sum() / 1530)
    weights = r.old.balanced([ROWS[d.LIDS[i]] for i in ids])
    return float(weights @ torch.stack(values).cpu().numpy())


def train_one(f, key, space, y):
    dst = X / f"{f}{key}"
    if (dst / "done.json").exists():
        return
    dst.mkdir(exist_ok=True)
    train, val = [[d.LIDS.index(i) for i in d.ids(d.FOLDS[f], k)] for k in ("train", "val")]
    counts = len(train) * 25
    ids = torch.tensor(train, device="cuda").repeat_interleave(25)
    ts = torch.tensor(d.TRAIN, device="cuda").repeat(len(train))
    wt = tensor(r.old.balanced([ROWS[d.LIDS[i]] for i in train]) * len(train)).repeat_interleave(25)
    target = y[ids, ts]
    unit = (target.square().mean(1) @ wt / counts).sqrt()
    z = delta(space[ids, ts])[:, :396] - delta(space[ids, 0])[:, :396]
    scale = (z.square().mean((1, 2)) @ wt / counts).sqrt()
    del z
    torch.manual_seed(SEED)
    net = Temporal(key).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=0.001)
    order = torch.Generator().manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    best = float("inf")
    start = time.perf_counter()
    curves = []
    for epoch in range(1, EPOCHS + 1):
        net.train()
        loss_sum = tensor(0.0)
        for ix in torch.randperm(counts, generator=order).cuda().split(BS):
            opt.zero_grad(set_to_none=True)
            p = predict(net, space, ids[ix], ts[ix], scale)
            loss = ((p - target[ix] / unit).square().mean(1) * wt[ix]).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            loss_sum += loss.detach() * len(ix)
        score = None
        if not epoch % 2:
            score = validate(net, space, y, val, scale, unit)
            ck = dict(
                key=key,
                fold=f,
                epoch=epoch,
                state=net.state_dict(),
                unit=float(unit),
                scale=float(scale),
                score=score,
            )
            if score < best:
                best = score
                torch.save(ck, dst / "best.pt")
            if epoch == EPOCHS:
                torch.save(ck, dst / "final.pt")
        curves.append(
            dict(
                epoch=epoch,
                mse=float(loss_sum / counts),
                validation=score,
                seconds=time.perf_counter() - start,
                peak=torch.cuda.max_memory_allocated(),
                params=sum(p.numel() for p in net.parameters()),
            )
        )
        print(f, key, curves[-1], flush=True)
        (dst / "epochs.json").write_text(json.dumps(curves, indent=2))
    assert int(opt.state[net.head.weight]["step"]) == manifest()["steps"][f]
    (dst / "done.json").write_text(json.dumps(curves))


def train():
    lock()
    space = torch.empty(len(d.LIDS), 255, 2, 397, 128, device="cuda")
    for j, i in enumerate(d.LIDS):
        space[j].copy_(torch.from_numpy(np.load(X / "space" / (name(i) + ".npy"))))
    y = tensor(np.stack([d.truth(i)[:, :6] for i in d.LIDS]) * r.old.SCALE)
    for f in range(5):
        for key in ARCH:
            train_one(f, key, space, y)
    print("LOCKED", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("cache", "train"))
    stage = parser.parse_args().stage
    r.old.kit(cache if stage == "cache" else train)
