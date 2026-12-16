"""points.py - object point clouds from KITTI_5k (Car / Pedestrian / Cyclist), first-pass check (S).

    python p1/points.py --prep                     # CPU, once: data/kitti_objpts.npz
    python p1/points.py --model pointnet           # pointnet | pointnet2 | pointmae
Objects: LiDAR points inside each labelled 3D box (>= 32 points), 512 points sampled, centred and scaled to the
unit sphere. Split = KITTI_5k ImageSets train / val. Classification, 3 classes; chance = majority-class rate.
  pointnet    PointNet (Qi et al. 2017a): shared MLP + max-pool, no T-Net
  pointnet2   PointNet++ SSG (Qi et al. 2017b): 2 set-abstraction levels (FPS + ball query) + global level
  pointmae    Point-MAE (Pang et al. 2022): FPS / kNN patches, 60 % masked, transformer encoder-decoder,
              Chamfer loss; eval = linear probe on the encoder features, chance = same probe on the random init
Pass: loss decreased and test accuracy (probe for pointmae) above chance.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, Run, device, linear_probe, loss_decreased, seed_all  # noqa: E402

K5 = Path(__import__("os").environ.get("P1_K5", "<data_root>/Physical_AI/datasets/KITTI_5k"))
CLS = ["Car", "Pedestrian", "Cyclist"]
NP = 512


def calib(p):
    d = {}
    for l in Path(p).read_text().splitlines():
        if ":" in l:
            k, v = l.split(":", 1)
            d[k] = np.array([float(x) for x in v.split()])
    r0 = np.eye(4)
    r0[:3, :3] = d["R0_rect"].reshape(3, 3)
    tr = np.eye(4)
    tr[:3] = d["Tr_velo_to_cam"].reshape(3, 4)
    return np.linalg.inv(r0 @ tr)                                    # rect camera -> velodyne


def prep():
    rng = np.random.default_rng(777)
    out = {}
    for split in ("train", "val"):
        X, Y = [], []
        for fid in (K5 / "ImageSets" / f"{split}.txt").read_text().split():
            pts = np.fromfile(K5 / "training/velodyne" / f"{fid}.bin", np.float32).reshape(-1, 4)[:, :3]
            c2v = calib(K5 / "training/calib" / f"{fid}.txt")
            for l in (K5 / "training/label_2" / f"{fid}.txt").read_text().splitlines():
                f = l.split()
                if f[0] not in CLS:
                    continue
                h, w, ln, x, y, z, ry = map(float, f[8:15])
                ctr = (c2v @ np.array([x, y - h / 2, z, 1.0]))[:3]      # box centre in velodyne
                yaw = -ry - np.pi / 2
                q = pts - ctr
                c, s = np.cos(-yaw), np.sin(-yaw)
                lx, ly = c * q[:, 0] - s * q[:, 1], s * q[:, 0] + c * q[:, 1]
                m = (np.abs(lx) < ln / 2) & (np.abs(ly) < w / 2) & (np.abs(q[:, 2]) < h / 2)
                o = np.stack([lx, ly, q[:, 2]], 1)[m]
                if len(o) < 32:
                    continue
                o = o[rng.choice(len(o), NP, replace=len(o) < NP)]
                o = o / max(np.linalg.norm(o, axis=1).max(), 1e-6)
                X.append(o.astype(np.float32))
                Y.append(CLS.index(f[0]))
        out[f"x_{split}"], out[f"y_{split}"] = np.stack(X), np.array(Y)
        print(split, len(Y), "objects", np.bincount(Y, minlength=3))
    DATA.mkdir(exist_ok=True)
    np.savez_compressed(DATA / "kitti_objpts.npz", **out)
    print("PREP_OBJPTS: OK")


def fps(x, n):                                                       # x [B, N, 3] -> indices [B, n]
    b, N, _ = x.shape
    idx = torch.zeros(b, n, dtype=torch.long, device=x.device)
    dist = torch.full((b, N), 1e10, device=x.device)
    far = torch.zeros(b, dtype=torch.long, device=x.device)
    ar = torch.arange(b, device=x.device)
    for i in range(n):
        idx[:, i] = far
        d = ((x - x[ar, far][:, None]) ** 2).sum(-1)
        dist = torch.minimum(dist, d)
        far = dist.argmax(1)
    return idx


def group(x, centers, k):                                            # kNN groups -> [B, n, k, 3] (relative)
    d = torch.cdist(centers, x)
    nn_idx = d.topk(k, largest=False).indices
    g = torch.gather(x[:, None].expand(-1, centers.shape[1], -1, -1), 2, nn_idx[..., None].expand(-1, -1, -1, 3))
    return g - centers[:, :, None]


def mlp(dims):
    layers = []
    for i in range(len(dims) - 1):
        layers += [nn.Linear(dims[i], dims[i + 1]), nn.LayerNorm(dims[i + 1]), nn.ReLU()]
    return nn.Sequential(*layers)


class PointNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = mlp([3, 64, 128, 1024])
        self.head = nn.Sequential(nn.Linear(1024, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 3))

    def forward(self, x):
        return self.head(self.f(x).max(1).values)


class PointNet2(nn.Module):
    def __init__(self):
        super().__init__()
        self.sa1, self.sa2 = mlp([3, 64, 128]), mlp([3 + 128, 128, 256])
        self.sa3 = mlp([3 + 256, 512, 1024])
        self.head = nn.Sequential(nn.Linear(1024, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 3))

    def forward(self, x):
        c1 = torch.gather(x, 1, fps(x, 128)[..., None].expand(-1, -1, 3))
        f1 = self.sa1(group(x, c1, 32)).max(2).values                  # [B, 128, 128]
        c2i = fps(c1, 32)
        c2 = torch.gather(c1, 1, c2i[..., None].expand(-1, -1, 3))
        d = torch.cdist(c2, c1).topk(16, largest=False).indices
        g = torch.gather(torch.cat([c1, f1], -1)[:, None].expand(-1, 32, -1, -1), 2,
                         d[..., None].expand(-1, -1, -1, 3 + 128))
        g = torch.cat([g[..., :3] - c2[:, :, None], g[..., 3:]], -1)
        f2 = self.sa2(g).max(2).values                                  # [B, 32, 256]
        f3 = self.sa3(torch.cat([c2, f2], -1)).max(1).values
        return self.head(f3)


class PointMAE(nn.Module):
    def __init__(self, d=256, groups=32, k=16):
        super().__init__()
        self.g, self.k = groups, k
        self.tok = mlp([3, 128, d])
        self.pos = nn.Sequential(nn.Linear(3, 128), nn.GELU(), nn.Linear(128, d))
        layer = lambda: nn.TransformerEncoderLayer(d, 4, 4 * d, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer(), 4)
        self.dec = nn.TransformerEncoder(layer(), 2)
        self.mask_tok = nn.Parameter(torch.zeros(d))
        self.out = nn.Linear(d, 3 * k)

    def patches(self, x):
        c = torch.gather(x, 1, fps(x, self.g)[..., None].expand(-1, -1, 3))
        return c, group(x, c, self.k)

    def loss(self, x, ratio=0.6):
        c, p = self.patches(x)
        b = x.shape[0]
        t = self.tok(p).max(2).values
        keep = torch.rand(b, self.g, device=x.device).argsort(1)
        nv = int(self.g * (1 - ratio))
        vis, msk = keep[:, :nv], keep[:, nv:]
        take = lambda a, i: torch.gather(a, 1, i[..., None].expand(-1, -1, a.shape[-1]))
        h = self.enc(take(t, vis) + self.pos(take(c, vis)))
        full = torch.cat([h, self.mask_tok.expand(b, self.g - nv, -1) + self.pos(take(c, msk))], 1)
        pred = self.out(self.dec(full)[:, nv:]).view(b, -1, self.k, 3)
        tgt = torch.gather(p, 1, msk[..., None, None].expand(-1, -1, self.k, 3))
        d = torch.cdist(pred.flatten(0, 1), tgt.flatten(0, 1))
        return d.min(1).values.mean() + d.min(2).values.mean()

    @torch.no_grad()
    def feats(self, x):
        out = []
        for i in range(0, len(x), 256):
            c, p = self.patches(x[i:i + 256])
            out.append(self.enc(self.tok(p).max(2).values + self.pos(c)).mean(1))
        return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--model", choices=["pointnet", "pointnet2", "pointmae"])
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--max-min", type=float, default=90)
    a = ap.parse_args()
    if a.prep:
        return prep()
    seed_all()
    dev = device()
    z = np.load(DATA / "kitti_objpts.npz")
    xtr, ytr = torch.from_numpy(z["x_train"]).to(dev), torch.from_numpy(z["y_train"]).to(dev)
    xte, yte = torch.from_numpy(z["x_val"]).to(dev), torch.from_numpy(z["y_val"]).to(dev)
    majority = float(torch.bincount(yte, minlength=3).max() / len(yte))
    run = Run(f"pts_{a.model}", "POINT", "S-train", a.max_min)
    net = {"pointnet": PointNet, "pointnet2": PointNet2, "pointmae": PointMAE}[a.model]().to(dev)
    if a.model == "pointmae":
        chance = linear_probe(net.feats(xtr), ytr, net.feats(xte), yte, n_cls=3)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.05)
    w = 1.0 / torch.bincount(ytr, minlength=3).float()[ytr]           # class-balanced sampling (cars dominate)
    for step in range(1, a.steps + 1):
        j = torch.multinomial(w, 64, replacement=True)
        x = xtr[j]
        th = torch.rand(len(x), device=dev) * 2 * np.pi                 # rotation about z (augmentation)
        R = torch.stack([torch.stack([th.cos(), -th.sin(), torch.zeros_like(th)], -1),
                         torch.stack([th.sin(), th.cos(), torch.zeros_like(th)], -1),
                         torch.tensor([0., 0., 1.], device=dev).expand(len(x), 3)], 1)
        x = x @ R.transpose(1, 2)
        loss = net.loss(x) if a.model == "pointmae" else F.cross_entropy(net(x), ytr[j])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 25 == 0:
            run.log(step, loss=loss.item())
        if run.out_of_time():
            break
    net.eval()
    if a.model == "pointmae":
        acc = linear_probe(net.feats(xtr), ytr, net.feats(xte), yte, n_cls=3)
        ref, note = chance, f"chance = probe on the random-init encoder; majority class {majority:.3f}"
    else:
        with torch.no_grad():
            acc = sum((net(xte[i:i + 512]).argmax(1) == yte[i:i + 512]).sum().item()
                      for i in range(0, len(xte), 512)) / len(xte)
        ref, note = majority, "chance = majority-class rate of the val split"
    conv = loss_decreased(run)
    ok = conv and acc > ref
    run.finish("pass" if ok else "fail", "converged, above chance" if ok else ("loss did not decrease" if not conv
                                                                          else "not above chance"),
               "val accuracy", acc, ref, f"{note}; train {len(xtr)} / val {len(xte)} objects; steps {step}")


if __name__ == "__main__":
    main()
