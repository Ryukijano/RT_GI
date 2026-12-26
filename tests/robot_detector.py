"""Task-7 robot detector experiment.

Stages are resumable:
  python tests/robot_detector.py --generate-train
  python tests/robot_detector.py --generate-test
  python tests/robot_detector.py --train
  python tests/robot_detector.py            # all stages

Design choices where the handoff is underspecified (fixed before results):
- 512 train episodes (fleet seeds 7001,7002), 256 validation episodes (7501), 512 test episodes (9501,9502).
- Detector seeds 0,1,2 are CNN initialisation/training seeds on the same rendered episodes. The fixed training budget is 8 epochs (the initial 2-epoch pilot left weighted BCE near the random-value scale).
- camera() is copied from corner_go_no_go.py; exposure k is per robot image and frame, k=.18/mean(D+I).
- t<4/t<12 difference channels are zero rather than changing the architecture.
- "5% false alarms" is episode-level over validation episodes that cannot become positive; per-frame false-alarm rate is reported as a diagnostic. Episode level is the natural unit because the reported detection metric is also episode-level.
- In positive episodes any alarm before first direct visibility counts as warned; warning time uses the earliest alarm.
"""

import sys, os, json, time, gc, argparse, hashlib
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
import numpy as np
import torch, torch.nn as nn
from rtgi import gpu, fleet as F, fleet_arms as A

gpu.device(interop=True)  # required before FleetGPU when FleetMemory is constructed
from rtgi.memory_arm import FleetMemory

W, RES, TEP, FPS = 256, (128, 96), 64, 15
TRAIN_SEEDS = [7001, 7002]
VAL_SEED = 7501
TEST_SEEDS = [9501, 9502]
DET_SEEDS = [0, 1, 2]
DATA = R / "outputs/robot_data"
METHODS = ["direct", "pt1", "sharc", "memory"]


def camera(x, k, rng):
    """Auto-exposed 8-bit robot camera, copied from tests/corner_go_no_go.py and vectorised in k."""
    e = np.clip(x * k, 0, 1) * 9000
    e = rng.poisson(e) + rng.normal(0, 3, e.shape)
    v = np.clip(e / 9000, 0, 1)
    return np.round(255 * np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)) / 255


def memory_config():
    calib = json.load(open(R / "outputs/reset_calib.json"))
    forget = json.load(open(R / "outputs/reset_forget.json"))["forget"]
    paths = calib["budgets"]["12"]["memory"]["params"]["paths"]
    return paths, forget


def make_arm(method, fg):
    if method == "direct":
        return A.FleetPT(fg, dict(render=dict(mode=2, spp=8, max_bounce=48, rr_start=5)))
    if method == "pt1":
        return A.FleetPT(fg, dict(render=dict(mode=0, spp=1, max_bounce=48, rr_start=5)))
    if method == "sharc":
        return A.FleetSharc(
            fg,
            dict(
                render=dict(spp=1, max_bounce=48, rr_start=5),
                sharc=dict(mode=1, bounces=48, voxel=0.3, tile=1, accum_frames=30, stale_frames=32, jitter=0.0),
            ),
        )
    if method == "memory":
        paths, forget = memory_config()
        return FleetMemory(
            fg,
            dict(
                render=dict(spp=1, max_bounce=48, rr_start=5),
                memory=dict(
                    model=R / "outputs/model_memory_0.pt",
                    paths=paths,
                    forget=forget,
                    memory=True,
                    shader_phi=True,
                    fused=True,
                ),
            ),
        )
    if method == "pt256":
        return A.FleetPT(fg, dict(render=dict(mode=0, spp=256, max_bounce=48, rr_start=5)))
    raise ValueError(method)


def config_fingerprint(method):
    """Hash every renderer/camera/label convention that affects a cached episode file."""
    cfg = dict(
        task7_version=1,
        method=method,
        res=RES,
        T=TEP,
        camera="per-image-per-frame autoexposure; copy of corner_go_no_go camera",
        label_version=1,
    )
    if method == "direct":
        cfg["render"] = dict(mode=2, spp=8, max_bounce=48, rr_start=5)
    elif method == "pt1":
        cfg["render"] = dict(mode=0, spp=1, max_bounce=48, rr_start=5)
    elif method == "pt256":
        cfg["render"] = dict(mode=0, spp=256, max_bounce=48, rr_start=5)
    elif method == "sharc":
        cfg["render"] = dict(mode=1, spp=1, max_bounce=48, rr_start=5)
        cfg["sharc"] = {
            **A.FLEET_SHARC,
            **dict(mode=1, bounces=48, voxel=0.3, tile=1, accum_frames=30, stale_frames=32, jitter=0.0),
        }
    elif method == "memory":
        paths, forget = memory_config()
        mp = R / "outputs/model_memory_0.pt"
        cfg["render"] = dict(mode=1, spp=1, max_bounce=48, rr_start=5)
        cfg["memory"] = dict(
            paths=paths,
            forget=forget,
            model="model_memory_0.pt",
            model_mtime=mp.stat().st_mtime,
            fused=True,
            shader_phi=True,
            seed=100,
        )
    blob = json.dumps(cfg, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16], json.dumps(cfg, sort_keys=True)


def render_episodes(method, fleet_seed):
    """Render one fleet and store post-camera uint8 images plus direct-visibility bits."""
    DATA.mkdir(exist_ok=True)
    out = DATA / f"{method}_{fleet_seed}.npz"
    fp, cfgjson = config_fingerprint(method)
    if out.exists():
        z = np.load(out)
        oldfp = str(z["config_hash"]) if "config_hash" in z.files else "missing"
        z.close()
        if oldfp != fp:
            raise RuntimeError(
                f"{out} exists with config hash {oldfp}, expected {fp}; move it aside before rerendering"
            )
        print(f"reusing cached {method} fleet {fleet_seed}", flush=True)
        return out
    print(f"render {method} fleet {fleet_seed}", flush=True)
    fg = F.FleetGPU(W, RES).load(F.Fleet(W, TEP, fleet_seed))
    arm = make_arm(method, fg)
    x = np.empty((W, TEP, RES[1], RES[0], 3), np.uint8)
    vis = np.empty((W, TEP), bool)
    rng = np.random.default_rng(50_000 + fleet_seed)  # same camera stream for paired training methods

    def cb(i, t, arm):
        D, I = arm.image()
        total = D + I
        k = 0.18 / np.maximum(total.mean(axis=(1, 2, 3), keepdims=True), 1e-6)
        x[:, t] = np.round(camera(total, k, rng) * 255).astype(np.uint8)
        vis[:, t] = arm.seen_np() > 0

    A.run(arm, range(TEP), on_frame=cb)
    fleet_kind = fg.f.kind.astype(np.uint8)
    np.savez(
        out,
        x=x,
        vis=vis,
        kind=fleet_kind,
        fleet_seed=np.array(fleet_seed),
        method=np.array(method),
        config_hash=np.array(fp),
        config=np.array(cfgjson),
    )
    del arm, x
    gc.collect()
    return out


def generate_train():
    for seed in TRAIN_SEEDS + [VAL_SEED]:
        for method in METHODS:
            render_episodes(method, seed)


def generate_test():
    for seed in TEST_SEEDS:
        render_episodes("pt256", seed)


def labels_from_visibility(vis, kind):
    """Valid frame labels from per-frame direct visibility.

    kind 0 is approaching. Frames after the person is visible are invalid. Positive means the
    person is not visible yet but becomes visible within 30 frames. Approach episodes whose person
    never appears have unknown labels after frame 33 and are invalid there.
    """
    Wn, T = vis.shape
    tt = np.arange(T)[None, :]
    first = np.full(Wn, 10_000, dtype=np.int16)
    for w in range(Wn):
        ids = np.flatnonzero(vis[w])
        if len(ids):
            first[w] = ids[0]
    already = np.logical_or.accumulate(vis, axis=1)
    finite = first < 10_000
    approach = kind == 0
    y = approach[:, None] & finite[:, None] & (first[:, None] - tt <= 30) & (first[:, None] > tt)
    valid = ~already
    unknown_late = approach[:, None] & (~finite)[:, None] & (tt > 33)
    valid &= ~unknown_late
    return y, valid, first


class EpisodeData:
    def __init__(self, path, device=True):
        z = np.load(path)
        arr = z["x"]
        self.x = torch.as_tensor(arr, device="cuda" if device else "cpu")
        self.vis = z["vis"].copy()
        self.kind = z["kind"].copy()
        self.y, self.valid, self.first_vis = labels_from_visibility(self.vis, self.kind)
        self.fleet_seed = int(z["fleet_seed"])
        self.method = str(z["method"])
        z.close()


def feature_batch(x, wi, ti):
    """Current frame plus camera-image differences to frames 4 and 12 before; zero for missing lags."""
    cur = x[wi, ti].float().permute(0, 3, 1, 2) / 255.0
    t4 = torch.clamp(ti - 4, min=0)
    t12 = torch.clamp(ti - 12, min=0)
    d4 = cur - x[wi, t4].float().permute(0, 3, 1, 2) / 255.0
    d12 = cur - x[wi, t12].float().permute(0, 3, 1, 2) / 255.0
    d4 = d4 * (ti >= 4).float().view(-1, 1, 1, 1)
    d12 = d12 * (ti >= 12).float().view(-1, 1, 1, 1)
    return torch.cat([cur, d4, d12], 1)


class TinyCNN(nn.Module):
    """About 110k parameters (<200k), one architecture for every renderer."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(9, 32, 5, 2, 2),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, 2, 1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, 2, 1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)[:, 0]


class SplitData:
    """Frame-sample index over one or more rendered fleets. Episodes never overlap splits."""

    def __init__(self, paths):
        self.sets = [EpisodeData(p) for p in paths]
        fi, wi, ti, yy = [], [], [], []
        for j, s in enumerate(self.sets):
            w, t = np.nonzero(s.valid)
            fi.append(np.full(len(w), j, np.int16))
            wi.append(w.astype(np.int16))
            ti.append(t.astype(np.int16))
            yy.append(s.y[w, t].astype(np.float32))
        self.fi_np = np.concatenate(fi).astype(np.int32)
        self.wi_np = np.concatenate(wi).astype(np.int32)
        self.ti_np = np.concatenate(ti).astype(np.int32)
        self.yy_np = np.concatenate(yy).astype(np.float32)
        self.fi = torch.as_tensor(self.fi_np, device="cuda").long()
        self.wi = torch.as_tensor(self.wi_np, device="cuda").long()
        self.ti = torch.as_tensor(self.ti_np, device="cuda").long()
        self.yy = torch.as_tensor(self.yy_np, device="cuda").float()

    def batch(self, ids):
        out = []
        for j in range(len(self.sets)):
            m = self.fi[ids] == j
            if m.any():
                out.append((j, ids[m]))
        xs, ys, sample_ids = [], [], []
        for j, ii in out:
            xs.append(feature_batch(self.sets[j].x, self.wi[ii], self.ti[ii]))
            ys.append(self.yy[ii])
            sample_ids.append(ii)
        return torch.cat(xs), torch.cat(ys), torch.cat(sample_ids)

    @torch.no_grad()
    def scores(self, model, batch=256):
        model.eval()
        out = torch.empty(len(self.fi), device="cuda")
        for a in range(0, len(self.fi), batch):
            ids = torch.arange(a, min(a + batch, len(self.fi)), device="cuda")
            x, _, ii = self.batch(ids)
            out[ii] = model(x)
        return out


def train_one(method, det_seed, epochs=8, batch_size=64):
    """Train one detector with one fixed architecture and budget."""
    ckpt = R / f"outputs/robot_model_{method}_{det_seed}.pt"
    scorefile = R / f"outputs/robot_scores_{method}_{det_seed}.npz"
    if ckpt.exists() and scorefile.exists():
        old = torch.load(ckpt, map_location="cpu", weights_only=True)
        for k, v in dict(method=method, det_seed=det_seed, epochs=epochs, batch_size=batch_size).items():
            if old.get(k) != v:
                raise RuntimeError(f"stale detector checkpoint {ckpt}: {k}={old.get(k)!r}, expected {v!r}")
        return ckpt, scorefile
    print(f"train detector {method} seed {det_seed}", flush=True)
    torch.manual_seed(det_seed)
    np.random.seed(det_seed)
    torch.backends.cudnn.deterministic = True
    train = SplitData([DATA / f"{method}_{s}.npz" for s in TRAIN_SEEDS])
    val = SplitData([DATA / f"{method}_{VAL_SEED}.npz"])
    model = TinyCNN().cuda()
    npar = sum(p.numel() for p in model.parameters())
    if npar >= 200_000:
        raise RuntimeError(f"detector has {npar} parameters")
    pos, neg = float(train.yy.sum()), float(len(train.yy) - train.yy.sum())
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(max(neg / max(pos, 1.0), 1.0), device="cuda"))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    n = len(train.fi)
    t0 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(n, device="cuda")
        tot = cnt = 0.0
        model.train()
        for a in range(0, n, batch_size):
            ids = perm[a : a + batch_size]
            if len(ids) < 2:
                continue  # BatchNorm cannot update from a one-sample tail batch
            x, y, _ = train.batch(ids)
            loss = lossf(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(y)
            cnt += len(y)
        print(f"  epoch {ep}: loss {tot / max(cnt, 1):.5f}", flush=True)
    val_scores = val.scores(model)
    torch.save(
        dict(
            sd=model.state_dict(),
            params=npar,
            method=method,
            det_seed=det_seed,
            epochs=epochs,
            batch_size=batch_size,
            train_seconds=time.time() - t0,
        ),
        ckpt,
    )
    np.savez(
        scorefile,
        val_scores=val_scores.cpu().numpy(),
        val_fi=val.fi.cpu().numpy(),
        val_wi=val.wi.cpu().numpy(),
        val_ti=val.ti.cpu().numpy(),
        val_y=val.yy.cpu().numpy(),
        train_seconds=np.array(time.time() - t0),
        params=np.array(npar),
    )
    del train, val, model
    gc.collect()
    torch.cuda.empty_cache()
    return ckpt, scorefile


def load_model(method, det_seed):
    ck = torch.load(R / f"outputs/robot_model_{method}_{det_seed}.pt", weights_only=True)
    model = TinyCNN().cuda()
    model.load_state_dict(ck["sd"])
    model.eval()
    return model


def episode_max_scores(scores, samples, negative=True):
    """Maximum score in each negative or positive episode. samples is a SplitData and scores align with its frame samples."""
    scores_np = scores.detach().cpu().numpy() if torch.is_tensor(scores) else np.asarray(scores)
    rows = {}
    for idx in range(len(samples.fi)):
        fi = int(samples.fi_np[idx])
        w = int(samples.wi_np[idx])
        t = int(samples.ti_np[idx])
        label = bool(samples.yy_np[idx] > 0.5)
        s = samples.sets[fi]
        first = int(s.first_vis[w])
        positive_episode = bool(s.kind[w] == 0 and first < 10_000)
        if negative and positive_episode:
            continue
        if not negative and not positive_episode:
            continue
        key = (fi, w)
        rows[key] = max(rows.get(key, -1e30), float(scores_np[idx]))
    return rows


def select_threshold(val, val_scores):
    """Episode-level 5% false-alarm threshold on validation episodes that cannot become positive.

    An episode false alarm means any frame in a negative episode crosses the threshold. This is the
    same event unit as the reported "share of episodes warned" metric. With only about 130 validation
    negative episodes the 5% point is necessarily quantized: floor(5% of n) episodes may cross.
    Per-frame label-0 false-alarm rate is returned as a diagnostic, not used for calibration.
    """
    scores_np = val_scores.detach().cpu().numpy() if torch.is_tensor(val_scores) else np.asarray(val_scores)
    negmax = np.array(sorted(episode_max_scores(val_scores, val, negative=True).values()), dtype=np.float32)
    nneg = len(negmax)
    neg_frames = scores_np[val.yy_np == 0].astype(np.float32)
    if nneg == 0:
        return float("inf"), 0.0, len(neg_frames), 0.0, 0
    allowed = int(np.floor(0.05 * nneg))
    if allowed == 0:
        thr = float(np.nextafter(negmax.max(), np.inf))
    else:
        boundary = negmax[nneg - 1 - allowed]
        thr = float(np.nextafter(boundary, np.inf))
    ep_fpr = float((negmax >= thr).mean())
    frame_fpr = float((neg_frames >= thr).mean()) if len(neg_frames) else float("nan")
    return thr, frame_fpr, len(neg_frames), ep_fpr, nneg


def eval_episodes(test, scores, thr):
    """Episode-level warning metrics on path-traced test data."""
    scores_np = scores.detach().cpu().numpy() if torch.is_tensor(scores) else np.asarray(scores)
    per = {}
    for idx in range(len(test.fi)):
        fi = int(test.fi_np[idx])
        w = int(test.wi_np[idx])
        t = int(test.ti_np[idx])
        label = bool(test.yy_np[idx] > 0.5)
        s = test.sets[fi]
        first = int(s.first_vis[w])
        positive_episode = bool(s.kind[w] == 0 and first < 10_000)
        key = (fi, w, positive_episode, first)
        per.setdefault(key, []).append((t, label, float(scores_np[idx])))
    warn_times, npos, warned = [], 0, 0
    nneg, false_alarm = 0, 0
    for (fi, w, ispos, first), rows in per.items():
        hits = [t for t, label, sc in rows if sc >= thr]
        if ispos:
            npos += 1
            # Any alarm before direct visibility counts as a warning; its warning time is
            # measured from the earliest alarm, so very early alarms are penalised in the time metric.
            if hits:
                warned += 1
                warn_times.append((first - min(hits)) / FPS)
        else:
            nneg += 1
            false_alarm += bool(hits)
    return dict(
        positive_episodes=npos,
        warned_episodes=warned,
        share_warned=warned / max(npos, 1),
        warning_seconds=warn_times,
        mean_warning_seconds=float(np.mean(warn_times)) if warn_times else np.nan,
        median_warning_seconds=float(np.median(warn_times)) if warn_times else np.nan,
        negative_episodes=nneg,
        false_alarm_episodes=false_alarm,
        episode_false_alarm_rate=false_alarm / max(nneg, 1),
    )


def evaluate_method(method, det_seed):
    print(f"evaluate detector {method} seed {det_seed}", flush=True)
    val = SplitData([DATA / f"{method}_{VAL_SEED}.npz"])
    ckpt = torch.load(R / f"outputs/robot_model_{method}_{det_seed}.pt", weights_only=True)
    model = load_model(method, det_seed)
    val_scores = val.scores(model)
    thr, val_fpr, val_neg_frames, val_ep_fpr, val_negs = select_threshold(val, val_scores)
    rows = []
    test = SplitData([DATA / f"pt256_{s}.npz" for s in TEST_SEEDS])
    test_scores = test.scores(model)
    met = eval_episodes(test, test_scores, thr)
    met.update(
        method=method,
        det_seed=det_seed,
        threshold=thr,
        val_frame_false_alarm_rate=val_fpr,
        val_negative_frames=val_neg_frames,
        val_episode_false_alarm_rate=val_ep_fpr,
        val_negative_episodes=val_negs,
        train_epochs=ckpt.get("epochs"),
        train_seconds=ckpt.get("train_seconds"),
    )
    del val, test, model
    gc.collect()
    torch.cuda.empty_cache()
    return met


def evaluate_all():
    return [evaluate_method(method, seed) for method in METHODS for seed in DET_SEEDS]


def write_results(rows):
    import csv

    fields = [
        "method",
        "det_seed",
        "threshold",
        "positive_episodes",
        "warned_episodes",
        "share_warned",
        "mean_warning_seconds",
        "median_warning_seconds",
        "negative_episodes",
        "false_alarm_episodes",
        "episode_false_alarm_rate",
        "val_frame_false_alarm_rate",
        "val_negative_frames",
        "val_episode_false_alarm_rate",
        "val_negative_episodes",
        "train_epochs",
        "train_seconds",
    ]
    with open(R / "outputs/robot_detector.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for r in rows:
            q = dict(r)
            q.pop("warning_seconds", None)
            w.writerow({k: q.get(k, "") for k in fields})
    with open(R / "outputs/robot_detector.json", "w") as f:
        json.dump(rows, f, indent=2)
    # Task-7 check is stated plainly rather than hidden in the CSV: if direct-only is not
    # clearly worse, bounced light did not matter for this detector in this simulator.
    by_method = {}
    for r in rows:
        by_method.setdefault(r["method"], []).append(r)
    if "direct" in by_method:
        direct_share = float(np.mean([r["share_warned"] for r in by_method["direct"]]))
        others = {m: float(np.mean([r["share_warned"] for r in rs])) for m, rs in by_method.items() if m != "direct"}
        print("direct-only share warned", direct_share, "other-method means", others, flush=True)
        if others and direct_share >= max(others.values()) - 0.02:
            print(
                "TASK7_CHECK_NOTE: direct-only nearly matches the others; bounced light did not matter here.",
                flush=True,
            )
    print(json.dumps(rows, indent=2), flush=True)


def train_all(epochs=8):
    for method in METHODS:
        for seed in DET_SEEDS:
            train_one(method, seed, epochs=epochs)
    write_results(evaluate_all())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render-one", nargs=2, metavar=("METHOD", "SEED"), help=argparse.SUPPRESS)
    ap.add_argument("--generate-train", action="store_true")
    ap.add_argument("--generate-test", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--evaluate", action="store_true", help="evaluate existing detector checkpoints without retraining")
    ap.add_argument("--epochs", type=int, default=8, help="fixed detector training budget for every renderer")
    args = ap.parse_args()
    if args.render_one:
        render_episodes(args.render_one[0], int(args.render_one[1]))
        return
    any_stage = args.generate_train or args.generate_test or args.train or args.evaluate
    if args.generate_train or not any_stage:
        generate_train()
    if args.generate_test or not any_stage:
        generate_test()
    if args.train or not any_stage:
        train_all(epochs=args.epochs)
    elif args.evaluate:
        write_results(evaluate_all())


if __name__ == "__main__":
    main()
