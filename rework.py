import os, sys, subprocess, importlib

def E(name, default):
    return type(default)(os.environ.get("RDD_" + name, default))

ROOT = E("ROOT", "/kaggle/input/datasets/aliabdelmenam/rdd-2022/RDD_SPLIT")
WORK = E("WORK", "/kaggle/working")
XML_DIR = E("XML_DIR", "/kaggle/input/datasets/toriotmd/xml-annotation")
SEEDS = [int(s) for s in E("SEEDS", "42,43,44").split(",")]
DET_MIN = E("DET_MIN", 25.0)                 
SMOKE = E("SMOKE", 0) == 1                   
FAKE_DET = E("FAKE_DET", 0) == 1            
RUN_XML, RUN_BASE, RUN_DET = True, True, True

def _pip(pkg):
    try:
        importlib.import_module(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
_pip("tabulate")
if RUN_DET and not FAKE_DET:
    _pip("ultralytics")

import gc, glob, re, json, time, random, math, shutil, warnings
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision
warnings.filterwarnings("ignore")

T0 = time.time()
OUT = Path(WORK) / "RDD_checks"
TAB, RUNS, CKPT, CACHE = OUT / "tables", OUT / "runs", OUT / "checkpoints", Path(WORK) / "rdd_cache"
for d in (TAB, RUNS, CKPT, CACHE):
    d.mkdir(parents=True, exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = torch.cuda.is_available()
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)
CLS = ["Longitudinal crack", "Transverse crack", "Alligator crack", "Other corruption", "Pothole"]
SHORT = ["LC", "TC", "AC", "OC", "PH"]
CROP, PAD, BLOCK = 112, 0.15, 100
EPOCHS, BS, LR_BB, LR_NEW = 5, 64, 2e-4, 5e-4
N_BOOT = 100 if SMOKE else 2000

def log(*a):
    print(f"[{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)

def table(df, name):
    df.to_csv(TAB / f"{name}.csv", index=False, float_format="%.4f")
    log(f"table {name}\n" + df.to_string(index=False))


def read_labels(path):
    out = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 5 and 0 <= int(float(p[0])) < 5:
                out.append([int(float(p[0])), *map(float, p[1:5])])
    return np.array(out, np.float64).reshape(-1, 5)

def scan():
    paths = [(f, lp) for f in ("train", "val", "test") for lp in sorted(glob.glob(f"{ROOT}/{f}/labels/*.txt"))]
    log(f"reading {len(paths)} label files ...")
    have = {f: set(os.listdir(f"{ROOT}/{f}/images")) for f in ("train", "val", "test")}
    def one(item):
        folder, lp = item
        stem = Path(lp).stem
        img = f"{ROOT}/{folder}/images/{stem}.jpg"
        b = read_labels(lp)
        if len(b) and f"{stem}.jpg" in have[folder]:
            return dict(id=stem, domain=re.sub(r"_\d+$", "", stem), split=folder, img=img, boxes=b)
    with ThreadPoolExecutor(64) as ex:
        recs = [r for r in ex.map(one, paths) if r is not None]
    if not recs:
        raise RuntimeError(f"No data under {ROOT}")
    return recs

def block_key(stem):
    m = re.search(r"_(\d+)$", stem)
    return (re.sub(r"_\d+$", "", stem), int(m.group(1)) // BLOCK if m else stem)

def grouped_split(recs):
    rng = np.random.default_rng(42)
    groups = defaultdict(list)
    for k, r in enumerate(recs):
        groups[block_key(r["id"])].append(k)
    for d in sorted({r["domain"] for r in recs}):
        keys = sorted([g for g in groups if g[0] == d], key=str)
        rng.shuffle(keys)
        total, done = sum(len(groups[g]) for g in keys), 0
        for g in keys:
            mid = (done + len(groups[g]) / 2) / total
            sp = "train" if mid < 0.70 else ("val" if mid < 0.85 else "test")
            for k in groups[g]:
                recs[k]["split"] = sp
            done += len(groups[g])
    return recs

def crop_one(img, xc, yc, w, h):
    W, H = img.size
    x0, y0 = int(round(max(0, (xc - w / 2 - PAD * w) * W))), int(round(max(0, (yc - h / 2 - PAD * h) * H)))
    x1, y1 = int(round(min(W, (xc + w / 2 + PAD * w) * W))), int(round(min(H, (yc + h / 2 + PAD * h) * H)))
    if x1 <= x0 or y1 <= y0:
        x0, y0, x1, y1 = 0, 0, min(32, W), min(32, H)
    return np.asarray(img.crop((x0, y0, x1, y1)).resize((CROP, CROP), Image.BILINEAR), np.uint8).transpose(2, 0, 1)

class Data:
    def __init__(self, recs, tag, names):
        self.tag, self.names, self.K = tag, names, len(names)
        self.ids = np.array([r["id"] for r in recs]); self.split = np.array([r["split"] for r in recs])
        self.boxes = [r["boxes"] for r in recs]; self.conf = [r.get("conf") for r in recs]
        self.n = np.array([len(b) for b in self.boxes]); self.ptr = np.concatenate([[0], np.cumsum(self.n)])
        allb = np.concatenate(self.boxes)
        self.node_img = np.repeat(np.arange(len(recs)), self.n)
        self.y = allb[:, 0].astype(np.int64)
        self.geo = np.c_[allb[:, 1:5], allb[:, 3] * allb[:, 4]].astype(np.float32)
        crops = np.empty((len(allb), 3, CROP, CROP), np.uint8)
        self.W, self.H = np.zeros(len(recs), int), np.zeros(len(recs), int)
        def work(k):
            img = Image.open(recs[k]["img"]).convert("RGB")
            self.W[k], self.H[k] = img.size
            for j, b in enumerate(self.boxes[k]):
                crops[self.ptr[k] + j] = crop_one(img, *b[1:5])
        log(f"cropping {len(allb)} boxes from {len(recs)} images ...")
        with ThreadPoolExecutor(32) as ex:
            list(ex.map(work, range(len(recs))))
        t = torch.from_numpy(crops)
        on_gpu = AMP and t.numel() < 0.6 * torch.cuda.mem_get_info()[0]
        self.crops = t.to(DEV) if on_gpu else t
        self.geo_t = torch.from_numpy(self.geo).to(DEV)
        self.y_t = torch.from_numpy(self.y).to(DEV)
        self.nodes = [np.arange(self.ptr[k], self.ptr[k + 1]) for k in range(len(recs))]
        self.idx = {s: np.where(self.split == s)[0] for s in ("train", "val", "test")}
        self.graphs = {}


def pair_iou(b):
    x1, y1, x2, y2 = b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
    iw = np.clip(np.minimum.outer(x2, x2) - np.maximum.outer(x1, x1), 0, None)
    ih = np.clip(np.minimum.outer(y2, y2) - np.maximum.outer(y1, y1), 0, None)
    area = b[:, 2] * b[:, 3]
    return iw * ih / (area[:, None] + area[None, :] - iw * ih + 1e-9)

def build_graph(b, W, H, use_edges):
    n = len(b)
    dx = b[None, :, 0] - b[:, None, 0]; dy = b[None, :, 1] - b[:, None, 1]
    d = np.sqrt(dx ** 2 + dy ** 2)
    m = ((d < 0.6) | (n <= 8)) if use_edges else np.zeros((n, n), bool)
    np.fill_diagonal(m, False)
    i, j = np.nonzero(m)
    ang = np.arctan2(dy * H, dx * W)
    ea = np.stack([d[i, j], np.sin(ang[i, j]), np.cos(ang[i, j]), pair_iou(b)[i, j]], 1).astype(np.float32)
    return np.stack([i, j]).astype(np.int64), ea

class GATv2Conv(nn.Module):
    """GATv2 layer with edge features (same maths and parameter shapes as torch_geometric's GATv2Conv;
    self-loops get zero edge features, i.e. fill_value=0)."""
    def __init__(self, din, out, heads=1, concat=True, edge_dim=4, dropout=0.0):
        super().__init__()
        self.heads, self.out, self.concat, self.p = heads, out, concat, dropout
        self.lin_l = nn.Linear(din, heads * out)              # source node
        self.lin_r = nn.Linear(din, heads * out)              # target node
        self.lin_edge = nn.Linear(edge_dim, heads * out, bias=False)
        self.att = nn.Parameter(torch.empty(1, heads, out))
        self.bias = nn.Parameter(torch.zeros(heads * out if concat else out))
        for w in (self.lin_l.weight, self.lin_r.weight, self.lin_edge.weight, self.att):
            a = math.sqrt(6.0 / (w.size(-2) + w.size(-1)))    # Glorot uniform
            nn.init.uniform_(w, -a, a)
        nn.init.zeros_(self.lin_l.bias); nn.init.zeros_(self.lin_r.bias)

    def forward(self, x, ei, ea):
        n, H, C = x.size(0), self.heads, self.out
        loop = torch.arange(n, device=ei.device)
        src, dst = torch.cat([ei[0], loop]), torch.cat([ei[1], loop])
        ea = torch.cat([ea, ea.new_zeros(n, ea.size(1))])
        xl = self.lin_l(x).view(n, H, C); xr = self.lin_r(x).view(n, H, C)
        m = xl[src]
        h = F.leaky_relu(m + xr[dst] + self.lin_edge(ea).view(-1, H, C), 0.2)
        score = (h.float() * self.att.float()).sum(-1)        # [edges, heads]
        idx = dst[:, None].expand_as(score)
        top = score.new_full((n, H), float("-inf")).scatter_reduce(0, idx, score, "amax", include_self=True)
        e = (score - top[dst]).exp()
        alpha = e / (score.new_zeros(n, H).index_add(0, dst, e)[dst] + 1e-16)
        alpha = F.dropout(alpha, self.p, self.training)
        out = score.new_zeros(n, H, C).index_add(0, dst, m.float() * alpha[..., None])
        out = out.reshape(n, H * C) if self.concat else out.mean(1)
        return out + self.bias

def make_backbone(name):
    w = None if SMOKE else "IMAGENET1K_V1"
    m = getattr(torchvision.models, name)(weights=w)
    if name == "efficientnet_b0":
        m.classifier = nn.Identity(); return m, 1280
    d = m.fc.in_features; m.fc = nn.Identity()
    return m, d

def mlp(h, K):
    return nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Dropout(0.3), nn.Linear(h, K))

class Proposed(nn.Module):
    """ResNet-18 (layers 3-4 trained) + geometry, base classifier + GATv2 correction."""
    def __init__(self, K, h=128):
        super().__init__()
        self.backbone, fdim = make_backbone("resnet18")
        for n, p in self.backbone.named_parameters():
            p.requires_grad = ("layer3" in n) or ("layer4" in n)
        d = fdim + 16
        self.geo_proj = nn.Linear(5, 16); self.proj = nn.Linear(d, h); self.base = mlp(h, K)
        self.g1 = GATv2Conv(d, h, heads=4, dropout=0.3)
        self.g2 = GATv2Conv(4 * h, h, heads=1, concat=False, dropout=0.3)
        self.delta = mlp(h, K)
        nn.init.zeros_(self.delta[-1].weight); nn.init.zeros_(self.delta[-1].bias)

    def train(self, mode=True):
        super().train(mode)
        if mode:
            b = self.backbone
            for m in (b.conv1, b.bn1, b.layer1, b.layer2):
                m.eval()
        return self

    def forward(self, x, geo, ei, ea):
        z = torch.cat([self.backbone(x), F.relu(self.geo_proj(geo))], 1)
        m = F.elu(self.g2(F.elu(self.g1(z, ei, ea)), ei, ea))
        base = self.base(F.elu(self.proj(z)))
        return base + self.delta(m), base

class Plain(nn.Module):
    """Off-the-shelf classifier: image only, no geometry, no graph."""
    def __init__(self, K, name):
        super().__init__()
        self.backbone, d = make_backbone(name)
        self.fc = nn.Linear(d, K)

    def forward(self, x, geo, ei, ea):
        out = self.fc(self.backbone(x))
        return out, None

class Focal(nn.Module):
    def __init__(self, counts):
        super().__init__()
        a = 1 / np.maximum(np.asarray(counts, float), 1)
        self.register_buffer("alpha", torch.tensor(a / a.sum() * len(a), dtype=torch.float32))

    def forward(self, logits, y):
        ce = F.cross_entropy(logits.float(), y, reduction="none")
        return (self.alpha[y] * (1 - torch.exp(-ce)) ** 2 * ce).mean()

def augment(x):
    B = len(x)
    x = torch.where((torch.rand(B, device=x.device) < 0.5).view(B, 1, 1, 1), x.flip(3), x)
    r = lambda: 0.8 + 0.4 * torch.rand(B, 1, 1, 1, device=x.device)
    gray = lambda v: 0.299 * v[:, :1] + 0.587 * v[:, 1:2] + 0.114 * v[:, 2:]
    x = (x * r()).clamp(0, 1)
    mu = gray(x).mean((1, 2, 3), keepdim=True)
    x = ((x - mu) * r() + mu).clamp(0, 1)
    g = gray(x)
    return ((x - g) * r() + g).clamp(0, 1)

def batch(D, imgs, use_edges, train):
    nid = np.concatenate([D.nodes[k] for k in imgs])
    off = np.concatenate([[0], np.cumsum(D.n[imgs])[:-1]])
    gs = []
    for k in imgs:
        if (k, use_edges) not in D.graphs:
            D.graphs[k, use_edges] = build_graph(D.geo[D.nodes[k], :4], D.W[k], D.H[k], use_edges)
        gs.append(D.graphs[k, use_edges])
    ei = torch.from_numpy(np.concatenate([g[0] + o for g, o in zip(gs, off)], 1)).to(DEV)
    ea = torch.from_numpy(np.concatenate([g[1] for g in gs])).to(DEV)
    t = torch.from_numpy(nid)
    x = D.crops[t.to(D.crops.device)].to(DEV).float().div_(255)
    x = ((augment(x) if train else x) - MEAN) / STD
    t = t.to(DEV)
    return x, D.geo_t[t], D.y_t[t], ei, ea, nid

@torch.no_grad()
def predict(model, D, imgs, use_edges):
    model.eval()
    P, N = [], []
    for s in range(0, len(imgs), 128):
        x, geo, _, ei, ea, nid = batch(D, imgs[s:s + 128], use_edges, False)
        with torch.autocast("cuda", enabled=AMP):
            out = model(x, geo, ei, ea)[0]
        P.append(F.softmax(out.float(), 1).cpu().numpy()); N.append(nid)
    return np.concatenate(P), np.concatenate(N)

def metrics(cm):
    cm = np.asarray(cm, float)
    tp = np.diagonal(cm, axis1=-2, axis2=-1); sup, pr = cm.sum(-1), cm.sum(-2)
    P = np.divide(tp, pr, out=np.zeros_like(tp), where=pr > 0)
    R = np.divide(tp, sup, out=np.zeros_like(tp), where=sup > 0)
    f = np.divide(2 * P * R, P + R, out=np.zeros_like(tp), where=P + R > 0)
    pres = sup > 0; k = np.maximum(pres.sum(-1), 1)
    return dict(acc=tp.sum(-1) / np.maximum(sup.sum(-1), 1), macro_f1=(f * pres).sum(-1) / k,
                macro_p=(P * pres).sum(-1) / k, macro_r=(R * pres).sum(-1) / k, f1=f)

def cm_of(y, p, K):
    return np.bincount(y * K + p, minlength=K * K).reshape(K, K)

def train(D, name, seed):
    """One model x one seed. Best epoch on validation macro-F1; test used once. Finished runs are reused."""
    p = RUNS / f"{D.tag}_{len(D.y)}__{name}__s{seed}"
    if Path(f"{p}.npz").exists():
        z = np.load(f"{p}.npz")
        return dict(probs=z["probs"], nodes=z["nodes"], params=int(z["params"]), seed=seed)
    t = time.time()
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    plain = name.startswith("plain_")
    use_edges = name == "graph"
    model = (Plain(D.K, name[6:]) if plain else Proposed(D.K)).to(DEV)
    tr, va, te = D.idx["train"], D.idx["val"], D.idx["test"]
    loss_fn = None if plain else Focal(np.bincount(D.y[np.concatenate([D.nodes[k] for k in tr])], minlength=D.K)).to(DEV)
    bbp = [q for n, q in model.named_parameters() if n.startswith("backbone") and q.requires_grad]
    new = [q for n, q in model.named_parameters() if not n.startswith("backbone")]
    opt = torch.optim.AdamW([dict(params=new, lr=LR_NEW), dict(params=bbp, lr=LR_BB)], weight_decay=1e-4)
    steps = math.ceil(len(tr) / BS)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [LR_NEW, LR_BB], total_steps=EPOCHS * steps, pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    rng = np.random.default_rng(seed)
    best, state = -1, None
    for ep in range(1, EPOCHS + 1):
        model.train(); perm = rng.permutation(tr)
        for s in range(0, len(perm), BS):
            x, geo, y, ei, ea, _ = batch(D, perm[s:s + BS], use_edges, True)
            if len(y) < 2:
                sch.step(); continue
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=AMP):
                out, base = model(x, geo, ei, ea)
                loss = F.cross_entropy(out, y) if plain else loss_fn(out, y) + 0.5 * loss_fn(base, y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
        vp, vn = predict(model, D, va, use_edges)
        vf = float(metrics(cm_of(D.y[vn], vp.argmax(1), D.K))["macro_f1"])
        if vf > best:
            best = vf
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    probs, nodes = predict(model, D, te, use_edges)
    params = sum(q.numel() for q in model.parameters())
    np.savez_compressed(f"{p}.npz", probs=probs.astype(np.float32), nodes=nodes, params=params)
    m = metrics(cm_of(D.y[nodes], probs.argmax(1), D.K))
    log(f"{D.tag}:{name} s{seed} | val {best:.4f} | test F1 {float(m['macro_f1']):.4f} | {time.time() - t:.0f}s")
    del model, opt
    torch.cuda.empty_cache()
    return dict(probs=probs, nodes=nodes, params=params, seed=seed)


def find_xml():
    return {f[:-4]: os.path.join(d, f) for d, _, files in os.walk(XML_DIR) for f in files if f.endswith(".xml")}

def check_xml(recs, xml):
    part = [r for r in recs if (r["boxes"][:, 0] == 3).any()]
    def one(r):
        with Image.open(r["img"]) as im:
            W, H = im.size
        objs = []
        if r["id"] in xml:
            for o in ET.parse(xml[r["id"]]).getroot().iter("object"):
                objs.append((o.find("name").text.strip(),
                             [float(o.find("bndbox").find(t).text) for t in ("xmin", "ymin", "xmax", "ymax")]))
        out = []
        for c, xc, yc, w, h in r["boxes"]:
            if int(c) != 3:
                continue
            a = ((xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H)
            best, lab = 0.5, "no_match" if r["id"] in xml else "no_xml"
            for name, b in objs:
                inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
                v = inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)
                if v > best:
                    best, lab = v, name
            out.append((r["domain"], lab))
        return out
    with ThreadPoolExecutor(32) as ex:
        found = Counter(x for res in ex.map(one, part) for x in res)
    total = sum(found.values())
    table(pd.DataFrame([dict(domain=d, original_code=c, instances=n, pct=100 * n / total)
                        for (d, c), n in sorted(found.items())]), "T1_other_codes_by_domain")
    codes = Counter()
    for (_, c), n in found.items():
        codes[c] += n
    table(pd.DataFrame([dict(original_code=c, instances=n, pct=100 * n / total) for c, n in codes.most_common()]),
          "T1_other_codes_total")
    bad = 100 * (codes["no_match"] + codes["no_xml"]) / total
    log(f"'other' boxes matched to an XML code: {100 - bad:.1f}%" + ("  <-- CHECK before reporting" if bad > 5 else ""))


def image_cms(D, run):
    imgs = D.idx["test"]; pos = {k: i for i, k in enumerate(imgs)}
    nodes = run["nodes"]
    c = np.zeros((len(imgs), D.K, D.K), np.float32)
    np.add.at(c, (np.array([pos[k] for k in D.node_img[nodes]]), D.y[nodes], run["probs"].argmax(1)), 1)
    return c

def two_level(A, B):
    """Paired bootstrap over test images and training seeds."""
    rng = np.random.default_rng(0); n, S = len(A[0]), len(A)
    W = rng.multinomial(n, np.full(n, 1 / n), N_BOOT).astype(np.float32)
    f = lambda c: metrics((W @ c.reshape(n, -1)).reshape(N_BOOT, *c.shape[1:]))["macro_f1"]
    diff = np.stack([f(a) - f(b) for a, b in zip(A, B)])
    d = diff[rng.integers(0, S, (N_BOOT, S)), np.arange(N_BOOT)[:, None]].mean(1)
    per = [float(metrics(a.sum(0))["macro_f1"] - metrics(b.sum(0))["macro_f1"]) for a, b in zip(A, B)]
    return dict(delta=np.mean(per), ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5),
                p=min(1.0, (2 * min((d <= 0).sum(), (d >= 0).sum()) + 2) / (N_BOOT + 1)),
                seeds_favouring_proposed=sum(v > 0 for v in per), seeds=S)

def check_baselines(D):
    n_img, n_inst = len(D.idx["test"]), int(D.n[D.idx["test"]].sum())
    log(f"test split: {n_img} images, {n_inst} instances (core run: 4007 and 9591)")
    models = [("graph", "Proposed (ResNet-18 + graph)"), ("plain_efficientnet_b0", "EfficientNet-B0"),
              ("plain_resnet50", "ResNet-50")]
    runs, rows = {}, []
    for key, label in models:
        runs[key] = [train(D, key, s) for s in SEEDS]
        ms = [metrics(cm_of(D.y[r["nodes"]], r["probs"].argmax(1), D.K)) for r in runs[key]]
        row = dict(model=label, seeds=len(ms), params_M=runs[key][0]["params"] / 1e6)
        for k in ("acc", "macro_p", "macro_r", "macro_f1"):
            row[k] = np.mean([float(m[k]) for m in ms])
        row["macro_f1_sd"] = np.std([float(m["macro_f1"]) for m in ms], ddof=1) if len(ms) > 1 else 0.0
        row.update({f"F1_{SHORT[c]}": np.mean([m["f1"][c] for m in ms]) for c in range(5)})
        rows.append(row)
    table(pd.DataFrame(rows), "T2_baselines")
    tests = []
    for key, label in models[1:]:
        tests.append(dict(comparison=f"Proposed - {label}",
                          **two_level([image_cms(D, r) for r in runs["graph"]], [image_cms(D, r) for r in runs[key]])))
    t = pd.DataFrame(tests)
    order = np.argsort(t.p.values); adj = np.zeros(len(t)); m = 0
    for r, i in enumerate(order):                                  
        m = max(m, (len(t) - r) * t.p.values[i]); adj[i] = min(1, m)
    t["p_holm"] = adj
    table(t, "T2_baseline_tests")

def iou_xywh(a, b):
    a1, a2 = a[:, None, :2] - a[:, None, 2:] / 2, a[:, None, :2] + a[:, None, 2:] / 2
    b1, b2 = b[None, :, :2] - b[None, :, 2:] / 2, b[None, :, :2] + b[None, :, 2:] / 2
    inter = np.clip(np.minimum(a2, b2) - np.maximum(a1, b1), 0, None).prod(-1)
    return inter / (a[:, None, 2:].prod(-1) + b[None, :, 2:].prod(-1) - inter + 1e-9)

def negatives(recs):
    """Damage-free images from TEST blocks only (never used for training)."""
    test_blocks = {block_key(r["id"]) for r in recs if r["split"] == "test"}
    have = {r["id"] for r in recs}
    return [dict(id=Path(p).stem, split="test", img=p, boxes=np.zeros((0, 5)))
            for f in ("train", "val", "test") for p in sorted(glob.glob(f"{ROOT}/{f}/images/*.jpg"))
            if Path(p).stem not in have and block_key(Path(p).stem) in test_blocks]

def detect(recs):
    cache = CKPT / "detections.npz"
    if cache.exists():
        z = np.load(cache)
        return {k[2:]: (z[k], z["c_" + k[2:]]) for k in z.files if k.startswith("b_")}
    out = {}
    if FAKE_DET:
        rng = np.random.default_rng(0)
        for r in recs:
            b = r["boxes"][:, 1:5] * (1 + 0.05 * rng.standard_normal((len(r["boxes"]), 4)))
            out[r["id"]] = (np.r_[b, [[0.5, 0.5, 0.2, 0.2]]], np.r_[rng.uniform(0.4, 0.9, len(b)), 0.3])
    else:
        from ultralytics import YOLO
        root = CACHE / "yolo"
        for r in recs:
            if r["split"] in ("train", "val"):
                for sub in ("images", "labels"):
                    (root / sub / r["split"]).mkdir(parents=True, exist_ok=True)
                link = root / "images" / r["split"] / f"{r['id']}.jpg"
                if not link.exists():
                    os.symlink(os.path.abspath(r["img"]), link)
                (root / "labels" / r["split"] / f"{r['id']}.txt").write_text(
                    "\n".join("0 " + " ".join(f"{v:.6f}" for v in b[1:5]) for b in r["boxes"]))
        (root / "data.yaml").write_text(f"path: {root}\ntrain: images/train\nval: images/val\nnames:\n  0: damage\n")
        best = CKPT / "yolov8n_damage.pt"
        if not best.exists():
            model = YOLO("yolov8n.pt")
            model.train(data=str(root / "data.yaml"), imgsz=640, batch=64, epochs=20, time=DET_MIN / 60,
                        project=str(CACHE / "yolo_runs"), name="det", exist_ok=True, plots=False, verbose=False)
            shutil.copy(Path(model.trainer.save_dir) / "weights" / "best.pt", best)
        model = YOLO(str(best))
        for sp, conf in (("train", 0.25), ("val", 0.05), ("test", 0.05)):
            part = [r for r in recs if r["split"] == sp]
            for s in range(0, len(part), 32):
                chunk = part[s:s + 32]
                for r, res in zip(chunk, model.predict([c["img"] for c in chunk], conf=conf, iou=0.6,
                                                       max_det=30, imgsz=640, verbose=False)):
                    out[r["id"]] = (res.boxes.xywhn.cpu().numpy().reshape(-1, 4), res.boxes.conf.cpu().numpy())
            log(f"detections done: {sp}")
    np.savez(cache, **{f"b_{k}": v[0] for k, v in out.items()}, **{f"c_{k}": v[1] for k, v in out.items()})
    return out

def detection_records(recs, det):
    out = []
    for r in recs:
        b, c = det.get(r["id"], (np.zeros((0, 4)), np.zeros(0)))
        if not len(b):
            continue
        order = np.argsort(-c); b, c = b[order], c[order]
        iou = iou_xywh(b, r["boxes"][:, 1:5]); used = set(); lab = np.full(len(b), 5)
        for i in range(len(b)):
            for j in np.argsort(-iou[i]):
                if iou[i, j] >= 0.5 and j not in used:
                    lab[i] = r["boxes"][j, 0]; used.add(j); break
        out.append(dict(r, boxes=np.c_[lab, b], conf=c))
    return out

def ap50(score, tp, img, ngt, W):
    o = np.argsort(-score, kind="stable"); tp, img = tp[o], img[o]
    w = W[img]; ct = np.cumsum(w * tp); cf = np.cumsum(w * (1 - tp))
    total = (W * ngt).sum()
    if total == 0 or not len(ct):
        return 0.0
    rec = ct / total; prec = ct / np.maximum(ct + cf, 1e-9)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))

def report_detector(D, runs, gt, tag):
    pos = {r["id"]: i for i, r in enumerate(gt)}
    ngt = np.stack([np.bincount(r["boxes"][:, 0].astype(int), minlength=5) for r in gt])
    def prepare(run):
        keep = np.array([D.ids[D.node_img[i]] in pos for i in run["nodes"]])
        nodes, probs = run["nodes"][keep], run["probs"][keep]
        img = np.array([pos[D.ids[D.node_img[i]]] for i in nodes])
        box = np.stack([D.boxes[D.node_img[i]][i - D.ptr[D.node_img[i]], 1:5] for i in nodes])
        conf = np.array([D.conf[D.node_img[i]][i - D.ptr[D.node_img[i]]] for i in nodes])
        order = np.argsort(img, kind="stable")
        groups = np.split(order, np.flatnonzero(np.diff(img[order])) + 1)
        out = []
        for c in range(5):
            score = conf * probs[:, c]; tp = np.zeros(len(nodes))
            for q in groups:
                k = img[q[0]]
                g = gt[k]["boxes"][gt[k]["boxes"][:, 0] == c, 1:5]
                if not len(g):
                    continue
                q = q[np.argsort(-score[q])]
                iou = iou_xywh(box[q], g); used = set()
                for a, i in enumerate(q):
                    for j in np.argsort(-iou[a]):
                        if iou[a, j] >= 0.5 and j not in used:
                            tp[i] = 1; used.add(j); break
            out.append((score, tp, img, ngt[:, c]))
        return out
    P = {k: [prepare(r) for r in v] for k, v in runs.items()}
    n, S = len(gt), len(SEEDS)
    rows = []
    for name, prep in P.items():
        ap = np.array([[ap50(*p[c], np.ones(n)) for c in range(5)] for p in prep])
        rows.append(dict(model=f"YOLOv8n + {name}", seeds=S, mAP50=ap.mean(), mAP50_sd=ap.mean(1).std(),
                         mAP50_official4=ap[:, [0, 1, 2, 4]].mean(),
                         **{f"AP_{SHORT[c]}": ap[:, c].mean() for c in range(5)}))
    table(pd.DataFrame(rows), f"T3_detector_ap50_{tag}")
    rng = np.random.default_rng(0); B = 50 if SMOKE else 500
    d = []
    for _ in range(B):
        W = rng.multinomial(n, np.full(n, 1 / n)).astype(float)
        d.append(np.mean([np.mean([ap50(*P["graph"][s][c], W) - ap50(*P["nograph"][s][c], W) for c in range(5)])
                          for s in rng.integers(0, S, S)]))
    d = np.array(d)
    table(pd.DataFrame([dict(delta_mAP50=rows[0]["mAP50"] - rows[1]["mAP50"], ci_lo=np.percentile(d, 2.5),
                             ci_hi=np.percentile(d, 97.5),
                             p=min(1, (2 * min((d <= 0).sum(), (d >= 0).sum()) + 2) / (B + 1)),
                             test_images=n)]), f"T3_detector_test_{tag}")

def check_detector(recs):
    neg = negatives(recs)
    every = recs + neg
    log(f"detector: {len(neg)} damage-free images added to the test set")
    det = detect(every)
    gc.collect(); torch.cuda.empty_cache()
    D = Data(detection_records(every, det), "det", CLS + ["Background"])
    runs = {name: [train(D, name, s) for s in SEEDS] for name in ("graph", "nograph")}
    report_detector(D, runs, [r for r in every if r["split"] == "test"], "all_test_images")
    report_detector(D, runs, [r for r in recs if r["split"] == "test"], "damaged_only")

def run_checks():
    log(f"device: {torch.cuda.get_device_name(0) if AMP else 'CPU'} | seeds {SEEDS}")
    
    do_xml = RUN_XML and not (TAB / "T1_other_codes_total.csv").exists()
    do_base = RUN_BASE and not (TAB / "T2_baseline_tests.csv").exists()
    do_det = RUN_DET and not (TAB / "T3_detector_test_damaged_only.csv").exists()
    log(f"to run -> XML: {do_xml} | baselines: {do_base} | detector: {do_det}")
    xml = {}
    if do_xml:                     
        xml = find_xml()
        log(f"{len(xml)} XML files under {XML_DIR}")
        if not xml:
            raise RuntimeError(f"No .xml files under {XML_DIR}: attach the XML dataset or fix XML_DIR")
    if do_xml or do_base or do_det:
        recs = grouped_split(scan())
    if do_xml:
        check_xml(recs, xml)
    if do_base:
        D = Data(recs, "gt", CLS)
        check_baselines(D)
        del D
        gc.collect(); torch.cuda.empty_cache()
    if do_det:
        check_detector(recs)
    shutil.make_archive(str(Path(WORK) / "RDD_check_tables"), "zip", TAB)
    log(f"DONE. Download {Path(WORK) / 'RDD_check_tables.zip'}")

run_checks()
