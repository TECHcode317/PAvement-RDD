import os, importlib, subprocess, sys
def _ensure(pkg, mod=None, required=True):
    try:
        importlib.import_module(mod or pkg)
    except ImportError:
        print(f"installing {pkg} ...")
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], capture_output=True, text=True)
        if r.returncode != 0 and required:
            raise RuntimeError(f"pip install {pkg} failed (is Internet enabled in the notebook settings?)\n{r.stderr[-800:]}")
        importlib.invalidate_caches()
if os.environ.get("RDD_SMOKE", "0") != "1":
    _ensure("torch_geometric"); _ensure("tabulate", required=False); _ensure("timm", required=False)

import os, sys, glob, random, time, json, re, math, shutil, platform, copy, warnings, itertools
from collections import OrderedDict, Counter
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm
from scipy import stats as sps
from sklearn.metrics import f1_score, accuracy_score, silhouette_samples, silhouette_score
from sklearn.manifold import TSNE
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
warnings.filterwarnings("ignore")

SHOW_FIGS = False                     
import matplotlib
if not SHOW_FIGS:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import seaborn as sns

SMOKE = os.environ.get("RDD_SMOKE", "0") == "1"      


ROOT = os.environ.get("RDD_ROOT", "/kaggle/input/datasets/aliabdelmenam/rdd-2022/RDD_SPLIT")
WORK = Path(os.environ.get("RDD_WORK", "/kaggle/working"))
OUT = WORK / "RDD_results"                      
CACHE_DIR = WORK / "_rdd_cache"                
FIG_DIR, TAB_DIR, RUN_DIR, CKPT_DIR, LOG_DIR = (OUT / d for d in
                                                ["figures", "tables", "runs", "checkpoints", "logs"])
for d in (OUT, CACHE_DIR, FIG_DIR, TAB_DIR, RUN_DIR, CKPT_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42                                       
SEEDS = [42, 43, 44]                            
MAIN_SEED = 42                                  
CLASS_NAMES = ['longitudinal_crack', 'transverse_crack', 'alligator_crack', 'other_corruption', 'pothole']
CLASS_SHORT = ['LC', 'TC', 'AC', 'OC', 'PH']
NUM_CLASSES = 5
MAX_BOXES_PER_IMAGE = 12                         
CROP_SIZE, PAD = 112, 0.15
TAU, FULLY_CONNECTED_MAX_N = 0.6, 8             
ANGLE_IN_PIXELS = True                          
HIDDEN, HEADS, DROPOUT = 128, 4, 0.3
BATCH_SIZE, LR, WD = 16, 1e-4, 1e-4
EPOCHS, PATIENCE = 50, 10                       
GAMMA = 2.0
N_BOOT = 1000
NEARDUP_HAMMING = 4                             
MAX_IMAGES_PER_SPLIT = {"train": 5000, "val": 1200, "test": 1200}   
FIG7_EXCLUDE_DOMAINS = ["United_States"]        


RUN_MAIN, RUN_ABLATIONS, RUN_BASELINES = True, True, True
RUN_LODO = True                                  
RUN_LOSS_ABLATION, RUN_TAU_SENSITIVITY = False, False   
LODO_CONFIGS, LODO_SEEDS = ["full", "B_cnn_geo_mlp"], [42]

if SMOKE:                                         
    SEEDS, MAIN_SEED, EPOCHS, PATIENCE, N_BOOT = [42, 43], 42, 3, 2, 100
    MAX_IMAGES_PER_SPLIT = {"train": 60, "val": 24, "test": 24}
    RUN_BASELINES, RUN_LODO = False, False
    RUN_LOSS_ABLATION, RUN_TAU_SENSITIVITY = True, True
    LODO_CONFIGS = ["full"]

random.seed(SEED); np.random.seed(SEED)


sns.set_style("white")
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "savefig.edgecolor": "white", "savefig.dpi": 300, "figure.dpi": 100, "font.size": 10,
    "axes.grid": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.6, "axes.edgecolor": "#444444",
    "axes.titlesize": 11, "axes.labelsize": 10, "legend.frameon": True, "legend.facecolor": "white",
    "legend.edgecolor": "#CCCCCC", "pdf.fonttype": 42})
DOMAIN_ORDER = ['China_Drone', 'China_MotorBike', 'Czech', 'India', 'Japan', 'Norway', 'United_States']
DOMAIN_COLORS = dict(zip(DOMAIN_ORDER, sns.color_palette("tab10", 7)))
CLASS_COLORS = dict(zip(range(5), ["#1f77b4", "#2ca02c", "#d62728", "#7f7f7f", "#ff7f0e"]))

def save_fig(fig, name):
    """PNG, 300 dpi, opaque white background (alpha channel removed)."""
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=300, facecolor="white", edgecolor="white", bbox_inches="tight", pad_inches=0.15)
    if SHOW_FIGS:
        plt.show()
    plt.close(fig)
    im = Image.open(path).convert("RGB")
    im.save(path, dpi=(300, 300))
    print("  saved", path.name)
    return path

def save_table(df, name, index=False, float_format="%.4f"):
    path = TAB_DIR / f"{name}.csv"
    df.to_csv(path, index=index, float_format=float_format)
    print("  table", path.name)
    return path

def log(*a):
    print(*a, flush=True)

DATA_PROVENANCE = {
    "box_coordinates": "Ground-truth YOLO annotations (RDD2022, Kaggle redistribution)  -> nodes are GT boxes at train AND test time",
    "crop_embeddings": "ResNet-18 features, conv1-layer2 frozen, layer3-4 fine-tuned end-to-end on GT crops",
    "edge_features":   "Distance, sin/cos of relative angle, IoU computed from the GT boxes",
    "domain_labels":   "Parsed from file names (country / capture method)",
    "protocol":        "Dataset's own train/val/test folders of the Kaggle redistribution; checkpoint chosen on val; "
                       "test evaluated once per trained model; near-duplicate check across splits reported",
}
log("=== DATA PROVENANCE ===")
for k, v in DATA_PROVENANCE.items():
    log(f"  {k:16s}: {v}")


def extract_domain(fname):
    return re.sub(r'_\d+$', '', fname)

def read_label_file(lp):
    """returns (valid boxes, n_lines_with_class_outside_0..4, raw_class_ids)"""
    boxes, n_bad, raw_ids = [], 0, []
    with open(lp, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls = int(float(parts[0])); raw_ids.append(cls)
            if not (0 <= cls < NUM_CLASSES):
                n_bad += 1; continue
            xc, yc, w, h = map(float, parts[1:5])
            boxes.append((cls, xc, yc, w, h))
    return boxes, n_bad, raw_ids

def parse_split(split_name, max_images):
    """Same procedure as the original run (shuffle label files with the global RNG, keep the first
    `max_images` images that have >=1 valid box and an image file) + extra bookkeeping."""
    label_dir = os.path.join(ROOT, split_name, "labels")
    image_dir = os.path.join(ROOT, split_name, "images")
    label_files = sorted(glob.glob(os.path.join(label_dir, "*.txt")))
    n_total_files = len(label_files)
    random.shuffle(label_files)
    records, scanned, no_box, no_img, n_bad_lines = [], 0, 0, 0, 0
    for lp in tqdm(label_files, desc=f"Parsing {split_name}"):
        scanned += 1
        fname = os.path.splitext(os.path.basename(lp))[0]
        boxes, n_bad, _ = read_label_file(lp)
        n_bad_lines += n_bad
        if not boxes:
            no_box += 1; continue
        img_path = os.path.join(image_dir, fname + ".jpg")
        if not os.path.exists(img_path):
            no_img += 1; continue
        records.append({"id": fname, "domain": extract_domain(fname), "boxes": boxes[:MAX_BOXES_PER_IMAGE],
                        "n_boxes_raw": len(boxes), "img_path": img_path})
        if max_images is not None and len(records) >= max_images:
            break
    info = dict(split=split_name, label_files_total=n_total_files, label_files_scanned=scanned,
                skipped_no_valid_box=no_box, skipped_no_image=no_img, lines_with_class_outside_0_4=n_bad_lines,
                images_kept=len(records),
                images_truncated_to_max_boxes=int(sum(r["n_boxes_raw"] > MAX_BOXES_PER_IMAGE for r in records)),
                instances_dropped_by_truncation=int(sum(max(0, r["n_boxes_raw"] - MAX_BOXES_PER_IMAGE) for r in records)))
    return pd.DataFrame(records), info

def scan_split_full(split_name):
    """Scan EVERY label file of a split (no sampling): reproduces Table 2 and answers c25/c27."""
    label_dir = os.path.join(ROOT, split_name, "labels")
    image_dir = os.path.join(ROOT, split_name, "images")
    rows, raw_hist = [], Counter()
    files = sorted(glob.glob(os.path.join(label_dir, "*.txt")))
    for lp in tqdm(files, desc=f"Full scan {split_name}"):
        fname = os.path.splitext(os.path.basename(lp))[0]
        boxes, n_bad, raw_ids = read_label_file(lp)
        raw_hist.update(raw_ids)
        ok = bool(boxes) and os.path.exists(os.path.join(image_dir, fname + ".jpg"))
        rows.append((extract_domain(fname), ok, len(boxes)))
    df = pd.DataFrame(rows, columns=["domain", "has_annotation", "n_boxes"])
    g = df.groupby("domain").agg(label_files=("domain", "size"), images_with_annotation=("has_annotation", "sum"),
                                 instances=("n_boxes", "sum")).reset_index()
    g["images_without_annotation"] = g["label_files"] - g["images_with_annotation"]
    g["share_of_annotated_pct"] = 100 * g["images_with_annotation"] / g["images_with_annotation"].sum()
    tot = pd.DataFrame([{"domain": "TOTAL", "label_files": g.label_files.sum(),
                         "images_with_annotation": g.images_with_annotation.sum(),
                         "instances": g.instances.sum(), "images_without_annotation": g.images_without_annotation.sum(),
                         "share_of_annotated_pct": 100.0}])
    return pd.concat([g, tot], ignore_index=True), raw_hist

def print_dataset_metadata():
    """c25: show whatever metadata the Kaggle dataset ships so the label-code merge can be documented."""
    cand = glob.glob(os.path.join(os.path.dirname(ROOT), "**", "*.yaml"), recursive=True) + \
           glob.glob(os.path.join(os.path.dirname(ROOT), "**", "*.yml"), recursive=True) + \
           glob.glob(os.path.join(os.path.dirname(ROOT), "**", "*.md"), recursive=True)
    for p in cand[:5]:
        log(f"--- {p} ---")
        try:
            log(open(p).read()[:1500])
        except Exception as e:
            log("could not read", e)

random.seed(SEED)                                   
dfs, parse_info = {}, []
for sp in ["train", "val", "test"]:                  
    dfs[sp], info = parse_split(sp, MAX_IMAGES_PER_SPLIT[sp])
    parse_info.append(info)
parse_info = pd.DataFrame(parse_info)
log("\n", parse_info.T)
save_table(parse_info, "T0_parsing_bookkeeping")
for sp in dfs:
    log(f"{sp}: {len(dfs[sp])} images, {int(dfs[sp].boxes.map(len).sum())} instances")
    (OUT / f"subsample_ids_{sp}.txt").write_text("\n".join(dfs[sp]["id"]))           # c69 reproducibility

if not SMOKE:
    print_dataset_metadata()
    full_scan, raw_hist_all = {}, {}
    for sp in ["train", "val", "test"]:
        full_scan[sp], raw_hist_all[sp] = scan_split_full(sp)
        save_table(full_scan[sp], f"T2_full_split_domain_distribution_{sp}")
        log(f"\n{sp} (all label files):\n", full_scan[sp].to_string(index=False))
        log("  raw class-id histogram (all label lines):", dict(sorted(raw_hist_all[sp].items())))
    json.dump({sp: {str(k): v for k, v in h.items()} for sp, h in raw_hist_all.items()},
              open(TAB_DIR / "raw_class_id_histogram.json", "w"), indent=2)


comp = []
for sp, df in dfs.items():
    for d, g in df.groupby("domain"):
        comp.append(dict(split=sp, domain=d, images=len(g), instances=int(g.boxes.map(len).sum())))
comp = pd.DataFrame(comp)
comp_p = comp.pivot_table(index="domain", columns="split", values=["images", "instances"], fill_value=0)
comp_p.columns = [f"{a}_{b}" for a, b in comp_p.columns]
comp_p = comp_p.reset_index()
save_table(comp_p, "T2b_subsample_domain_composition")
log("\nSubsample composition per domain:\n", comp_p.to_string(index=False))


train_labels = np.concatenate([[b[0] for b in bx] for bx in dfs["train"]["boxes"]])
class_counts = np.array([np.sum(train_labels == c) for c in range(NUM_CLASSES)])

def make_alpha(counts, mode="inv"):
    """inverse-frequency class weights normalised to sum to C (this is what the original code did).
       alpha_c = C * (1/N_c) / sum_k (1/N_k).   NOTE: differs from Eq.(5) as printed in the manuscript."""
    counts = np.asarray(counts, dtype=np.float64)
    if mode == "none":
        return np.ones(len(counts))
    raw = 1.0 / (counts + 1e-6) if mode == "inv" else 1.0 / np.sqrt(counts + 1e-6)
    return raw / raw.sum() * len(counts)

alpha_inv = make_alpha(class_counts, "inv")
t3 = pd.DataFrame({"class": CLASS_NAMES, "instances_train": class_counts,
                   "share_pct": 100 * class_counts / class_counts.sum(), "alpha_inverse_freq": alpha_inv,
                   "alpha_sqrt_inverse": make_alpha(class_counts, "sqrt")})
t3.loc[len(t3)] = ["TOTAL", class_counts.sum(), 100.0, alpha_inv.sum(), np.nan]
save_table(t3, "T3_class_distribution_train_subsample")
log("\nTable 3 (recomputed):\n", t3.to_string(index=False))
log(f"majority/minority ratio = {class_counts.max() / class_counts.min():.2f}")

def crop_box(img, xc, yc, w, h, pad=PAD):
    W, H = img.size
    x0 = max(0, (xc - w / 2 - pad * w) * W); y0 = max(0, (yc - h / 2 - pad * h) * H)
    x1 = min(W, (xc + w / 2 + pad * w) * W); y1 = min(H, (yc + h / 2 + pad * h) * H)
    x0, y0, x1, y1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
    if x1 <= x0 or y1 <= y0:                       
        return img.crop((0, 0, min(32, W), min(32, H))), True
    return img.crop((x0, y0, x1, y1)), False

def dhash64(img, size=8):
    g = img.convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v

def _process_record(args):
    img_path, boxes = args
    img = Image.open(img_path).convert("RGB")
    W, H = img.size
    crops, n_fb = [], 0
    for (_, xc, yc, w, h) in boxes:
        c, fb = crop_box(img, xc, yc, w, h)
        n_fb += int(fb)
        crops.append(np.asarray(c.resize((CROP_SIZE, CROP_SIZE), Image.BILINEAR), dtype=np.uint8).transpose(2, 0, 1))
    return np.stack(crops), W, H, dhash64(img), n_fb

class DS:      
    pass

def build_dataset(dfs):
    recs = []
    for sp in ["train", "val", "test"]:
        for r in dfs[sp].to_dict("records"):
            r["split"] = sp; recs.append(r)
    sig = __import__("hashlib").md5(("|".join(r["id"] for r in recs) + f"{CROP_SIZE}{PAD}{MAX_BOXES_PER_IMAGE}").encode()).hexdigest()[:10]
    cache_file = CACHE_DIR / f"crops_{sig}.npz"
    if cache_file.exists():
        log("loading crop cache", cache_file)
        z = np.load(cache_file)
        crops, Wd, Hd, dh, nfb = z["crops"], z["W"], z["H"], z["dhash"], z["n_fallback"]
    else:
        log(f"extracting crops for {len(recs)} images (one-off; cached afterwards) ...")
        nproc = max(1, min(4, os.cpu_count() or 1))
        jobs = [(r["img_path"], r["boxes"]) for r in recs]
        out = []
        with Pool(nproc) as pool:
            for o in tqdm(pool.imap(_process_record, jobs, chunksize=8), total=len(jobs), desc="crops"):
                out.append(o)
        crops = np.concatenate([o[0] for o in out]); Wd = np.array([o[1] for o in out]); Hd = np.array([o[2] for o in out])
        dh = np.array([o[3] for o in out], dtype=np.uint64); nfb = np.array([o[4] for o in out])
        np.savez(cache_file, crops=crops, W=Wd, H=Hd, dhash=dh, n_fallback=nfb)
        del out
    ds = DS()
    ds.ids = np.array([r["id"] for r in recs]); ds.split = np.array([r["split"] for r in recs])
    ds.domain = np.array([r["domain"] for r in recs]); ds.paths = [r["img_path"] for r in recs]
    ds.W, ds.H, ds.dhash = Wd.astype(np.int64), Hd.astype(np.int64), dh
    ds.boxes = [np.array(r["boxes"], dtype=np.float64) for r in recs]          # [n,5] cls,xc,yc,w,h
    ds.n = np.array([len(b) for b in ds.boxes]); ds.ptr = np.concatenate([[0], np.cumsum(ds.n)])
    ds.n_raw = np.array([r["n_boxes_raw"] for r in recs])
    ds.node_img = np.repeat(np.arange(len(recs)), ds.n)
    allb = np.concatenate(ds.boxes)
    ds.y = allb[:, 0].astype(np.int64)
    ds.geo = np.stack([allb[:, 1], allb[:, 2], allb[:, 3], allb[:, 4], allb[:, 3] * allb[:, 4]], 1).astype(np.float32)
    ds.crops = crops
    ds.n_fallback_crops = int(nfb.sum())
    assert crops.shape[0] == ds.ptr[-1] == len(ds.y), "crop / node count mismatch"
    ds.idx = {sp: np.where(ds.split == sp)[0] for sp in ["train", "val", "test"]}
    return ds

ds = build_dataset(dfs)
log(f"nodes: {len(ds.y)} | degenerate-box fallback crops: {ds.n_fallback_crops}")


POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
def hamming_matrix(a, b):
    x = a[:, None] ^ b[None, :]
    return POP[x.view(np.uint8).reshape(a.shape[0], b.shape[0], 8)].sum(-1)

def near_duplicate_report():
    te, trv = ds.idx["test"], np.concatenate([ds.idx["train"], ds.idx["val"]])
    mins, arg = [], []
    for s in range(0, len(te), 100):
        Dm = hamming_matrix(ds.dhash[te[s:s + 100]], ds.dhash[trv])
        mins.append(Dm.min(1)); arg.append(trv[Dm.argmin(1)])
    mins, arg = np.concatenate(mins), np.concatenate(arg)
    rows = [dict(hamming_threshold=t, test_images_with_match_in_train_or_val=int((mins <= t).sum()),
                 pct_of_test_images=100 * float((mins <= t).mean())) for t in [0, 2, 4, 6, 8, 10]]
    rep = pd.DataFrame(rows)
    pairs = pd.DataFrame({"test_id": ds.ids[te], "test_domain": ds.domain[te], "nearest_trainval_id": ds.ids[arg],
                          "nearest_split": ds.split[arg], "hamming": mins}).sort_values("hamming")
    save_table(rep, "T_neardup_summary"); save_table(pairs.head(200), "T_neardup_closest_pairs")
    log("\nNear-duplicate check (test vs train+val, 64-bit dHash):\n", rep.to_string(index=False))
    flagged = set(te[mins <= NEARDUP_HAMMING].tolist())
    return flagged

NEARDUP_TEST_IMAGES = near_duplicate_report()

def pair_iou(b):
    """b: [n,4] (xc,yc,w,h) -> [n,n] IoU.  IoU is invariant to independent x/y rescaling, so normalised
    coordinates are fine here."""
    x1, y1, x2, y2 = b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
    iw = np.clip(np.minimum(x2[:, None], x2[None, :]) - np.maximum(x1[:, None], x1[None, :]), 0, None)
    ih = np.clip(np.minimum(y2[:, None], y2[None, :]) - np.maximum(y1[:, None], y1[None, :]), 0, None)
    inter = iw * ih
    area = b[:, 2] * b[:, 3]
    return inter / (area[:, None] + area[None, :] - inter + 1e-6)

def build_graph(boxes, W, H, tau=TAU, n_full=FULLY_CONNECTED_MAX_N, drop_cols=(), shuffle_rng=None,
                angle_pixels=ANGLE_IN_PIXELS):
    """boxes: [n,5] (cls,xc,yc,w,h). Directed edges (i->j), i!=j, kept if dist<tau or n<=n_full.
       edge feature = [d_ij (normalised, Euclidean), sin(theta), cos(theta), IoU].
       n==1 -> no edges; GATv2Conv adds the self-loop itself (edge feature = mean of incoming = 0)."""
    n = len(boxes)
    c = boxes[:, 1:3]
    dx, dy = c[None, :, 0] - c[:, None, 0], c[None, :, 1] - c[:, None, 1]       # [i,j] = j - i
    dist = np.sqrt(dx ** 2 + dy ** 2)
    ang = np.arctan2(dy * H, dx * W) if angle_pixels else np.arctan2(dy, dx)
    iou = pair_iou(boxes[:, 1:5])
    mask = (dist < tau) | (n <= n_full)
    np.fill_diagonal(mask, False)
    i, j = np.nonzero(mask)
    ea = np.stack([dist[i, j], np.sin(ang[i, j]), np.cos(ang[i, j]), iou[i, j]], 1).astype(np.float32) \
        if len(i) else np.zeros((0, 4), np.float32)
    for k in drop_cols:
        ea[:, k] = 0.0
    if shuffle_rng is not None and len(ea) > 1:
        ea = ea[shuffle_rng.permutation(len(ea))]
    return np.stack([i, j]).astype(np.int64), ea

_GRAPH_CACHE = {}
def get_graphs(tau=TAU, n_full=FULLY_CONNECTED_MAX_N, drop_cols=(), shuffle_seed=None):
    key = (tau, n_full, tuple(drop_cols), shuffle_seed)
    if key not in _GRAPH_CACHE:
        rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
        _GRAPH_CACHE[key] = [build_graph(ds.boxes[k], ds.W[k], ds.H[k], tau, n_full, drop_cols, rng)
                             for k in range(len(ds.boxes))]
    return _GRAPH_CACHE[key]

def graph_statistics():
    n = ds.n
    rows = [dict(statistic="images", value=len(n)), dict(statistic="nodes (instances)", value=int(n.sum())),
            dict(statistic="nodes per image: mean", value=n.mean()), dict(statistic="nodes per image: median", value=float(np.median(n))),
            dict(statistic="nodes per image: max", value=int(n.max())),
            dict(statistic="% images with a single instance (no message passing)", value=100 * (n == 1).mean()),
            dict(statistic="% images with n <= 8 (always fully connected)", value=100 * (n <= FULLY_CONNECTED_MAX_N).mean()),
            dict(statistic=f"images with > {MAX_BOXES_PER_IMAGE} raw boxes (truncated)", value=int((ds.n_raw > MAX_BOXES_PER_IMAGE).sum())),
            dict(statistic="% images truncated", value=100 * (ds.n_raw > MAX_BOXES_PER_IMAGE).mean())]
    for sp in ["train", "val", "test"]:
        rows.append(dict(statistic=f"% single-instance images ({sp})", value=100 * (n[ds.idx[sp]] == 1).mean()))
    g = get_graphs()
    multi = [k for k in range(len(n)) if n[k] > 1]
    full_conn = np.mean([g[k][0].shape[1] == n[k] * (n[k] - 1) for k in multi])
    rows.append(dict(statistic="% multi-node graphs that are fully connected (tau=0.6, n<=8 rule)", value=100 * full_conn))
    ea = np.concatenate([x[1] for x in g]) if sum(len(x[1]) for x in g) else np.zeros((0, 4))
    rows += [dict(statistic="directed edges (total)", value=len(ea)),
             dict(statistic="% edges with IoU > 0", value=100 * (ea[:, 3] > 0).mean()),
             dict(statistic="% edges with IoU > 0.1", value=100 * (ea[:, 3] > 0.1).mean()),
             dict(statistic="mean edge distance", value=ea[:, 0].mean())]
    st = pd.DataFrame(rows)
    save_table(st, "T_graph_statistics", float_format="%.3f")
    log("\nGraph statistics:\n", st.to_string(index=False))
   
    rows2 = []
    for tau in [0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 9.9]:
        for nf in [0, FULLY_CONNECTED_MAX_N]:
            gg = get_graphs(tau, nf)
            mu = [k for k in range(len(n)) if n[k] > 1]
            comp = np.mean([gg[k][0].shape[1] == n[k] * (n[k] - 1) for k in mu]) if mu else np.nan
            e = sum(gg[k][0].shape[1] for k in mu); emax = sum(n[k] * (n[k] - 1) for k in mu)
            rows2.append(dict(tau=("inf" if tau == 9.9 else tau), n_full_rule=nf, pct_multinode_graphs_complete=100 * comp,
                              pct_of_possible_edges_kept=100 * e / max(emax, 1)))
    st2 = pd.DataFrame(rows2)
    save_table(st2, "T_graph_connectivity_vs_tau", float_format="%.2f")
    log("\nConnectivity vs tau:\n", st2.to_string(index=False))
    return st, st2

GRAPH_STATS, GRAPH_TAU_STATS = graph_statistics()

def domain_image_statistics():
    """c59: image resolution and size of the objects relative to the 112x112 crop, per domain."""
    rows = []
    for d in DOMAIN_ORDER:
        im = np.where(ds.domain == d)[0]
        if len(im) == 0:
            continue
        nodes = np.concatenate([np.arange(ds.ptr[k], ds.ptr[k + 1]) for k in im])
        wpx = ds.geo[nodes, 2] * ds.W[ds.node_img[nodes]]; hpx = ds.geo[nodes, 3] * ds.H[ds.node_img[nodes]]
        longest = np.maximum(wpx, hpx)
        rows.append(dict(domain=d, images=len(im), median_W=np.median(ds.W[im]), median_H=np.median(ds.H[im]),
                         median_box_long_side_px=np.median(longest), pct_boxes_longer_than_112px=100 * (longest > CROP_SIZE).mean(),
                         median_downscale_factor_to_112=np.median(longest / CROP_SIZE)))
    t = pd.DataFrame(rows)
    save_table(t, "T_domain_image_statistics", float_format="%.2f")
    return t

DOMAIN_IMG_STATS = domain_image_statistics()
log("\n", DOMAIN_IMG_STATS.to_string(index=False))


K = NUM_CLASSES

def metrics_from_cm(cm):
    """cm [...,K,K] (rows=true, cols=pred). Macro averages are taken over classes that occur in the
       ground truth (support>0), so a class that is absent from a domain neither helps nor hurts.
       (all-class version with zero_division=0 is returned as *_all5 for comparison.)"""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    sup, pred = cm.sum(-1), cm.sum(-2)
    prec = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    rec = np.divide(tp, sup, out=np.zeros_like(tp), where=sup > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    present = sup > 0
    npres = np.maximum(present.sum(-1), 1)
    out = dict(acc=tp.sum(-1) / np.maximum(cm.sum((-2, -1)), 1),
               macro_f1=(f1 * present).sum(-1) / npres, macro_p=(prec * present).sum(-1) / npres,
               macro_r=(rec * present).sum(-1) / npres, macro_f1_all5=f1.mean(-1),
               prec=prec, rec=rec, f1=f1, support=sup, n_classes_present=present.sum(-1))
    return out

def image_cms(node_img_of_pred, y, p, img_list):
    """per-image confusion matrices [n_img,K,K] for the images in `img_list` (sorted array of image ids)"""
    pos = np.searchsorted(img_list, node_img_of_pred)
    ok = (pos < len(img_list)) & (img_list[np.minimum(pos, len(img_list) - 1)] == node_img_of_pred)
    cms = np.zeros((len(img_list), K, K), dtype=np.int64)
    np.add.at(cms, (pos[ok], y[ok], p[ok]), 1)
    return cms

def boot_weights(n_img, B, rng):
    """cluster bootstrap = resample IMAGES with replacement (multinomial counts) -> [B,n_img]"""
    return rng.multinomial(n_img, np.full(n_img, 1.0 / n_img), size=B).astype(np.float64)

def boot_cm_stats(cms, B=N_BOOT, seed=SEED, W=None):
    n = len(cms)
    if W is None:
        W = boot_weights(n, B, np.random.default_rng(seed))
    sums = (W @ cms.reshape(n, -1).astype(np.float64)).reshape(-1, K, K)
    return metrics_from_cm(sums)

def ci_from(arr, level=95):
    a = (100 - level) / 2
    return float(np.percentile(arr, a)), float(np.percentile(arr, 100 - a))

def point_and_ci(cms, key="macro_f1", B=N_BOOT, seed=SEED):
    pt = float(metrics_from_cm(cms.sum(0))[key])
    bs = boot_cm_stats(cms, B, seed)[key]
    lo, hi = ci_from(bs)
    return pt, lo, hi, float(np.std(bs, ddof=1))

def paired_boot_diff(cms_a, cms_b, key="macro_f1", B=N_BOOT, seed=SEED):
    """paired image-level bootstrap of metric(A)-metric(B) using the SAME resamples for both"""
    W = boot_weights(len(cms_a), B, np.random.default_rng(seed))
    da = boot_cm_stats(cms_a, W=W)[key] - boot_cm_stats(cms_b, W=W)[key]
    pt = float(metrics_from_cm(cms_a.sum(0))[key] - metrics_from_cm(cms_b.sum(0))[key])
    lo, hi = ci_from(da)
    p = float(min(1.0, 2 * min((da <= 0).mean(), (da >= 0).mean())))
    return pt, lo, hi, p

def mcnemar_exact(correct_a, correct_b):
    b = int(np.sum(correct_a & ~correct_b)); c = int(np.sum(~correct_a & correct_b))
    if b + c == 0:
        return b, c, 1.0
    return b, c, float(sps.binomtest(min(b, c), b + c, 0.5).pvalue)

def ece_score(probs, y, bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)

def fmt_ms(vals, nd=4):
    v = np.asarray(vals, dtype=float)
    return f"{v.mean():.{nd}f} ± {v.std(ddof=1) if len(v) > 1 else 0.0:.{nd}f}"

def run_path(name, seed):
    return RUN_DIR / f"{name}__s{seed}"

def load_run(name, seed):
    p = run_path(name, seed)
    if not p.with_suffix(".json").exists():
        return None
    r = json.load(open(p.with_suffix(".json")))
    z = np.load(p.with_suffix(".npz"))
    r["test_node_idx"], r["test_probs"], r["test_y"], r["test_h"] = z["node_idx"], z["probs"], z["y"], z["h"]
    r["test_pred"] = r["test_probs"].argmax(1)
    return r

def load_runs(name, seeds):
    rs = [load_run(name, s) for s in seeds]
    return [r for r in rs if r is not None]

TEST_IMGS = ds.idx["test"]                      

def run_cms(r, img_list=None):
    img_list = TEST_IMGS if img_list is None else img_list
    return image_cms(ds.node_img[r["test_node_idx"]], r["test_y"], r["test_pred"], img_list)


def discover_runs():
    found = {}
    for f in RUN_DIR.glob("*__s*.json"):
        name, s = f.stem.rsplit("__s", 1)
        found.setdefault(name, []).append(int(s))
    return {k: sorted(v) for k, v in found.items()}

def get_res():
    return {n: [load_run(n, s) for s in ss] for n, ss in discover_runs().items()}


def fig_framework():
    fig, ax = plt.subplots(figsize=(17, 8.4))
    ax.set_xlim(0, 170); ax.set_ylim(0, 84); ax.axis("off"); ax.grid(False)

    def block(x, y, w, h, title, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=1.6", fc="white", ec=color, lw=1.8))
        ax.add_patch(FancyBboxPatch((x, y + h - 6.5), w, 6.5, boxstyle="round,pad=0.0,rounding_size=1.6", fc=color, ec=color, lw=1.8))
        ax.text(x + w / 2, y + h - 3.3, title, ha="center", va="center", color="white", fontsize=10.5, fontweight="bold")

    def arrow(x0, y0, x1, y1, ls="-"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14, lw=1.6, color="#333333", linestyle=ls))

    w, gap, x0, yb, hb = 25.0, 3.8, 0.5, 42.0, 40.0
    xs = [x0 + i * (w + gap) for i in range(6)]
    cols = ["#1F5FA8", "#3E8E41", "#E39A1B", "#7A4EAB", "#2C6BAF", "#C0392B"]
    titles = ["1  Input (RDD2022)", "2  Instance crops", "3  Node features", "4  Scene graph",
              "5  Edge-cond. GATv2", "6  Node classifier"]
    for x, c, t in zip(xs, cols, titles):
        block(x, yb, w, hb, t, c)
    for i in range(5):
        arrow(xs[i] + w + 0.2, yb + hb / 2 - 3, xs[i + 1] - 0.2, yb + hb / 2 - 3)
    fs = 8.6
    
    ax.add_patch(patches.Rectangle((xs[0] + 3, yb + 18), 19, 12, fc="#D9E4EE", ec="#555555"))
    for (bx, by, bw, bh, cc) in [(5, 20, 4, 8, "#d62728"), (11, 19.5, 8, 4, "#2ca02c"), (15, 24.5, 5, 4.5, "#1f77b4")]:
        ax.add_patch(patches.Rectangle((xs[0] + bx, yb + by), bw, bh, fc="none", ec=cc, lw=1.6))
    ax.text(xs[0] + w / 2, yb + 8.5, "Road image + ground-truth\nYOLO boxes $(c,x_c,y_c,w,h)$\n\nGT boxes are used at\ntraining AND test time", ha="center", va="center", fontsize=fs)
   
    for k in range(3):
        ax.add_patch(patches.Rectangle((xs[1] + 3.5 + k * 6.6, yb + 19 + (k % 2) * 3), 5.4, 5.4, fc="#E8E8E8", ec="#555555"))
    ax.text(xs[1] + w / 2, yb + 9.0, "Padded crop (p = 0.15)\nresize to 112×112\nImageNet normalisation\n(flip + colour jitter\nin training only)", ha="center", va="center", fontsize=fs)
   
    ax.text(xs[2] + w / 2, yb + 16.5, "ResNet-18 → $f_{CNN}\\in\\mathbb{R}^{512}$\n(conv1–layer2 frozen,\nlayer3–4 fine-tuned)\n\n$g_i=[x_c,y_c,w,h,w\\cdot h]$\n→ Linear+ReLU → $f_{geo}\\in\\mathbb{R}^{16}$\n\n$x_i^0=[f_{CNN}\\,\\Vert\\,f_{geo}]\\in\\mathbb{R}^{528}$", ha="center", va="center", fontsize=fs)
    
    pts = np.array([[5, 24], [11, 29], [18, 25], [8, 19], [16, 19.5]]) + np.array([xs[3], yb])
    for a, b in itertools.combinations(range(5), 2):
        ax.plot(*zip(pts[a], pts[b]), color="#888888", lw=0.9, zorder=1)
    for p_, c_ in zip(pts, ["#d62728", "#2ca02c", "#1f77b4", "#ff7f0e", "#9467bd"]):
        ax.add_patch(Circle(p_, 1.5, fc=c_, ec="#333333", zorder=2))
    ax.text(xs[3] + w / 2, yb + 9.0, "one graph per image\nnode = GT instance\nedge $i\\to j$ if $d_{ij}<0.6$\nor $n\\leq8$\n$e_{ij}=[d,\\sin\\theta,$\n$\\cos\\theta,\\mathrm{IoU}]$ (4-d)", ha="center", va="center", fontsize=fs)
   
    ax.text(xs[4] + w / 2, yb + 17, "Layer 1: 4 heads × 128\n→ concat → 512-d\n\nLayer 2: 1 head → 128-d\n\nELU, attention dropout 0.3\nself-loops added by GATv2Conv\nedge features enter the\nattention score (Eq. 13)", ha="center", va="center", fontsize=fs)
   
    ax.text(xs[5] + w / 2, yb + 17, "MLP 128 → 128 → 5\n(ReLU, dropout 0.3)\n\nlogits $\\hat{y}_i\\in\\mathbb{R}^{5}$\none class per node\n\nclasses: LC, TC, AC,\nOC, PH", ha="center", va="center", fontsize=fs)
    
    tw = xs[5] + w - xs[2]
    block(xs[2], 2.0, tw, 33.0, "7  Training (per run)", "#16877A")
    ax.text(xs[2] + tw / 2, 16.5, "Loss: class-weighted focal loss  $FL=-\\alpha_{y}(1-p_t)^{\\gamma}\\log p_t$,  γ = 2\n"
            "α = normalised inverse class frequency (training split only)\n"
            "AdamW (lr 1e-4, weight decay 1e-4), cosine annealing, batch = 16 images\n"
            "Early stopping on validation macro-F1 (patience 10, max 50 epochs)\n"
            "RDD2022 train / val / test folders (Kaggle redistribution), sub-sample 5000 / 1200 / 1200 images\n"
            "3 training seeds", ha="center", va="center", fontsize=fs)
    ew = xs[1] + w - x0
    block(x0, 2.0, ew, 33.0, "8  Evaluation", "#1D3F8C")
    ax.text(x0 + ew / 2, 16.5, "Held-out test split, evaluated once per run\naccuracy, macro-P / R / F1\nper-domain macro-F1 + image-level\nbootstrap 95 % CI\nablations, crop baselines,\nleave-one-domain-out", ha="center", va="center", fontsize=fs)
    arrow(xs[5] + w / 2, yb - 0.2, xs[5] + w / 2, 35.4)
    arrow(xs[2] - 0.2, 18.5, x0 + ew + 0.2, 18.5)
    save_fig(fig, "fig1_framework_schematic")


def fig_confusion(run):
    cm = run_cms(run).sum(0).astype(int)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, data, fmt, title in [(axes[0], cm, "d", "(a) Raw counts"), (axes[1], cmn, ".2f", "(b) Row-normalised (recall per class)")]:
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues", cbar=True, ax=ax, xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                    linewidths=0.5, linecolor="white", annot_kws={"size": 10})
        ax.set_title(title); ax.set_xlabel("Predicted class"); ax.set_ylabel("True class"); ax.grid(False)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    save_fig(fig, "fig2_confusion_matrices")
    off = cm.copy(); np.fill_diagonal(off, 0)
    rows = [dict(true=CLASS_NAMES[i], predicted=CLASS_NAMES[j], count=int(off[i, j]), rate_of_true_class=float(cmn[i, j]))
            for i in range(K) for j in range(K) if i != j]
    t = pd.DataFrame(rows).sort_values("count", ascending=False)
    save_table(t, "T_confusion_pairs_ranked")
    pred_tot, true_tot = cm.sum(0), cm.sum(1)
    save_table(pd.DataFrame({"class": CLASS_NAMES, "true_count": true_tot, "predicted_count": pred_tot,
                             "over(+)/under(-)_prediction_pct": 100 * (pred_tot - true_tot) / true_tot}), "T_over_under_prediction")
    log("\nTop confusions:\n", t.head(6).to_string(index=False))

def fig_per_class(run):
    cms = run_cms(run)
    pt = metrics_from_cm(cms.sum(0))
    bs = boot_cm_stats(cms, N_BOOT, SEED)
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(K); width = 0.26
    for off, key, lab, col in [(-width, "prec", "Precision", "#1f77b4"), (0, "rec", "Recall", "#ff7f0e"), (width, "f1", "F1-score", "#2ca02c")]:
        lo = np.percentile(bs[key], 2.5, axis=0); hi = np.percentile(bs[key], 97.5, axis=0)
        ax.bar(x + off, pt[key], width, label=lab, color=col, yerr=[pt[key] - lo, hi - pt[key]], capsize=2.5, error_kw=dict(lw=1))
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(n={int(s)})" for c, s in zip(CLASS_NAMES, pt["support"])])
    ax.set_ylim(0, 1.05); ax.set_ylabel("Score"); ax.set_title("Per-class precision / recall / F1 on the held-out test split (error bars: image-level bootstrap 95 % CI)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    fig.tight_layout()
    save_fig(fig, "fig3_per_class_metrics")

def fig_training(runs):
    main = [r for r in runs if r["seed"] == MAIN_SEED][0]
    h = main["history"]; ep = np.array(h["epoch"])
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.2))
    ax = axes[0]
    ax.plot(ep, h["train_loss"], "o-", ms=3, label="Train (augmentation + dropout on)")
    ax.plot(ep, h["trainclean_loss"], "^-", ms=3, label="Train subset (eval mode, no augmentation)")
    ax.plot(ep, h["val_loss"], "s-", ms=3, label="Validation")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Class-weighted focal loss"); ax.set_title("(a) Loss")
    ax = axes[1]
    ax.plot(ep, h["train_f1"], "o-", ms=3, label="Train (augmentation + dropout on)")
    ax.plot(ep, h["trainclean_f1"], "^-", ms=3, label="Train subset (eval mode)")
    ax.plot(ep, h["val_f1"], "s-", ms=3, label="Validation")
    for r in runs:
        if r["seed"] != MAIN_SEED:
            ax.plot(r["history"]["epoch"], r["history"]["val_f1"], "-", lw=0.8, alpha=0.5, color="gray")
    ax.plot([], [], "-", color="gray", lw=0.8, label="Validation, other seeds")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Macro-F1"); ax.set_title("(b) Macro-F1")
    for a in axes[:2]:
        a.axvline(main["best_epoch"], color="green", ls="--", alpha=0.7, label=f"Best checkpoint (epoch {main['best_epoch']})")
        if main["stopped_early"]:
            a.axvline(main["epochs_run"], color="red", ls=":", alpha=0.8, label=f"Early stop (epoch {main['epochs_run']})")
        a.legend(fontsize=8, loc="best")
    ax = axes[2]
    ax.plot(ep, h["val_nll"], "s-", ms=3, color="#9467bd", label="Validation NLL (unweighted)")
    ax.set_xlabel("Epoch"); ax.set_ylabel("NLL"); ax.set_title("(c) Validation calibration")
    ax2 = ax.twinx(); ax2.plot(ep, h["val_ece"], "d-", ms=3, color="#d62728", label="Validation ECE (15 bins)"); ax2.set_ylabel("ECE"); ax2.grid(False)
    l1, n1 = ax.get_legend_handles_labels(); l2, n2 = ax2.get_legend_handles_labels(); ax.legend(l1 + l2, n1 + n2, fontsize=8, loc="best")
    fig.tight_layout()
    save_fig(fig, "fig4_training_curves")

# 
def domain_results(run, B=N_BOOT):
    cms = run_cms(run)
    dom_of_img = ds.domain[TEST_IMGS]
    rows, boots = [], {}
    for d in DOMAIN_ORDER:
        m = dom_of_img == d
        if m.sum() == 0:
            continue
        c = cms[m]
        pt, lo, hi, se = point_and_ci(c, "macro_f1", B, SEED)
        mm = metrics_from_cm(c.sum(0))
        boots[d] = boot_cm_stats(c, B, SEED)["macro_f1"]
        row = dict(domain=d, test_images=int(m.sum()), test_instances=int(c.sum()), accuracy=float(mm["acc"]),
                   macro_f1=pt, ci_lo=lo, ci_hi=hi, boot_se=se, classes_present=int(mm["n_classes_present"]),
                   macro_f1_all5_zero_div0=float(mm["macro_f1_all5"]))
        for k, cn in enumerate(CLASS_SHORT):
            row[f"support_{cn}"] = int(mm["support"][k])
        rows.append(row)
    t = pd.DataFrame(rows)
    pooled_pt, pooled_lo, pooled_hi, _ = point_and_ci(cms, "macro_f1", B, SEED)
    unw = float(t["macro_f1"].mean())
    ub = np.mean([boots[d] for d in t.domain], axis=0)              
    ulo, uhi = ci_from(ub)
    return t, dict(pooled=pooled_pt, pooled_lo=pooled_lo, pooled_hi=pooled_hi, unweighted=unw, unweighted_lo=ulo, unweighted_hi=uhi,
                   pooled_acc=float(metrics_from_cm(cms.sum(0))["acc"]))

def fig_domains(run, runs_all):
    t, s = domain_results(run)
    
    per_seed = {d: [] for d in t.domain}; unw_seed = []
    for r in runs_all:
        tt, ss = domain_results(r, B=100)
        for d, v in zip(tt.domain, tt.macro_f1):
            per_seed[d].append(v)
        unw_seed.append(ss["unweighted"])
    t["macro_f1_seed_mean"] = [np.mean(per_seed[d]) for d in t.domain]
    t["macro_f1_seed_sd"] = [np.std(per_seed[d], ddof=1) if len(per_seed[d]) > 1 else np.nan for d in t.domain]
    tr_share = (dfs["train"].groupby("domain").size() / len(dfs["train"]) * 100).reindex(t.domain).values
    t["train_image_share_pct_subsample"] = tr_share
    t = t.merge(DOMAIN_IMG_STATS[["domain", "median_W", "median_H", "median_box_long_side_px", "median_downscale_factor_to_112"]], on="domain", how="left")
    save_table(t, "T6_per_domain_performance")
    rho = sps.spearmanr(t["train_image_share_pct_subsample"], t["macro_f1"])
    summary = dict(s, unweighted_seed_mean=float(np.mean(unw_seed)), unweighted_seed_sd=float(np.std(unw_seed, ddof=1)) if len(unw_seed) > 1 else np.nan,
                   spearman_trainshare_vs_f1=float(rho.statistic), spearman_p=float(rho.pvalue),
                   gap_pooled_minus_unweighted=s["pooled"] - s["unweighted"])
    json.dump(summary, open(TAB_DIR / "T6_summary.json", "w"), indent=2)
    log("\nPer-domain (point estimate, image-level bootstrap CI):\n", t[["domain", "test_images", "test_instances", "accuracy", "macro_f1", "ci_lo", "ci_hi", "classes_present"]].to_string(index=False))
    log(f"pooled {s['pooled']:.4f} | unweighted domain mean {s['unweighted']:.4f} [{s['unweighted_lo']:.3f},{s['unweighted_hi']:.3f}] | gap {summary['gap_pooled_minus_unweighted']:.4f}")
    tt = t.sort_values("macro_f1")
    fig, ax = plt.subplots(figsize=(10.5, 6))
    y = np.arange(len(tt))
    ax.barh(y, tt.macro_f1, xerr=[tt.macro_f1 - tt.ci_lo, tt.ci_hi - tt.macro_f1], capsize=4,
            color=[DOMAIN_COLORS[d] for d in tt.domain], edgecolor="#333333", lw=0.6, error_kw=dict(lw=1.2))
    ax.set_yticks(y); ax.set_yticklabels([f"{r.domain}  (n={r.test_instances} inst., {r.test_images} img.)" for r in tt.itertuples()])
    ax.axvline(s["pooled"], color="red", ls="--", lw=1.4, label=f"Pooled (instance-weighted) = {s['pooled']:.3f}")
    ax.axvline(s["unweighted"], color="black", ls=":", lw=1.4, label=f"Unweighted domain mean = {s['unweighted']:.3f}")
    ax.set_xlim(0, 1.0); ax.set_xlabel("Macro-F1 (point estimate; whiskers: image-level bootstrap 95 % CI)")
    ax.set_title("Per-domain test performance of the model trained on all domains")
    ax.legend(loc="lower right")
    fig.tight_layout()
    save_fig(fig, "fig5_per_domain_f1_ci")
    return t, summary

#
def embedding_diagnostics(h, y, dom):
    from sklearn.metrics import balanced_accuracy_score
    Z = StandardScaler().fit_transform(h)
    out = []
    sc = silhouette_samples(Z, y)
    for k in range(K):
        out.append(dict(diagnostic=f"silhouette, true class {CLASS_NAMES[k]}", value=float(sc[y == k].mean()) if (y == k).any() else np.nan))
    out.append(dict(diagnostic="silhouette, all nodes by true class", value=float(silhouette_score(Z, y))))
    dcode = pd.factorize(dom)[0]
    out.append(dict(diagnostic="silhouette, all nodes by domain (near 0 or negative = domains mixed)", value=float(silhouette_score(Z, dcode))))
    
    def probe(Zs, ds_):
        vc = pd.Series(ds_).value_counts(); keep = np.isin(ds_, vc[vc >= 6].index)
        if keep.sum() < 20 or vc[vc >= 6].shape[0] < 2:
            return np.nan, np.nan
        Zk, dk = Zs[keep], ds_[keep]
        nsp = int(min(5, pd.Series(dk).value_counts().min()))
        pr = cross_val_predict(LogisticRegression(max_iter=3000, class_weight="balanced"), Zk, dk,
                               cv=StratifiedKFold(nsp, shuffle=True, random_state=SEED))
        return float(balanced_accuracy_score(dk, pr)), 1.0 / len(np.unique(dk))
    b, ch = probe(Z, dom)
    out.append(dict(diagnostic="domain probe (5-fold CV balanced accuracy), all nodes", value=b))
    out.append(dict(diagnostic="domain probe chance level", value=ch))
    per = [probe(Z[y == k], dom[y == k])[0] for k in range(K) if (y == k).sum() > 30]
    out.append(dict(diagnostic="domain probe WITHIN class (mean over classes)", value=float(np.nanmean(per)) if len(per) else np.nan))
    t = pd.DataFrame(out)
    save_table(t, "T_embedding_diagnostics")
    log("\nEmbedding diagnostics:\n", t.to_string(index=False))
    return t

def fig_tsne(run, max_points=4000):
    h, y = run["test_h"], run["test_y"]
    dom = ds.domain[ds.node_img[run["test_node_idx"]]]
    if len(y) > max_points:
        sel = np.random.default_rng(SEED).choice(len(y), max_points, replace=False); h, y, dom = h[sel], y[sel], dom[sel]
    embedding_diagnostics(h, y, dom)
    perp = float(min(30, max(5, (len(y) - 1) // 4)))
    proj = TSNE(n_components=2, perplexity=perp, init="pca", learning_rate="auto", random_state=SEED).fit_transform(h)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.6))
    for k in range(K):
        m = y == k
        axes[0].scatter(proj[m, 0], proj[m, 1], s=10, alpha=0.7, color=CLASS_COLORS[k], label=f"{CLASS_NAMES[k]} (n={m.sum()})")
    axes[0].set_title(f"(a) Coloured by true class")
    for d in DOMAIN_ORDER:
        m = dom == d
        if m.any():
            axes[1].scatter(proj[m, 0], proj[m, 1], s=10, alpha=0.7, color=DOMAIN_COLORS[d], label=f"{d} (n={m.sum()})")
    axes[1].set_title("(b) Coloured by domain")
    for a in axes:
        a.legend(fontsize=8, markerscale=1.8, loc="best"); a.set_xticks([]); a.set_yticks([]); a.grid(False)
    fig.suptitle(f"t-SNE of the layer-2 GATv2 node embeddings (classifier input, 128-d) – {len(y)} test nodes, perplexity {perp:.0f}, PCA init, seed {SEED}.  "
                 "Distances are not quantitatively meaningful; see T_embedding_diagnostics.csv", fontsize=9)
    fig.tight_layout()
    save_fig(fig, "fig6_tsne_embeddings")


def fig_samples(run, n_each=4, seed=SEED):
    rng = np.random.default_rng(seed)
    pred_of = dict(zip(run["test_node_idx"].tolist(), run["test_pred"].tolist()))
    cand = {"correct": [], "error": []}
    for k in rng.permutation(TEST_IMGS):
        if ds.domain[k] in FIG7_EXCLUDE_DOMAINS or ds.n[k] > 8 or ds.n[k] < 2:
            continue
        pr = np.array([pred_of[i] for i in range(ds.ptr[k], ds.ptr[k + 1])]); tr = ds.boxes[k][:, 0].astype(int)
        cand["correct" if (pr == tr).all() else "error"].append((k, pr))
    def pick(lst):
        seen, out = set(), []
        for k, pr in lst:                                   
            if ds.domain[k] not in seen:
                out.append((k, pr)); seen.add(ds.domain[k])
            if len(out) == n_each:
                return out
        for k, pr in lst:
            if (k, pr) not in out:
                out.append((k, pr))
            if len(out) == n_each:
                break
        return out
    rows = [pick(cand["correct"]), pick(cand["error"])]
    fig, axes = plt.subplots(2, n_each, figsize=(5.6 * n_each, 11.5))
    axes = np.atleast_2d(axes)
    for ri, sel in enumerate(rows):
        for ci in range(n_each):
            ax = axes[ri, ci]; ax.axis("off"); ax.grid(False)
            if ci >= len(sel):
                continue
            k, pr = sel[ci]
            img = Image.open(ds.paths[k]).convert("RGB"); W, H = img.size
            ax.imshow(img)
            for (cls, xc, yc, w, h), p in zip(ds.boxes[k], pr):
                ok = int(cls) == int(p); col = "#00C800" if ok else "#E00000"
                x0, y0 = (xc - w / 2) * W, (yc - h / 2) * H
                ax.add_patch(patches.Rectangle((x0, y0), w * W, h * H, lw=3, ec=col, fc="none"))
                lab = CLASS_SHORT[int(cls)] if ok else f"{CLASS_SHORT[int(cls)]}→{CLASS_SHORT[int(p)]}"
                ax.text(x0, max(y0 - 6, 0), lab, color="white", fontsize=12, fontweight="bold", va="bottom",
                        bbox=dict(facecolor=col, edgecolor="none", pad=1.5, alpha=0.9))
            ax.set_title(f"{ds.domain[k]}  ({ds.n[k]} instances)", fontsize=11)
    fig.text(0.005, 0.74, "All instances\ncorrect", rotation=90, va="center", ha="left", fontsize=13, fontweight="bold")
    fig.text(0.005, 0.28, "At least one\nerror", rotation=90, va="center", ha="left", fontsize=13, fontweight="bold")
    fig.suptitle("Green = correct, red = misclassified (label: true→predicted).  LC longitudinal, TC transverse, AC alligator, OC other corruption, PH pothole.\n"
                 "Boxes are ground-truth annotations – the model classifies them, it does not localise.", fontsize=11)
    fig.tight_layout(rect=(0.02, 0, 1, 0.96))
    save_fig(fig, "fig7_sample_predictions")

def failure_analysis(run):
    nodes = run["test_node_idx"]; y, p = run["test_y"], run["test_pred"]
    k = ds.node_img[nodes]
    area = ds.geo[nodes, 4]
    t = pd.DataFrame(dict(node=nodes, image_id=ds.ids[k], domain=ds.domain[k], n_instances_in_image=ds.n[k], true=[CLASS_NAMES[i] for i in y],
                          pred=[CLASS_NAMES[i] for i in p], correct=(y == p), rel_area=area,
                          aspect_px=(ds.geo[nodes, 2] * ds.W[k]) / np.maximum(ds.geo[nodes, 3] * ds.H[k], 1e-9)))
    t[t.correct == False].to_csv(TAB_DIR / "T_misclassified_instances.csv", index=False)
    summ = []
    t["size_bin"] = pd.qcut(t.rel_area, 4, labels=["Q1 smallest", "Q2", "Q3", "Q4 largest"])
    t["nodes_bin"] = pd.cut(t.n_instances_in_image, [0, 1, 2, 4, 8, 12], labels=["1", "2", "3-4", "5-8", "9-12"])
    for col in ["true", "domain", "size_bin", "nodes_bin"]:
        g = t.groupby(col, observed=True).agg(n=("correct", "size"), error_rate=("correct", lambda s: 1 - s.mean())).reset_index()
        g.insert(0, "grouping", col); g = g.rename(columns={col: "group"}); summ.append(g)
    summ = pd.concat(summ)
    save_table(summ, "T_failure_analysis")
    log("\nFailure analysis (error rate by group):\n", summ.to_string(index=False))


def fig_graph_stats():
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    n = ds.n
    axes[0].hist(n, bins=np.arange(0.5, MAX_BOXES_PER_IMAGE + 1.5), color="#1f77b4", edgecolor="white")
    axes[0].set_xlabel("Instances (graph nodes) per image"); axes[0].set_ylabel("Images")
    axes[0].set_title(f"(a) Graph size: mean {n.mean():.2f}, median {np.median(n):.0f}, single-node {100 * (n == 1).mean():.1f} %")
    t = GRAPH_TAU_STATS; a = t[t.n_full_rule == 0]; b = t[t.n_full_rule == FULLY_CONNECTED_MAX_N]
    xl = [str(x) for x in a.tau]
    axes[1].plot(xl, a.pct_of_possible_edges_kept, "o-", label="distance rule only")
    axes[1].plot(xl, b.pct_of_possible_edges_kept, "s-", label=f"+ fully connected if n ≤ {FULLY_CONNECTED_MAX_N}")
    axes[1].axvline(xl.index("0.6"), color="gray", ls="--"); axes[1].set_xlabel("τ (normalised centroid distance)"); axes[1].set_ylabel("% of possible edges kept (multi-node graphs)")
    axes[1].set_title("(b) Graph density vs τ"); axes[1].legend()
    ea = np.concatenate([x[1] for x in get_graphs()])
    iou = ea[:, 3] if len(ea) else np.zeros(1)
    axes[2].hist(iou[iou > 0], bins=30, color="#d62728", edgecolor="white")
    axes[2].set_yscale("log"); axes[2].set_xlabel("Edge IoU (non-zero only)"); axes[2].set_ylabel("Edges (log)")
    axes[2].set_title(f"(c) {100 * (iou > 0).mean():.1f} % of edges have IoU > 0")
    fig.tight_layout(); save_fig(fig, "figS1_graph_statistics")

def fig_aspect():
    fig, ax = plt.subplots(figsize=(9, 5.5))
    asp = np.log2((ds.geo[:, 2] * ds.W[ds.node_img]) / np.maximum(ds.geo[:, 3] * ds.H[ds.node_img], 1e-9))
    data = [asp[ds.y == k] for k in range(K)]
    bp = ax.boxplot(data, patch_artist=True, showfliers=False)
    ax.set_xticklabels(CLASS_NAMES)
    for patch, k in zip(bp["boxes"], range(K)):
        patch.set_facecolor(CLASS_COLORS[k]); patch.set_alpha(0.6)
    ax.axhline(0, color="black", lw=0.8); ax.set_ylabel("log2(box width / box height)  (pixels)")
    ax.set_title("Box shape per class (>0 wide, <0 tall): a potential shortcut cue (see geometry-only baseline)")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right"); fig = ax.figure; fig.tight_layout()
    save_fig(fig, "figS2_box_aspect_by_class")

def fig_composition():
    tt = ds.idx["test"]; rows = []
    for d in DOMAIN_ORDER:
        m = ds.domain[tt] == d
        nodes = np.concatenate([np.arange(ds.ptr[k], ds.ptr[k + 1]) for k in tt[m]]) if m.any() else np.array([], int)
        c = np.bincount(ds.y[nodes], minlength=K)
        rows.append([d] + list(c))
    t = pd.DataFrame(rows, columns=["domain"] + CLASS_NAMES)
    save_table(t, "T_domain_class_composition_test")
    pct = t[CLASS_NAMES].div(t[CLASS_NAMES].sum(1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(10.5, 5.5)); bottom = np.zeros(len(t))
    for k in range(K):
        ax.bar(t.domain, pct[CLASS_NAMES[k]], bottom=bottom, color=CLASS_COLORS[k], label=CLASS_NAMES[k]); bottom += pct[CLASS_NAMES[k]].values
    ax.set_ylabel("% of test instances"); ax.set_title("Class composition per domain (test split): rare / absent classes make per-domain macro-F1 unstable")
    for i, r in t.iterrows():
        ax.text(i, 101, f"n={int(r[CLASS_NAMES].sum())}", ha="center", fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right"); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=5); ax.set_ylim(0, 108)
    fig.tight_layout(); save_fig(fig, "figS7_domain_class_composition")

def fig_reliability(run):
    probs, y = run["test_probs"], run["test_y"]
    conf, pred = probs.max(1), probs.argmax(1); acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, 11); xs, ys, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() > 0:
            xs.append(conf[m].mean()); ys.append(acc[m].mean()); ns.append(m.sum())
    fig, ax = plt.subplots(figsize=(6.2, 6)); ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.plot(xs, ys, "o-", color="#d62728"); ax.set_xlabel("Mean predicted confidence"); ax.set_ylabel("Accuracy")
    for x_, y_, n_ in zip(xs, ys, ns):
        ax.annotate(str(n_), (x_, y_), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7)
    ax.set_title(f"Reliability diagram (test)   ECE = {ece_score(probs, y):.3f}"); fig.tight_layout()
    save_fig(fig, "figS6_reliability_diagram")

----------------------
try:
    import tabulate 
except ImportError:
    pd.DataFrame.to_markdown = lambda self, index=False, floatfmt='.4f', **k: self.to_string(index=index)

CONFIG_LABELS = OrderedDict([
    ("full", "Full model (fine-tuned ResNet-18 + geometry + edge-conditioned GATv2 x2)"),
    ("A_cnn_only", "(a) Fine-tuned ResNet-18 crop classifier only (no geometry, no graph)"),
    ("B_cnn_geo_mlp", "(b) ResNet-18 + geometry, MLP, no graph"),
    ("C_gat_no_edge_feat", "(c) GATv2 without edge features"),
    ("D_gat_shuffled_edge_feat", "(d) GATv2 with shuffled edge features"),
    ("E_gat_self_loops_only", "(e) Same GATv2 but no edges (self-loops only)"),
    ("F1_loo_distance", "(f1) Full model, distance removed from edges"),
    ("F2_loo_angle", "(f2) Full model, sin/cos angle removed from edges"),
    ("F3_loo_iou", "(f3) Full model, IoU removed from edges"),
    ("G_geo_only_mlp", "(g) Geometry-only MLP (g_i, no image)"),
    ("H_transformer", "(h) Transformer encoder over instances (fully connected, no edge features)"),
    ("crop_resnet50", "Crop classifier: ResNet-50 (fully fine-tuned)"),
    ("crop_efficientnet_b0", "Crop classifier: EfficientNet-B0"),
    ("crop_convnext_tiny", "Crop classifier: ConvNeXt-T"),
    ("crop_vit_s", "Crop classifier: ViT-S/16 (timm)"),
    ("loss_ce_noalpha", "Loss: plain cross-entropy (no alpha, gamma=0)"),
    ("loss_focal_noalpha", "Loss: focal gamma=2, no alpha"),
    ("loss_wce", "Loss: class-weighted CE (alpha inv., gamma=0)"),
    ("loss_sqrt_focal", "Loss: focal gamma=2, alpha ~ 1/sqrt(N_c)"),
    ("loss_legacy_buggy", "Loss: ORIGINAL implementation (alpha inside p_t) = run reported in the first draft"),
    ("tau_0.2_nofull", "Graph: tau=0.2, no n<=8 rule"), ("tau_0.4_nofull", "Graph: tau=0.4, no n<=8 rule"),
    ("tau_0.6_nofull", "Graph: tau=0.6, no n<=8 rule"), ("tau_complete", "Graph: complete graph"),
])

def summarise_config(runs):
    g = lambda k: [r["test"][k] for r in runs]
    return dict(seeds=len(runs), acc=fmt_ms(g("acc")), macro_f1=fmt_ms(g("macro_f1")), macro_p=fmt_ms(g("macro_p")),
                macro_r=fmt_ms(g("macro_r")), ece=fmt_ms(g("ece")), best_epoch=fmt_ms([r["best_epoch"] for r in runs], 1),
                params_trainable_M=runs[0]["params_trainable"] / 1e6, params_total_M=runs[0]["params_total"] / 1e6,
                macro_f1_mean=float(np.mean(g("macro_f1"))), macro_f1_sd=float(np.std(g("macro_f1"), ddof=1)) if len(runs) > 1 else 0.0)

def ablation_table(RES, names, fname, ref="full"):
    rows = []
    ref_runs = {r["seed"]: r for r in RES.get(ref, [])}
    for nme in names:
        if nme not in RES or not RES[nme]:
            continue
        runs = RES[nme]; row = dict(config=nme, description=CONFIG_LABELS.get(nme, nme)); row.update(summarise_config(runs))
        common = sorted(set(r["seed"] for r in runs) & set(ref_runs))
        if nme != ref and common:
            ca = sum(run_cms(ref_runs[s]) for s in common); cb = sum(run_cms([r for r in runs if r["seed"] == s][0]) for s in common)
            d, lo, hi, p = paired_boot_diff(ca, cb, "macro_f1", N_BOOT, SEED)
            row.update(delta_macroF1_vs_full=-d, delta_ci_lo=-hi, delta_ci_hi=-lo, paired_bootstrap_p=p)     # config minus full
            if MAIN_SEED in common:
                a = ref_runs[MAIN_SEED]; b = [r for r in runs if r["seed"] == MAIN_SEED][0]
                ba, ca_, pm = mcnemar_exact(a["test_pred"] == a["test_y"], b["test_pred"] == b["test_y"])
                row.update(mcnemar_full_only_correct=ba, mcnemar_cfg_only_correct=ca_, mcnemar_p_main_seed=pm)
        rows.append(row)
    t = pd.DataFrame(rows)
    if len(t):
        save_table(t, fname)
        log(f"\n{fname}:\n", t[["config", "seeds", "acc", "macro_f1", "macro_p", "macro_r"] +
                              [c for c in ["delta_macroF1_vs_full", "paired_bootstrap_p"] if c in t]].to_string(index=False))
    return t

def fig_ablation(t, fname="figS3_ablation_macroF1", title="Ablations: test macro-F1 (mean ± SD over training seeds; dots = seeds)", RES=None):
    if t is None or len(t) == 0:
        return
    t = t.iloc[::-1]
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(t) + 2))
    y = np.arange(len(t))
    ax.barh(y, t.macro_f1_mean, xerr=t.macro_f1_sd, color="#4C78A8", edgecolor="#333333", capsize=3)
    if RES is not None:
        for yi, nme in zip(y, t.config):
            ax.plot([r["test"]["macro_f1"] for r in RES[nme]], [yi] * len(RES[nme]), "o", color="black", ms=3)
    ax.set_yticks(y); ax.set_yticklabels([CONFIG_LABELS.get(c, c)[:72] for c in t.config], fontsize=8)
    lo = max(0.0, float(t.macro_f1_mean.min()) - 0.08); ax.set_xlim(lo, min(1.0, float(t.macro_f1_mean.max()) + 0.05))
    ax.set_xlabel("Test macro-F1"); ax.set_title(title, fontsize=10); fig.tight_layout()
    save_fig(fig, fname)

def graph_size_analysis(RES, names=("full", "B_cnn_geo_mlp", "E_gat_self_loops_only", "H_transformer")):
    """c28: does the graph help only where there are neighbours?  accuracy by number of instances per image."""
    bins = [(1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"), (5, 8, "5-8"), (9, 12, "9-12")]
    rows = []
    for nme in names:
        for r in RES.get(nme, []):
            k = ds.node_img[r["test_node_idx"]]; nn_ = ds.n[k]; ok = r["test_pred"] == r["test_y"]
            for lo, hi, lab in bins:
                m = (nn_ >= lo) & (nn_ <= hi)
                if m.sum():
                    rows.append(dict(config=nme, seed=r["seed"], n_instances_in_image=lab, nodes=int(m.sum()), accuracy=float(ok[m].mean())))
    if not rows:
        return
    t = pd.DataFrame(rows).groupby(["config", "n_instances_in_image"], sort=False).agg(nodes=("nodes", "mean"), acc_mean=("accuracy", "mean"), acc_sd=("accuracy", "std")).reset_index()
    save_table(t, "T_accuracy_by_graph_size")
    fig, ax = plt.subplots(figsize=(10, 5.2)); labs = [b[2] for b in bins]; w = 0.8 / max(1, len(t.config.unique()))
    for i, c in enumerate(t.config.unique()):
        s = t[t.config == c].set_index("n_instances_in_image").reindex(labs)
        ax.bar(np.arange(len(labs)) + i * w, s.acc_mean, w, yerr=s.acc_sd.fillna(0), label=CONFIG_LABELS.get(c, c)[:48], capsize=2)
    ax.set_xticks(np.arange(len(labs)) + 0.4 - w / 2)
    ax.set_xticklabels([f"{l}\n(n≈{int(t[t.n_instances_in_image == l].nodes.mean())} nodes)" for l in labs])
    ax.set_xlabel("Instances in the image (graph size)"); ax.set_ylabel("Accuracy"); ax.set_ylim(0, 1.05)
    ax.set_title("Accuracy vs graph size (single-node graphs get no message passing)"); ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout(); save_fig(fig, "figS5_accuracy_by_graph_size")

def neardup_sensitivity(RES):
    if "full" not in RES or not NEARDUP_TEST_IMAGES:
        return
    keep = np.array([k for k in TEST_IMGS if k not in NEARDUP_TEST_IMAGES])
    rows = []
    for r in RES["full"]:
        for lab, il in [("all test images", TEST_IMGS), (f"excluding near-duplicates (dHash<= {NEARDUP_HAMMING})", keep)]:
            rows.append(dict(seed=r["seed"], subset=lab, images=len(il), macro_f1=float(metrics_from_cm(run_cms(r, il).sum(0))["macro_f1"]),
                             accuracy=float(metrics_from_cm(run_cms(r, il).sum(0))["acc"])))
    t = pd.DataFrame(rows).groupby("subset", sort=False).agg(images=("images", "first"), macro_f1=("macro_f1", "mean"), accuracy=("accuracy", "mean")).reset_index()
    save_table(t, "T_neardup_sensitivity"); log("\nNear-duplicate sensitivity:\n", t.to_string(index=False))


def lodo_analysis(RES, in_domain_table):
    rows = []
    for cfg in LODO_CONFIGS:
        for d in DOMAIN_ORDER:
            nm = f"lodo__{cfg}__{d}"
            if nm not in RES or not RES[nm]:
                continue
            imgs = np.sort(np.where(ds.domain == d)[0]); cms = np.stack([run_cms(r, imgs) for r in RES[nm]])
            pt, lo, hi, _ = point_and_ci(cms[0], "macro_f1", N_BOOT, SEED)
            f1s = [float(metrics_from_cm(c.sum(0))["macro_f1"]) for c in cms]
            accs = [float(metrics_from_cm(c.sum(0))["acc"]) for c in cms]
            rows.append(dict(config=cfg, held_out_domain=d, heldout_images=len(imgs), heldout_instances=int(cms[0].sum()),
                             lodo_macro_f1=float(np.mean(f1s)), ci_lo=lo, ci_hi=hi, lodo_accuracy=float(np.mean(accs)), seeds=len(RES[nm])))
    if not rows:
        return None
    t = pd.DataFrame(rows)
    if in_domain_table is not None:
        t = t.merge(in_domain_table[["domain", "macro_f1", "accuracy"]].rename(columns={"domain": "held_out_domain", "macro_f1": "indomain_test_macro_f1",
                                                                                         "accuracy": "indomain_test_accuracy"}), on="held_out_domain", how="left")
        t["gap_lodo_minus_indomain"] = t.lodo_macro_f1 - t.indomain_test_macro_f1
    
    cmp_rows = []
    if len(LODO_CONFIGS) >= 2:
        a_cfg, b_cfg = LODO_CONFIGS[0], LODO_CONFIGS[1]
        for d in DOMAIN_ORDER:
            na, nb = f"lodo__{a_cfg}__{d}", f"lodo__{b_cfg}__{d}"
            if na in RES and nb in RES and RES[na] and RES[nb]:
                imgs = np.sort(np.where(ds.domain == d)[0]); ca, cb = run_cms(RES[na][0], imgs), run_cms(RES[nb][0], imgs)
                dd, lo, hi, p = paired_boot_diff(ca, cb, "macro_f1", N_BOOT, SEED)
                cmp_rows.append(dict(held_out_domain=d, graph_minus_nograph_macroF1=dd, ci_lo=lo, ci_hi=hi, paired_bootstrap_p=p))
    save_table(t, "T8_lodo_final_model")
    log("\nLeave-one-domain-out:\n", t.to_string(index=False))
    if cmp_rows:
        c = pd.DataFrame(cmp_rows); save_table(c, "T8b_lodo_graph_vs_nograph")
        v = c.graph_minus_nograph_macroF1.values
        if len(v) >= 3:
            w = sps.wilcoxon(v)
            log(f"LODO {LODO_CONFIGS[0]} - {LODO_CONFIGS[1]}: mean {v.mean():+.4f}, Wilcoxon p={w.pvalue:.3f}, paired-t p={sps.ttest_1samp(v, 0).pvalue:.3f}")
            json.dump(dict(mean_delta=float(v.mean()), wilcoxon_p=float(w.pvalue), t_p=float(sps.ttest_1samp(v, 0).pvalue), n_domains=len(v)),
                      open(TAB_DIR / "T8b_summary.json", "w"), indent=2)
    return t

def fig_lodo(t):
    if t is None or "indomain_test_macro_f1" not in t:
        return
    d0 = t[t.config == LODO_CONFIGS[0]].set_index("held_out_domain").reindex([d for d in DOMAIN_ORDER if d in set(t.held_out_domain)])
    fig, ax = plt.subplots(figsize=(11, 5.5)); x = np.arange(len(d0)); w = 0.38
    ax.bar(x - w / 2, d0.indomain_test_macro_f1, w, label="Trained on all 7 domains (in-distribution test)", color="#4C78A8")
    ax.bar(x + w / 2, d0.lodo_macro_f1, w, yerr=[d0.lodo_macro_f1 - d0.ci_lo, d0.ci_hi - d0.lodo_macro_f1], capsize=3, label="Leave-one-domain-out (domain unseen)", color="#E45756")
    ax.set_xticks(x); ax.set_xticklabels(d0.index, rotation=20, ha="right"); ax.set_ylabel("Macro-F1"); ax.set_ylim(0, 1.0)
    ax.set_title("Domain generalisation: the same architecture with and without the held-out domain in training"); ax.legend(); fig.tight_layout()
    save_fig(fig, "figS4_lodo_vs_in_distribution")

# ---------- master report ----------
def make_report():
    RES = get_res()
    if "full" not in RES:
        log("no 'full' runs found – nothing to report"); return
    main = [r for r in RES["full"] if r["seed"] == MAIN_SEED] or RES["full"][:1]
    main = main[0]
    log(f"\nreporting from main seed {main['seed']}; seeds available for 'full': {[r['seed'] for r in RES['full']]}")
    fig_framework()
    fig_confusion(main); fig_per_class(main); fig_training(RES["full"])
    dom_t, dom_s = fig_domains(main, RES["full"])
    fig_tsne(main); fig_samples(main); failure_analysis(main); fig_reliability(main)
    fig_graph_stats(); fig_aspect(); fig_composition()
    # ---- Table 5 (main seed) + seed table ----
    cms = run_cms(main); mm = metrics_from_cm(cms.sum(0))
    bs = boot_cm_stats(cms, N_BOOT, SEED)
    t5 = pd.DataFrame({"class": CLASS_NAMES, "precision": mm["prec"], "recall": mm["rec"], "f1": mm["f1"], "support": mm["support"].astype(int)})
    sup = mm["support"]
    t5.loc[len(t5)] = ["accuracy", np.nan, np.nan, mm["acc"], int(sup.sum())]
    t5.loc[len(t5)] = ["macro avg", mm["macro_p"], mm["macro_r"], mm["macro_f1"], int(sup.sum())]
    t5.loc[len(t5)] = ["weighted avg", float(np.average(mm["prec"], weights=sup)), float(np.average(mm["rec"], weights=sup)), float(np.average(mm["f1"], weights=sup)), int(sup.sum())]
    save_table(t5, "T5_classification_report_main_seed", float_format="%.3f")
    ci = {k: ci_from(bs[k]) for k in ["acc", "macro_f1", "macro_p", "macro_r"]}
    json.dump({k: list(v) for k, v in ci.items()}, open(TAB_DIR / "T5_bootstrap_CIs_main_seed.json", "w"), indent=2)
    t5b = ablation_table(RES, ["full"], "T5b_final_model_over_seeds")
    pc = []
    for r in RES["full"]:
        m_ = metrics_from_cm(run_cms(r).sum(0))
        for k, cn in enumerate(CLASS_NAMES):
            pc.append(dict(seed=r["seed"], cls=cn, precision=m_["prec"][k], recall=m_["rec"][k], f1=m_["f1"][k]))
    pcdf = pd.DataFrame(pc).groupby("cls", sort=False)[["precision", "recall", "f1"]].agg(["mean", "std"])
    pcdf.columns = ["_".join(c) for c in pcdf.columns]
    save_table(pcdf.reset_index(), "T5c_per_class_mean_sd_over_seeds")
    
    abl = ["full", "A_cnn_only", "B_cnn_geo_mlp", "C_gat_no_edge_feat", "D_gat_shuffled_edge_feat", "E_gat_self_loops_only",
           "F1_loo_distance", "F2_loo_angle", "F3_loo_iou", "G_geo_only_mlp", "H_transformer"]
    t7 = ablation_table(RES, abl, "T7_controlled_ablation"); fig_ablation(t7, RES=RES)
    base = ["full", "A_cnn_only", "crop_resnet50", "crop_efficientnet_b0", "crop_convnext_tiny", "crop_vit_s", "H_transformer"]
    t7b = ablation_table(RES, base, "T7b__classifier_and_transformer_baselines"); fig_ablation(t7b, "figS3b_baselines", "Baselines: test macro-F1 (mean ± SD over seeds)", RES)
    ablation_table(RES, ["full", "loss_ce_noalpha", "loss_focal_noalpha", "loss_wce", "loss_sqrt_focal", "loss_legacy_buggy"], "T_loss_ablation")
    ablation_table(RES, ["full", "tau_0.2_nofull", "tau_0.4_nofull", "tau_0.6_nofull", "tau_complete", "E_gat_self_loops_only"], "T_tau_sensitivity")
    graph_size_analysis(RES); neardup_sensitivity(RES)
    lt = lodo_analysis(RES, dom_t); fig_lodo(lt)
    
    comp = {k: main.get(k) for k in ["gpu", "train_seconds", "epochs_run", "sec_per_epoch", "infer_ms_per_image_model_only", "infer_ms_per_image_end_to_end", "params_total", "params_trainable"]}
    json.dump(comp, open(TAB_DIR / "T_compute.json", "w"), indent=2)
    write_paper_numbers(RES, main, mm, ci, dom_t, dom_s, t7, lt)
    return RES

def write_paper_numbers(RES, main, mm, ci, dom_t, dom_s, t7, lt):
    L = []
    A = L.append
    A("# Numbers for the revised manuscript (auto-generated – paste from here, do not retype)\n")
    A(f"Main seed = {main['seed']}; seeds available for the final model: {[r['seed'] for r in RES['full']]}\n")
    A("## Headline (final model, held-out test split)\n")
    f = RES["full"]
    A(f"- accuracy {fmt_ms([r['test']['acc'] for r in f])}; macro-F1 {fmt_ms([r['test']['macro_f1'] for r in f])}; macro-P {fmt_ms([r['test']['macro_p'] for r in f])}; macro-R {fmt_ms([r['test']['macro_r'] for r in f])}  (mean ± SD over {len(f)} seeds)")
    A(f"- main seed: acc {mm['acc']:.4f} [{ci['acc'][0]:.3f},{ci['acc'][1]:.3f}], macro-F1 {mm['macro_f1']:.4f} [{ci['macro_f1'][0]:.3f},{ci['macro_f1'][1]:.3f}] (image-level bootstrap 95 % CI)")
    A(f"- test images {len(TEST_IMGS)}, test instances {int(mm['support'].sum())}")
    A(f"- parameters: total {main['params_total']:,}, trainable {main['params_trainable']:,}; best epoch {main['best_epoch']} / epochs run {main['epochs_run']} (max {EPOCHS}); early stopping triggered: {main['stopped_early']}")
    A(f"- GPU: {main.get('gpu')}; training time {main.get('train_seconds', float('nan')):.0f} s; inference {main.get('infer_ms_per_image_model_only', float('nan')):.2f} ms/image (model only, batch 1), {main.get('infer_ms_per_image_end_to_end', float('nan')):.1f} ms/image (JPEG decode + crops + model)")
    A("\n## Per-domain (Table 6) – main seed, point estimates with image-level bootstrap CI\n")
    A(dom_t[["domain", "test_images", "test_instances", "accuracy", "macro_f1", "ci_lo", "ci_hi", "classes_present"]].to_markdown(index=False, floatfmt=".4f"))
    A(f"\n- pooled macro-F1 {dom_s['pooled']:.4f}; unweighted domain mean {dom_s['unweighted']:.4f} [{dom_s['unweighted_lo']:.3f},{dom_s['unweighted_hi']:.3f}]; gap {dom_s['gap_pooled_minus_unweighted']:.4f}")
    A(f"- Spearman(train-image share, domain macro-F1) = {dom_s['spearman_trainshare_vs_f1']:.2f} (p={dom_s['spearman_p']:.2f}, n=7 domains)")
    if t7 is not None and len(t7):
        A("\n## Controlled ablation (Table 7)\n")
        A(t7[["config", "seeds", "acc", "macro_f1"] + [c for c in ["delta_macroF1_vs_full", "delta_ci_lo", "delta_ci_hi", "paired_bootstrap_p", "mcnemar_p_main_seed"] if c in t7]].to_markdown(index=False, floatfmt=".4f"))
    if lt is not None:
        A("\n## Leave-one-domain-out\n"); A(lt.to_markdown(index=False, floatfmt=".4f"))
    A("\n## Dataset / graph statistics\n"); A(GRAPH_STATS.to_markdown(index=False, floatfmt=".3f"))
    A("\n## Class distribution (train subsample) and alpha\n"); A(t3.to_markdown(index=False, floatfmt=".4f"))
    (OUT / "PAPER_NUMBERS.md").write_text("\n".join(L))
    log("wrote PAPER_NUMBERS.md")

-
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision
from torch_geometric.nn import GATv2Conv

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PRETRAINED = os.environ.get("RDD_PRETRAINED", "1") == "1"
IM_MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
IM_STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
log(f"device: {DEVICE} ({GPU_NAME}) | torch {torch.__version__} | torchvision {torchvision.__version__}")

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

# ---- 
class TorchData:
    def __init__(self, ds):
        crops = torch.from_numpy(ds.crops)
        try:
            need = crops.numel()
            free = torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else 0
            self.on_gpu = torch.cuda.is_available() and need < 0.5 * free
        except Exception:
            self.on_gpu = False
        self.crops = crops.to(DEVICE) if self.on_gpu else crops
        self.geo = torch.from_numpy(ds.geo).to(DEVICE); self.y = torch.from_numpy(ds.y).to(DEVICE)
        log(f"crop tensor {tuple(crops.shape)} on {'GPU' if self.on_gpu else 'CPU'}")

TD = TorchData(ds)

def augment(x):
    """per-crop random horizontal flip + brightness/contrast/saturation jitter (+-0.2), x in [0,1]
       (GPU re-implementation of RandomHorizontalFlip(0.5) + ColorJitter(0.2,0.2,0.2) of the first draft)"""
    B = x.size(0); dev = x.device
    flip = torch.rand(B, device=dev) < 0.5
    x = torch.where(flip.view(B, 1, 1, 1), x.flip(3), x)
    r = lambda: 1 + (torch.rand(B, 1, 1, 1, device=dev) * 0.4 - 0.2)
    x = (x * r()).clamp(0, 1)
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    m = gray.mean(dim=(1, 2, 3), keepdim=True)
    x = ((x - m) * r() + m).clamp(0, 1)
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    return ((x - gray) * r() + gray).clamp(0, 1)

def make_batch(img_idx, graphs, train):
    img_idx = np.asarray(img_idx)
    counts, starts = ds.n[img_idx], ds.ptr[img_idx]
    node_idx = np.concatenate([np.arange(s, s + c) for s, c in zip(starts, counts)])
    offs = np.concatenate([[0], np.cumsum(counts)[:-1]])
    ei = np.concatenate([graphs[i][0] + o for i, o in zip(img_idx, offs)], axis=1)
    ea = np.concatenate([graphs[i][1] for i in img_idx], axis=0)
    bidx = np.repeat(np.arange(len(img_idx)), counts)
    ni = torch.from_numpy(node_idx)
    x = TD.crops[ni.to(TD.crops.device)].to(DEVICE).float().div_(255.0)
    if train:
        x = augment(x)
    x = (x - IM_MEAN) / IM_STD
    nid = ni.to(DEVICE)
    return (x, TD.geo[nid], TD.y[nid], torch.from_numpy(ei).to(DEVICE), torch.from_numpy(ea).to(DEVICE),
            torch.from_numpy(bidx).to(DEVICE), node_idx)

# ---- loss: matches Eq.(19)  FL = -alpha_y (1-p_t)^gamma log p_t ----
class FocalLoss(nn.Module):
    def __init__(self, alpha, gamma=2.0, variant="correct"):
        super().__init__()
        self.register_buffer("alpha", torch.as_tensor(alpha, dtype=torch.float32))
        self.gamma, self.variant = gamma, variant
    def forward(self, logits, y):
        ce = F.cross_entropy(logits, y, reduction="none")              # = -log p_t  (UNweighted)
        a = self.alpha[y]
        if self.variant == "legacy":                                    # first-draft code: alpha leaked into p_t
            ce_w = a * ce; pt = torch.exp(-ce_w)                        # -> p_t^alpha instead of p_t
            return ((1 - pt) ** self.gamma * ce_w).mean()
        pt = torch.exp(-ce)
        return (a * (1 - pt) ** self.gamma * ce).mean()

# ---- backbones ----
def make_backbone(name):
    w = "DEFAULT" if PRETRAINED else None
    if name == "resnet18":
        m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if PRETRAINED else None); d = m.fc.in_features; m.fc = nn.Identity()
    elif name == "resnet50":
        m = torchvision.models.resnet50(weights=w); d = m.fc.in_features; m.fc = nn.Identity()
    elif name == "efficientnet_b0":
        m = torchvision.models.efficientnet_b0(weights=w); d = m.classifier[1].in_features; m.classifier = nn.Identity()
    elif name == "convnext_tiny":
        m = torchvision.models.convnext_tiny(weights=w); d = m.classifier[2].in_features; m.classifier[2] = nn.Identity()
    elif name == "vit_s":
        import timm                                                    # pip install timm (optional)
        m = timm.create_model("vit_small_patch16_224", pretrained=PRETRAINED, num_classes=0, img_size=CROP_SIZE); d = m.num_features
    else:
        raise ValueError(name)
    return m, d

class RoadNet(nn.Module):
    """mode: crop | cnn_geo | geo_only | gat | transformer"""
    def __init__(self, mode, backbone="resnet18", use_edge_feat=True, hidden=HIDDEN, heads=HEADS, drop=DROPOUT):
        super().__init__()
        self.mode, self.use_edge_feat = mode, use_edge_feat
        self.freeze_early = (backbone == "resnet18") and mode != "geo_only"
        if mode != "geo_only":
            self.backbone, fdim = make_backbone(backbone)
            if self.freeze_early:           # conv1..layer2 frozen (generic features); layer3, layer4 fine-tuned
                for n_, p in self.backbone.named_parameters():
                    p.requires_grad = ("layer3" in n_) or ("layer4" in n_)
        if mode in ("cnn_geo", "gat", "transformer"):
            self.geo_proj = nn.Linear(5, 16); in_dim = fdim + 16
        elif mode == "crop":
            in_dim = fdim
        if mode in ("crop", "cnn_geo"):
            self.proj = nn.Linear(in_dim, hidden)
        elif mode == "geo_only":
            self.geo_mlp = nn.Sequential(nn.Linear(5, hidden), nn.ELU(), nn.Linear(hidden, hidden), nn.ELU())
        elif mode == "gat":
            ed = 4 if use_edge_feat else None
            self.gat1 = GATv2Conv(in_dim, hidden, heads=heads, edge_dim=ed, dropout=drop)
            self.gat2 = GATv2Conv(hidden * heads, hidden, heads=1, concat=False, edge_dim=ed, dropout=drop)
        elif mode == "transformer":
            self.proj = nn.Linear(in_dim, hidden)
            layer = nn.TransformerEncoderLayer(d_model=hidden, nhead=4, dim_feedforward=2 * hidden, dropout=drop, batch_first=True)
            self.enc = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.cls_head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(drop), nn.Linear(hidden, NUM_CLASSES))

    def train(self, mode=True):
        super().train(mode)
        if mode and self.freeze_early:      # frozen stages must also keep their BatchNorm running statistics fixed
            for m in (self.backbone.conv1, self.backbone.bn1, self.backbone.layer1, self.backbone.layer2):
                m.eval()
        return self

    def forward(self, x, geo, ei, ea, bidx):
        if self.mode == "geo_only":
            h = self.geo_mlp(geo)
        else:
            f = self.backbone(x)
            z = f if self.mode == "crop" else torch.cat([f, F.relu(self.geo_proj(geo))], 1)
            if self.mode in ("crop", "cnn_geo"):
                h = F.elu(self.proj(z))
            elif self.mode == "gat":
                e = ea if self.use_edge_feat else None
                h = F.elu(self.gat1(z, ei, e)); h = F.elu(self.gat2(h, ei, e))
            else:                           # transformer over the instances of each image
                z = self.proj(z); B = int(bidx.max()) + 1
                cnt = torch.bincount(bidx, minlength=B); L = int(cnt.max())
                pos = torch.arange(z.size(0), device=z.device) - (torch.cumsum(cnt, 0) - cnt)[bidx]
                pad = z.new_zeros(B, L, z.size(1)); pad[bidx, pos] = z
                mask = torch.ones(B, L, dtype=torch.bool, device=z.device); mask[bidx, pos] = False
                h = self.enc(pad, src_key_padding_mask=mask)[bidx, pos]
        return self.cls_head(h), h

def count_params(m):
    return sum(p.numel() for p in m.parameters()), sum(p.numel() for p in m.parameters() if p.requires_grad)


@torch.no_grad()
def evaluate(model, img_idx, graphs, loss_fn, bs=32):
    model.eval()
    lg, ys, hs, nodes = [], [], [], []
    for s in range(0, len(img_idx), bs):
        x, geo, y, ei, ea, bidx, nidx = make_batch(img_idx[s:s + bs], graphs, False)
        l, h = model(x, geo, ei, ea, bidx)
        lg.append(l); ys.append(y); hs.append(h.float().cpu()); nodes.append(nidx)
    logits, y = torch.cat(lg), torch.cat(ys)
    probs = F.softmax(logits, 1).cpu().numpy(); yn = y.cpu().numpy(); pred = probs.argmax(1)
    return dict(loss=float(loss_fn(logits, y)), nll=float(F.cross_entropy(logits, y)), probs=probs, y=yn, h=torch.cat(hs).numpy(),
                node_idx=np.concatenate(nodes), acc=float(accuracy_score(yn, pred)),
                macro_f1=float(f1_score(yn, pred, average="macro", labels=list(range(K)), zero_division=0)),
                macro_p=float(metrics_from_cm(np.bincount(yn * K + pred, minlength=K * K).reshape(K, K))["macro_p"]),
                macro_r=float(metrics_from_cm(np.bincount(yn * K + pred, minlength=K * K).reshape(K, K))["macro_r"]),
                ece=ece_score(probs, yn))

def measure_inference(model, graphs, test_idx, n_model=200, n_e2e=30):
    model.eval(); res = {}
    sample = np.asarray(test_idx)[:n_model]
    with torch.no_grad():
        for k in sample[:10]:                                   # warm-up
            model(*make_batch([k], graphs, False)[:6])
        if torch.cuda.is_available(): torch.cuda.synchronize()
        t0 = time.perf_counter()
        for k in sample:
            b = make_batch([k], graphs, False); model(*b[:6])
        if torch.cuda.is_available(): torch.cuda.synchronize()
        res["infer_ms_per_image_model_only"] = 1000 * (time.perf_counter() - t0) / len(sample)
        t0 = time.perf_counter()
        for k in np.asarray(test_idx)[:n_e2e]:                  
            _process_record((ds.paths[k], [tuple(b) for b in ds.boxes[k]]))
            build_graph(ds.boxes[k], ds.W[k], ds.H[k])
            model(*make_batch([k], graphs, False)[:6])
        if torch.cuda.is_available(): torch.cuda.synchronize()
        res["infer_ms_per_image_end_to_end"] = 1000 * (time.perf_counter() - t0) / n_e2e
    return res


def run_experiment(name, seed, cfg, idx_train, idx_val, idx_test, force=False, save_weights=False):
    path = run_path(name, seed)
    if path.with_suffix(".json").exists() and not force:
        log(f"[skip] {name} seed {seed} (already done)"); return
    set_seed(seed); t_start = time.time()
    graphs = get_graphs(cfg.get("tau", TAU), cfg.get("n_full", FULLY_CONNECTED_MAX_N), cfg.get("drop_cols", ()),
                        seed if cfg.get("shuffle_edges") else None)
    labels_tr = ds.y[np.concatenate([np.arange(ds.ptr[k], ds.ptr[k + 1]) for k in idx_train])]
    counts = np.bincount(labels_tr, minlength=K)
    alpha = make_alpha(counts, cfg.get("alpha_mode", "inv"))
    loss_fn = FocalLoss(alpha, cfg.get("gamma", GAMMA), cfg.get("loss_variant", "correct")).to(DEVICE)
    model = RoadNet(cfg["mode"], cfg.get("backbone", "resnet18"), cfg.get("use_edge_feat", True)).to(DEVICE)
    n_tot, n_tr = count_params(model)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.get("lr", LR), weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    rng = np.random.default_rng(seed)
    clean_idx = rng.choice(idx_train, min(1000, len(idx_train)), replace=False)       # fixed train subset, eval mode
    H = {k: [] for k in ["epoch", "train_loss", "train_f1", "trainclean_loss", "trainclean_f1", "val_loss", "val_f1", "val_acc", "val_nll", "val_ece", "lr"]}
    best_f1, best_ep, best_state, bad, stopped = -1.0, 0, None, 0, False
    log(f"\n=== {name} | seed {seed} | train {len(idx_train)} val {len(idx_val)} test {len(idx_test)} imgs | params {n_tr/1e6:.2f}M trainable / {n_tot/1e6:.2f}M | alpha {np.round(alpha, 3)}")
    for ep in range(1, EPOCHS + 1):
        t_ep = time.time(); model.train()
        perm = rng.permutation(idx_train); tl, nn_, preds, ys = 0.0, 0, [], []
        for s in range(0, len(perm), BATCH_SIZE):
            x, geo, y, ei, ea, bidx, _ = make_batch(perm[s:s + BATCH_SIZE], graphs, True)
            opt.zero_grad(set_to_none=True)
            logits, _ = model(x, geo, ei, ea, bidx); loss = loss_fn(logits, y)
            loss.backward(); opt.step()
            tl += loss.item() * len(y); nn_ += len(y); preds.append(logits.argmax(1).cpu().numpy()); ys.append(y.cpu().numpy())
        tr_f1 = f1_score(np.concatenate(ys), np.concatenate(preds), average="macro", zero_division=0)
        lr_now = opt.param_groups[0]["lr"]; sched.step()
        tc = evaluate(model, clean_idx, graphs, loss_fn); va = evaluate(model, idx_val, graphs, loss_fn)
        for k, v in zip(H, [ep, tl / nn_, tr_f1, tc["loss"], tc["macro_f1"], va["loss"], va["macro_f1"], va["acc"], va["nll"], va["ece"], lr_now]):
            H[k].append(float(v))
        log(f"ep {ep:2d} | train {tl / nn_:.4f} f1 {tr_f1:.4f} | train(eval) {tc['loss']:.4f} f1 {tc['macro_f1']:.4f} | val {va['loss']:.4f} f1 {va['macro_f1']:.4f} acc {va['acc']:.4f} ece {va['ece']:.3f} | {time.time() - t_ep:.1f}s")
        if va["macro_f1"] > best_f1:
            best_f1, best_ep, bad = va["macro_f1"], ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                stopped = True; log("Early stopping."); break
    model.load_state_dict(best_state)
    te = evaluate(model, idx_test, graphs, loss_fn); va = evaluate(model, idx_val, graphs, loss_fn)     # TEST: evaluated once, at the val-selected checkpoint
    res = dict(name=name, seed=seed, cfg=cfg, best_epoch=best_ep, epochs_run=len(H["epoch"]), stopped_early=stopped, history=H,
               params_total=n_tot, params_trainable=n_tr, n_train_images=len(idx_train), n_val_images=len(idx_val), n_test_images=len(idx_test),
               alpha=[float(a) for a in alpha], train_seconds=time.time() - t_start, sec_per_epoch=(time.time() - t_start) / len(H["epoch"]), gpu=GPU_NAME,
               test={k: te[k] for k in ["loss", "nll", "acc", "macro_f1", "macro_p", "macro_r", "ece"]},
               val_best={k: va[k] for k in ["loss", "nll", "acc", "macro_f1", "macro_p", "macro_r", "ece"]})
    if name == "full" and seed == MAIN_SEED:
        res.update(measure_inference(model, graphs, idx_test))
    json.dump(res, open(path.with_suffix(".json"), "w"), indent=1)
    np.savez_compressed(path.with_suffix(".npz"), node_idx=te["node_idx"], probs=te["probs"].astype(np.float32), y=te["y"], h=te["h"].astype(np.float32))
    if save_weights or (name == "full" and seed == MAIN_SEED):
        torch.save(best_state, CKPT_DIR / f"best_model_{name}_s{seed}.pt")
    log(f"--> {name} s{seed}: TEST acc {te['acc']:.4f} macroF1 {te['macro_f1']:.4f} (val-best F1 {best_f1:.4f} @ep{best_ep})")
    del model, opt; torch.cuda.empty_cache()


_full = dict(mode="gat", backbone="resnet18", tau=TAU, n_full=FULLY_CONNECTED_MAX_N, alpha_mode="inv", gamma=GAMMA, loss_variant="correct")
CONFIGS = OrderedDict()
CONFIGS["full"] = dict(_full)
ABLATION_NAMES = ["A_cnn_only", "B_cnn_geo_mlp", "C_gat_no_edge_feat", "D_gat_shuffled_edge_feat", "E_gat_self_loops_only",
                  "F1_loo_distance", "F2_loo_angle", "F3_loo_iou", "G_geo_only_mlp", "H_transformer"]
CONFIGS["A_cnn_only"] = dict(_full, mode="crop")
CONFIGS["B_cnn_geo_mlp"] = dict(_full, mode="cnn_geo")
CONFIGS["C_gat_no_edge_feat"] = dict(_full, use_edge_feat=False)
CONFIGS["D_gat_shuffled_edge_feat"] = dict(_full, shuffle_edges=True)
CONFIGS["E_gat_self_loops_only"] = dict(_full, tau=-1.0, n_full=0)
CONFIGS["F1_loo_distance"] = dict(_full, drop_cols=(0,))
CONFIGS["F2_loo_angle"] = dict(_full, drop_cols=(1, 2))
CONFIGS["F3_loo_iou"] = dict(_full, drop_cols=(3,))
CONFIGS["G_geo_only_mlp"] = dict(_full, mode="geo_only")
CONFIGS["H_transformer"] = dict(_full, mode="transformer")
BASELINE_NAMES = ["crop_resnet50", "crop_efficientnet_b0", "crop_convnext_tiny", "crop_vit_s"]
for nm, bb in zip(BASELINE_NAMES, ["resnet50", "efficientnet_b0", "convnext_tiny", "vit_s"]):
    CONFIGS[nm] = dict(_full, mode="crop", backbone=bb)
LOSS_NAMES = ["loss_ce_noalpha", "loss_focal_noalpha", "loss_wce", "loss_sqrt_focal", "loss_legacy_buggy"]
CONFIGS["loss_ce_noalpha"] = dict(_full, alpha_mode="none", gamma=0.0)
CONFIGS["loss_focal_noalpha"] = dict(_full, alpha_mode="none")
CONFIGS["loss_wce"] = dict(_full, gamma=0.0)
CONFIGS["loss_sqrt_focal"] = dict(_full, alpha_mode="sqrt")
CONFIGS["loss_legacy_buggy"] = dict(_full, loss_variant="legacy")
TAU_NAMES = ["tau_0.2_nofull", "tau_0.4_nofull", "tau_0.6_nofull", "tau_complete"]
CONFIGS["tau_0.2_nofull"] = dict(_full, tau=0.2, n_full=0)
CONFIGS["tau_0.4_nofull"] = dict(_full, tau=0.4, n_full=0)
CONFIGS["tau_0.6_nofull"] = dict(_full, tau=0.6, n_full=0)
CONFIGS["tau_complete"] = dict(_full, tau=99.0, n_full=0)

def run_group(names, seeds):
    for nm in names:
        for s in seeds:
            try:
                run_experiment(nm, s, CONFIGS[nm], ds.idx["train"], ds.idx["val"], ds.idx["test"])
            except Exception as e:                       
                log(f"!! {nm} seed {s} failed: {type(e).__name__}: {e}")

def run_lodo():
    """c56: train on six domains, test on the unseen seventh (all its images in train/val/test of the subsample)."""
    for cfg_name in LODO_CONFIGS:
        for d in DOMAIN_ORDER:
            if not (ds.domain == d).any():
                continue
            itr = np.array([k for k in ds.idx["train"] if ds.domain[k] != d]); iva = np.array([k for k in ds.idx["val"] if ds.domain[k] != d])
            ite = np.sort(np.where(ds.domain == d)[0])
            for s in LODO_SEEDS:
                run_experiment(f"lodo__{cfg_name}__{d}", s, CONFIGS[cfg_name], itr, iva, ite)

t_all = time.time()
if RUN_MAIN:
    run_group(["full"], SEEDS)
if RUN_ABLATIONS:
    run_group(ABLATION_NAMES, SEEDS)
if RUN_BASELINES:
    run_group(BASELINE_NAMES, SEEDS)
if RUN_LOSS_ABLATION:
    run_group(LOSS_NAMES, SEEDS)
if RUN_TAU_SENSITIVITY:
    run_group(TAU_NAMES, SEEDS)
if RUN_LODO:
    run_lodo()
log(f"\nall training finished in {(time.time() - t_all) / 60:.1f} min")

