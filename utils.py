"""Shared code used by all notebooks, so every model gets the same data, split and metrics."""
import functools, os, re, json, time, random, shutil, zipfile, hashlib
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T, models
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

SEED, NUM_CLASSES, IMG_SIZE = 42, 104, 224
KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ
INPUT = Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))
PROJECT = Path(os.environ.get("FLOWERS_PROJECT", "/kaggle/working/flowers_project" if KAGGLE else "/content/drive/MyDrive/flowers_project"))
LOCAL = Path(os.environ.get("FLOWERS_LOCAL", str(INPUT) if KAGGLE else "/content/data"))
CKPT, LOGS, FIGS = PROJECT/"checkpoints", PROJECT/"logs", PROJECT/"figures"
for d in (CKPT, LOGS, FIGS): d.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

def restore():
    """Kaggle only: bring split files, logs, figures and BEST checkpoints from attached notebook outputs."""
    if not KAGGLE: return
    shutil.copy(__file__, PROJECT/"utils.py")
    for old in [p for p in INPUT.rglob("flowers_project") if p.is_dir()]:
        for f in [*old.glob("*.json"), *old.glob("logs/*"), *old.glob("figures/*")]:
            dst = PROJECT/f.relative_to(old)
            if not dst.exists(): shutil.copy(f, dst)
        for log in old.glob("logs/*.json"):
            rec = json.loads(log.read_text())
            src = old/rec.get("best_ckpt", "none")
            if rec.get("done") and src.is_file():
                dst = PROJECT/rec["best_ckpt"]; dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists(): shutil.copy(src, dst)
    print("restored runs:", [r["name"] for r in all_runs()])

def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False

@functools.lru_cache(maxsize=None)
def data_root():
    """Unzip the dataset to the fast local disk once, then return the folder holding train/ and test/."""
    def find():
        for p in [LOCAL, *LOCAL.rglob("*")] if LOCAL.exists() else []:
            if p.is_dir() and (p/"train").is_dir() and (p/"test").is_dir(): return p
    if find() is None:
        zips = sorted(PROJECT.glob("*.zip"))
        zips = [z for z in zips if z.name != "submission.zip"]
        assert zips, f"Put the dataset zip (DL_Final_Project.zip) inside {PROJECT}"
        LOCAL.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zips[0]) as z: z.extractall(LOCAL)
    root = find()
    assert root, "Could not find train/ and test/ folders inside the zip"
    return root

def class_names():
    text = (data_root()/"Classes.txt").read_text(encoding="utf-8", errors="ignore")
    quoted = re.findall(r"""'((?:[^'\n]|'(?=\w))+)'|"([^"\n]+)\"""", text)
    names = [a or b for a, b in quoted]
    if len(names) != NUM_CLASSES:  # otherwise one name per line or comma separated
        parts = re.split(r"[\n,]+", text)
        names = [re.sub(r"^\s*\d+\s*[:.\-\t ]\s*", "", p).strip(" \t\r[]'\"") for p in parts]
        names = [n for n in names if n]
    assert len(names) == NUM_CLASSES, f"Parsed {len(names)} names from Classes.txt, expected 104. Open the file and check."
    return names

def scan(split):
    """List (relative_path, label). Folder name '0'..'103' IS the label index."""
    root = data_root(); base = root/split
    dirs = sorted([d for d in base.iterdir() if d.is_dir() and d.name.isdigit()], key=lambda d: int(d.name))
    assert dirs, f"{base} has no numbered class folders, so it has no labels. Ask your TA about the test labels."
    return [(f.relative_to(root).as_posix(), int(d.name)) for d in dirs for f in sorted(d.iterdir())
            if f.suffix.lower() in {".png", ".jpg", ".jpeg"}]

def load_splits():
    path = PROJECT/"splits.json"
    if not path.exists():
        items = scan("train")
        counts = pd.Series([y for _, y in items]).value_counts()
        strat = [y for _, y in items] if counts.min() >= 2 else None
        tr, va = train_test_split(items, test_size=0.2, random_state=SEED, stratify=strat)
        path.write_text(json.dumps({"seed": SEED, "train": tr, "val": va, "test": scan("test")}))
    return json.loads(path.read_text())

def load_image(rel_path):
    return Image.open(data_root()/rel_path).convert("RGB")

def norm_stats(arch):
    if arch != "custom": return IMAGENET
    s = json.loads((PROJECT/"custom_stats.json").read_text()); return s["mean"], s["std"]

def get_transform(arch, augment=False):
    mean, std = norm_stats(arch)
    if augment:
        head = [T.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0)), T.RandomHorizontalFlip(),
                T.RandomRotation(20), T.ColorJitter(0.2, 0.2, 0.2, 0.02)]
    else:
        head = [T.Resize((IMG_SIZE, IMG_SIZE))]
    return T.Compose(head + [T.ToTensor(), T.Normalize(mean, std)])

class Flowers(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf, self.root = items, tf, data_root()
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        p, y = self.items[i]
        return self.tf(Image.open(self.root/p).convert("RGB")), y

def loader(items, arch, augment=False, shuffle=False, bs=64):
    return DataLoader(Flowers(items, get_transform(arch, augment)), batch_size=bs, shuffle=shuffle,
                      num_workers=2, pin_memory=DEVICE == "cuda",
                      generator=torch.Generator().manual_seed(SEED))

# ---------- models ----------
class CustomCNN(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256), block(256, 512))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(512, NUM_CLASSES))
    def forward(self, x): return self.head(self.features(x))

def build(arch, pretrained=True, dropout=0.3):
    if arch == "custom": return CustomCNN(dropout)
    if arch == "vgg":
        m = models.vgg16_bn(weights=models.VGG16_BN_Weights.IMAGENET1K_V1 if pretrained else None)
        # Smaller head than the original 4096-4096: far fewer parameters and much smaller checkpoints
        m.classifier = nn.Sequential(nn.Linear(512*7*7, 512), nn.ReLU(inplace=True), nn.Dropout(0.4),
                                     nn.Linear(512, NUM_CLASSES))
    elif arch == "resnet":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
    elif arch == "googlenet":
        if pretrained:
            m = models.googlenet(weights=models.GoogLeNet_Weights.IMAGENET1K_V1)
        else:
            m = models.googlenet(weights=None, aux_logits=False, init_weights=True, transform_input=True)
        m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
    else:
        raise ValueError(arch)
    return m

def head_of(m, arch): return m.classifier if arch == "vgg" else m.fc

def set_trainable(m, arch, stage):
    """stage 'frozen': only the new head. stage 'finetune': head + last convolutional stage."""
    for p in m.parameters(): p.requires_grad = False
    mods = [head_of(m, arch)]
    if stage == "finetune":
        mods += {"vgg": lambda: [m.features[34:]], "resnet": lambda: [m.layer4],
                 "googlenet": lambda: [m.inception5a, m.inception5b]}[arch]()
    for mod in mods:
        for p in mod.parameters(): p.requires_grad = True

def freeze_bn(model):
    # A frozen BatchNorm layer must also keep its running statistics unchanged
    for mod in model.modules():
        if isinstance(mod, nn.BatchNorm2d) and not mod.weight.requires_grad: mod.eval()

# ---------- training ----------
def run_epoch(model, dl, opt=None, scaler=None):
    train = opt is not None
    model.train(train)
    if train: freeze_bn(model)
    loss_fn = nn.CrossEntropyLoss()
    total, preds, ys = 0.0, [], []
    for x, y in dl:
        x, y = x.to(DEVICE), y.to(DEVICE)
        with torch.set_grad_enabled(train), torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            out = model(x); loss = loss_fn(out, y)
        if train:
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        total += loss.item()*len(y); preds += out.argmax(1).tolist(); ys += y.tolist()
    return (total/len(ys), accuracy_score(ys, preds),
            f1_score(ys, preds, labels=range(NUM_CLASSES), average="macro", zero_division=0))

def train(name, model, arch, splits, lr, wd=1e-4, epochs=10, augment=True, bs=64, stage="scratch", extra=None):
    """Train, save a checkpoint after EVERY epoch, remember the best one by validation macro-F1.
    A finished run is skipped if you run the cell again after a Colab disconnect."""
    log = LOGS/f"{name}.json"
    if log.exists():
        rec = json.loads(log.read_text())
        if rec["done"]:
            print(name, "already finished, skipping"); return rec
    set_seed()
    model.to(DEVICE)
    tr = loader(splits["train"], arch, augment, True, bs); va = loader(splits["val"], arch, False, False, bs)
    if stage == "finetune":   # small LR for pretrained layers, 10x larger for the head
        head = list(head_of(model, arch).parameters()); ids = {id(p) for p in head}
        body = [p for p in model.parameters() if p.requires_grad and id(p) not in ids]
        groups = [{"params": body, "lr": lr}, {"params": head, "lr": lr*10}]
    else:
        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr}]
    opt = torch.optim.AdamW(groups, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")
    (CKPT/name).mkdir(exist_ok=True)
    rec = {"name": name, "arch": arch, "stage": stage, "lr": lr, "wd": wd, "epochs": epochs,
           "augment": augment, "batch_size": bs, "seed": SEED, **(extra or {}),
           "history": [], "best_val_f1": -1, "done": False}
    for ep in range(1, epochs+1):
        t = time.time()
        a = run_epoch(model, tr, opt, scaler); b = run_epoch(model, va); sched.step()
        row = dict(epoch=ep, train_loss=a[0], train_acc=a[1], train_f1=a[2],
                   val_loss=b[0], val_acc=b[1], val_f1=b[2], seconds=time.time()-t)
        path = CKPT/name/f"epoch_{ep:02d}.pt"
        torch.save(model.state_dict(), path)
        rec["history"].append(row)
        if b[2] > rec["best_val_f1"]:
            rec.update(best_val_f1=b[2], best_val_acc=b[1], best_epoch=ep,
                       best_ckpt=path.relative_to(PROJECT).as_posix())
        rec["train_seconds"] = sum(r["seconds"] for r in rec["history"])
        rec["done"] = ep == epochs
        log.write_text(json.dumps(rec, indent=2))
        print(f"{name} {ep}/{epochs} loss {a[0]:.3f}/{b[0]:.3f} acc {a[1]:.3f}/{b[1]:.3f} f1 {b[2]:.3f} {row['seconds']:.0f}s")
    return rec

def all_runs():
    return [r for r in (json.loads(p.read_text()) for p in sorted(LOGS.glob("*.json"))) if r.get("done")]

def best_run(arch):
    runs = [r for r in all_runs() if r["arch"] == arch]
    assert runs, f"No finished runs for {arch}"
    return max(runs, key=lambda r: r["best_val_f1"])

def load_best(arch):
    r = best_run(arch)
    m = build(arch, pretrained=False, dropout=r.get("dropout", 0.3))
    m.load_state_dict(torch.load(PROJECT/r["best_ckpt"], map_location="cpu"))
    return m.to(DEVICE).eval()

@torch.inference_mode()
def predict_proba(model, arch, items):
    return np.concatenate([model(x.to(DEVICE)).softmax(1).cpu().numpy() for x, _ in loader(items, arch)])

@torch.inference_mode()
def latency_ms(model, arch, items, n=200):
    """Seconds per single image (load + preprocess + forward, batch size 1), the same way Qwen is timed."""
    tf = get_transform(arch); sample = random.Random(SEED).sample(items, min(n, len(items)))
    model(tf(load_image(sample[0][0]))[None].to(DEVICE))  # warm-up
    if DEVICE == "cuda": torch.cuda.synchronize()
    t = time.perf_counter()
    for p, _ in sample:
        model(tf(load_image(p))[None].to(DEVICE)).argmax().item()
    return (time.perf_counter()-t)/len(sample)*1000

def scores(y, pred):
    return {"accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, labels=range(NUM_CLASSES), average="macro", zero_division=0)}
