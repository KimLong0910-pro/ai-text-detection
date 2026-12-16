# -*- coding: utf-8 -*-
"""
MÔ HÌNH 1 – PHÂN LOẠI NGƯỜI / AI – XLM-R   (bộ 10k, MacBook M4 Pro – giới hạn ~16GB)
Cấu hình GIỐNG HỆT bản PhoBERT (train1_phanloai.py) -> so sánh công bằng. Khác duy nhất:
  - mô hình FacebookAI/xlm-roberta-base
  - KHÔNG tách từ underthesea (XLM-R tự chia từ)
  - MAX_LEN 192 (XLM-R chia tiếng Việt thành nhiều token hơn PhoBERT)
Train:  goc + AI sạch (KHÔNG có bài tấn công). Cùng chủ đề, cân bằng 1:1, chia theo bài gốc.

Nâng cấp so với bản 2k:
  1. Chạy nhiều SEED:  python train1_phanloai.py 42   /  123  /  2024   -> lấy trung bình ± độ lệch
  2. Tăng dữ liệu train: mỗi bài thêm 1 "cửa sổ" 90 từ ở vị trí ngẫu nhiên (ngoài 90 từ đầu)
     -> mô hình học VĂN PHONG, không học "câu mở bài"
  3. Label smoothing 0.1 -> mô hình bớt "quá tự tin", giảm overfit
  4. Chọn mô hình tốt nhất theo AUROC (ổn định hơn F1 ở ngưỡng 0.5)
  5. Hiệu chỉnh xác suất (temperature scaling) trên tập val -> ECE thấp hơn
  6. Chọn NGƯỠNG trên tập val sao cho nghi oan <= 2% -> báo cáo thêm kết quả ở ngưỡng này
  7. Lưu kết quả mỗi seed ra results/model1_seed{SEED}.json để tổng hợp làm bảng

Cài (1 lần): pip install torch transformers datasets scikit-learn pandas accelerate sentencepiece
Chạy:        caffeinate -i python train1_xlmr.py 42   (rồi 123, 2024)
"""

# %% ============================================================
# CELL 1: Cấu hình
# ================================================================
import os, sys
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.85"   # chặn trên ~16GB
os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"]  = "0.7"    # phải nhỏ hơn số ở trên
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json, random, re, collections
import numpy as np

# DATA        = "data/processed"
# FILE_HUMAN  = f"{DATA}/goc_2k.jsonl"
# FILE_AI     = f"{DATA}/AI_2k.jsonl"
# FILE_ATTACK = f"{DATA}/AIattack_2k.jsonl"

DATA        = "data/processed"
FILE_HUMAN  = f"{DATA}/goc_10k.jsonl"
FILE_AI     = f"{DATA}/AI_10k.jsonl"
FILE_ATTACK = f"{DATA}/AIattack_10k.jsonl"

CUT_WORDS   = 90            # GIỐNG kiem_tra_meo.py
AUG_WINDOW  = True          # thêm 1 cửa sổ 90 từ ngẫu nhiên / bài vào tập TRAIN
TARGET_FPR  = 0.02          # ngưỡng chọn trên val sao cho nghi oan <= 2%

MODEL_NAME  = "FacebookAI/xlm-roberta-base"   # KHÔNG cần tách từ
MAX_LEN     = 192
BATCH       = 16            # nếu "out of memory": BATCH=8, GRAD_ACC=4
GRAD_ACC    = 2             # batch hiệu dụng = 32
EVAL_BATCH  = 32
EPOCHS      = 5             # có early stopping
LR          = 2e-5
WARMUP      = 0.1
WEIGHT_DECAY= 0.01
LABEL_SMOOTH= 0.1
SPLIT_SEED  = 42            # cách CHIA TẬP cố định cho mọi seed -> so sánh công bằng
SEED        = int(sys.argv[1]) if len(sys.argv) > 1 else 42   # seed KHỞI TẠO mô hình (đổi mỗi lần chạy)
OUTPUT_DIR  = f"models/XLM/train1/out_xlmr_model1_seed{SEED}"
os.makedirs("results", exist_ok=True)

random.seed(SEED); np.random.seed(SEED)
print(f"===== MÔ HÌNH 1 (XLM-R) | SEED {SEED} =====")


# %% ============================================================
# CELL 2: Chuẩn hóa + đọc dữ liệu, ghép theo bài gốc
# ================================================================
def norm(t):                                   # GIỐNG kiem_tra_meo.py
    t = t.replace("…", "...")
    t = re.sub(r"\.{2,}", ".", t)
    t = t.replace(";", ",")
    t = re.sub(r"[()\[\]]", "", t)
    t = re.sub(r"[“”]", '"', t)
    t = re.sub(r"\s*-\s*", " - ", t)
    return re.sub(r"\s+", " ", t).strip()

cut  = lambda t: " ".join(norm(t).split()[:CUT_WORDS])
read = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

def random_window(t, rng):
    """Cửa sổ 90 từ bắt đầu ở đầu một câu ngẫu nhiên (không phải câu đầu). None nếu bài quá ngắn."""
    w = norm(t).split()
    if len(w) < CUT_WORDS + 15: return None
    starts = [i + 1 for i, x in enumerate(w[:-CUT_WORDS]) if x[-1:] in ".!?" and i + 1 >= 8]
    if not starts: return None
    s = rng.choice(starts)
    return " ".join(w[s:s + CUT_WORDS])

human  = {r["id"]: r for r in read(FILE_HUMAN)}
ai     = {r["parent_id"]: r for r in read(FILE_AI)}
attack = collections.defaultdict(list)
for r in read(FILE_ATTACK):
    attack[r["parent_id"]].append(r)

parents = sorted(p for p in human if p in ai)
print(f"Số bài gốc dùng được: {len(parents)}")

data = []
for p in parents:
    data.append({"group": p, "full": human[p]["text"], "label": 0, "kind": "người", "llm": "human"})
    data.append({"group": p, "full": ai[p]["text"],    "label": 1, "kind": "AI sạch", "llm": ai[p]["llm"]})
for d in data:
    d["raw"] = cut(d["full"])


# %% ============================================================
# CELL 3: Chia train/val/test THEO BÀI GỐC (70/15/15) – cố định bằng SPLIT_SEED
# ================================================================
from sklearn.model_selection import GroupShuffleSplit

groups = [d["group"] for d in data]
idx = np.arange(len(data))
tr_idx, tmp_idx = next(GroupShuffleSplit(1, test_size=0.3, random_state=SPLIT_SEED).split(idx, groups=groups))
va_rel, te_rel  = next(GroupShuffleSplit(1, test_size=0.5, random_state=SPLIT_SEED).split(
                       tmp_idx, groups=[groups[i] for i in tmp_idx]))
va_idx, te_idx = tmp_idx[va_rel], tmp_idx[te_rel]
test_groups = {groups[i] for i in te_idx}

train = [data[i] for i in tr_idx]; val = [data[i] for i in va_idx]; test = [data[i] for i in te_idx]

# Tăng dữ liệu: thêm cửa sổ ngẫu nhiên CHỈ cho tập train (val/test giữ nguyên 90 từ đầu)
#   Chỉ thêm khi CẢ bài người lẫn bài AI cùng gốc đều cắt được cửa sổ -> giữ cân bằng 1:1
#   (nếu không, cửa sổ AI nhiều hơn -> mô hình học mẹo "bắt đầu giữa bài = AI")
if AUG_WINDOW:
    rng = random.Random(SEED); extra = []
    by_group = collections.defaultdict(dict)
    for d in train: by_group[d["group"]][d["label"]] = d
    for g, pair in by_group.items():
        if len(pair) < 2: continue
        wh, wa = random_window(pair[0]["full"], rng), random_window(pair[1]["full"], rng)
        if wh and wa:
            extra.append({**pair[0], "raw": wh, "kind": "người (cửa sổ)"})
            extra.append({**pair[1], "raw": wa, "kind": "AI sạch (cửa sổ)"})
    train = train + extra
    print(f"Thêm {len(extra)} cửa sổ ngẫu nhiên vào train "
          f"(người {sum(e['label'] == 0 for e in extra)}, AI {sum(e['label'] == 1 for e in extra)})")

# Bộ thử tấn công: bài AI thuộc tập test + các bản bị tấn công của nó
robust = []
for p in test_groups:
    a = ai[p]
    robust.append({"raw": cut(a["text"]), "label": 1, "kind": "AI sạch", "llm": a["llm"]})
    for k in attack.get(a["id"], []):
        name = k["attack"] + (f" ({k['version']})" if "version" in k else "")
        robust.append({"raw": cut(k["text"]), "label": 1, "kind": name, "llm": a["llm"]})

for n, s_ in [("Train", train), ("Val", val), ("Test", test)]:
    print(f"{n}: {len(s_)} mẫu (AI {sum(x['label'] for x in s_)})")
print(f"Bộ test độ bền: {len(robust)} mẫu AI")


# %% ============================================================
# CELL 4: XLM-R KHÔNG cần tách từ -> dùng thẳng văn bản đã chuẩn hóa
# ================================================================
for d in train + val + test + robust:
    d["text"] = d["raw"]


# %% ============================================================
# CELL 5: Tokenize
# ================================================================
from datasets import Dataset
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tok = lambda b: tokenizer(b["text"], truncation=True, max_length=MAX_LEN)
mk  = lambda rows: Dataset.from_list([{"text": r["text"], "label": r["label"]} for r in rows]).map(tok, batched=True)
ds_train, ds_val, ds_test, ds_rob = mk(train), mk(val), mk(test), mk(robust)

lens = [len(x) for x in ds_train["input_ids"]]
print(f"Độ dài token: TB {np.mean(lens):.0f}, max {max(lens)} | bị cắt: {sum(l >= MAX_LEN for l in lens)}/{len(lens)}")


# %% ============================================================
# CELL 6: Metric
# ================================================================
import torch
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve)

def tpr_at_fpr(y, p, target=0.01):
    fpr, tpr, _ = roc_curve(y, p)
    ok = fpr <= target
    return float(tpr[ok].max()) if ok.any() else 0.0

def ece(y, p, n_bins=10):
    conf = np.where(p >= 0.5, p, 1 - p); pred = (p >= 0.5).astype(int)
    bins = np.linspace(0.5, 1.0, n_bins + 1); e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)

def all_metrics(y, p, thr=0.5):
    y, p = np.asarray(y), np.asarray(p); pred = (p >= thr).astype(int)
    return {"accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "auroc": roc_auc_score(y, p),
            "tpr@1%fpr": tpr_at_fpr(y, p),
            "fpr_nghi_oan": float(pred[y == 0].mean()),
            "ece": ece(y, p)}

def compute_metrics(ev):
    logits, y = ev
    return all_metrics(y, torch.softmax(torch.tensor(logits), -1)[:, 1].numpy())

def logits_of(ds):
    return torch.tensor(trainer.predict(ds).predictions).float()

def prob(logits, T=1.0):
    return torch.softmax(logits / T, -1)[:, 1].numpy()


# %% ============================================================
# CELL 7: Huấn luyện
# ================================================================
from transformers import (AutoModelForSequenceClassification, TrainingArguments, Trainer,
                          DataCollatorWithPadding, EarlyStoppingCallback, TrainerCallback, set_seed)

class ClearMPSCache(TrainerCallback):
    def on_step_end(self, args, state, control, **kw):
        if state.global_step % 50 == 0 and torch.backends.mps.is_available(): torch.mps.empty_cache()
    def on_evaluate(self, args, state, control, **kw):
        if torch.backends.mps.is_available(): torch.mps.empty_cache()

set_seed(SEED)
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print("Thiết bị:", dev)

model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
steps_per_epoch = int(np.ceil(len(ds_train) / (BATCH * GRAD_ACC)))

args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    learning_rate=LR,
    per_device_train_batch_size=BATCH,
    per_device_eval_batch_size=EVAL_BATCH,
    gradient_accumulation_steps=GRAD_ACC,
    num_train_epochs=EPOCHS,
    warmup_steps=int(WARMUP * steps_per_epoch * EPOCHS),
    weight_decay=WEIGHT_DECAY,
    label_smoothing_factor=LABEL_SMOOTH,
    max_grad_norm=1.0,
    fp16=(dev == "cuda"),
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="auroc",
    save_total_limit=1,
    logging_steps=20,
    seed=SEED,
    report_to="none",
    dataloader_pin_memory=False,
    dataloader_num_workers=0,
)

trainer = Trainer(model=model, args=args, train_dataset=ds_train, eval_dataset=ds_val,
                  processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer),
                  compute_metrics=compute_metrics,
                  callbacks=[EarlyStoppingCallback(early_stopping_patience=2), ClearMPSCache()])
trainer.train()


# %% ============================================================
# CELL 8: Hiệu chỉnh xác suất + chọn ngưỡng trên VAL (không nhìn test)
# ================================================================
y_va = np.array([d["label"] for d in val]);  L_va = logits_of(ds_val)
y_te = np.array([d["label"] for d in test]); L_te = logits_of(ds_test)

# Temperature scaling: tìm T làm log-loss trên val nhỏ nhất
best_T, best_nll = 1.0, 1e9
for T in np.arange(0.5, 5.01, 0.05):
    nll = torch.nn.functional.cross_entropy(L_va / T, torch.tensor(y_va)).item()
    if nll < best_nll: best_T, best_nll = float(T), nll
p_va, p_te = prob(L_va, best_T), prob(L_te, best_T)

# Ngưỡng: nhỏ nhất sao cho tỉ lệ nghi oan trên VAL <= TARGET_FPR
cands = np.unique(p_va[y_va == 0])
thr = next((float(t) for t in np.sort(np.append(cands, 0.5)) if (p_va[y_va == 0] >= t).mean() <= TARGET_FPR), 0.5)
thr = max(thr, 0.5)
print(f"Temperature T = {best_T:.2f} | Ngưỡng chọn trên val (nghi oan <= {TARGET_FPR:.0%}): {thr:.3f}")


# %% ============================================================
# CELL 9: Kết quả TEST + overfit + so với TF-IDF
# ================================================================
import pandas as pd

m_raw = all_metrics(y_te, prob(L_te, 1.0))           # trước hiệu chỉnh, ngưỡng 0.5
m_cal = all_metrics(y_te, p_te)                      # sau hiệu chỉnh, ngưỡng 0.5
m_thr = all_metrics(y_te, p_te, thr)                 # sau hiệu chỉnh, ngưỡng chọn trên val
y_tr = np.array([d["label"] for d in train]); m_tr = all_metrics(y_tr, prob(logits_of(ds_train), best_T))

print(f"\n===== KẾT QUẢ – MÔ HÌNH 1 XLM-R (seed {SEED}) =====")
print(f"{'metric':<14}{'train':>9}{'test':>9}{'test+T':>9}{'test+ngưỡng':>13}")
for k in m_raw:
    print(f"{k:<14}{m_tr[k]:>9.4f}{m_raw[k]:>9.4f}{m_cal[k]:>9.4f}{m_thr[k]:>13.4f}")
gap = m_tr["auroc"] - m_cal["auroc"]
print(f"\nChênh AUROC train - test = {gap:.4f} | chênh F1 = {m_tr['f1'] - m_cal['f1']:.4f} ->",
      "OVERFIT" if m_tr["f1"] - m_cal["f1"] > 0.05 else "ổn")

log = pd.DataFrame(trainer.state.log_history)
print("\nLoss theo epoch:")
print(log.groupby("epoch")[["loss", "eval_loss", "eval_auroc", "eval_f1"]].last().round(4))

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
lr_ = LogisticRegression(max_iter=3000, C=4).fit(vec.fit_transform([d["raw"] for d in train]), y_tr)
m_tf = all_metrics(y_te, lr_.predict_proba(vec.transform([d["raw"] for d in test]))[:, 1])
print(f"\nTF-IDF trên cùng test: F1 {m_tf['f1']:.4f} | AUROC {m_tf['auroc']:.4f} | nghi oan {m_tf['fpr_nghi_oan']:.4f}")


# %% ============================================================
# CELL 10: Độ bền trước tấn công + theo LLM + bài bị nghi oan
# ================================================================
p_rob = prob(logits_of(ds_rob), best_T)
df = pd.DataFrame({"kind": [r["kind"] for r in robust], "llm": [r["llm"] for r in robust], "p_ai": p_rob})
rob = df.groupby("kind").agg(so_mau=("p_ai", "size"),
                             recall_05=("p_ai", lambda x: (x >= 0.5).mean()),
                             recall_nguong=("p_ai", lambda x: (x >= thr).mean()))
rob["giam_so_voi_AI_sach"] = rob.loc["AI sạch", "recall_nguong"] - rob["recall_nguong"]
print("\nTỉ lệ bắt được AI theo kiểu tấn công:")
print(rob.sort_values("recall_nguong", ascending=False).round(3))
print("\nTheo LLM sinh bài (ngưỡng chọn):")
print(df.groupby("llm").p_ai.apply(lambda x: (x >= thr).mean()).round(3))

nghi_oan = [(d["raw"][:120], p) for d, p in zip(test, p_te) if d["label"] == 0 and p >= thr]
print(f"\nSố bài NGƯỜI bị nghi oan (ngưỡng chọn): {len(nghi_oan)}/{int((y_te == 0).sum())}")
for t, p in sorted(nghi_oan, key=lambda x: -x[1])[:5]:
    print(f"  p_AI={p:.2f} | {t}...")


# %% ============================================================
# CELL 11: Lưu
# ================================================================
trainer.save_model(f"{OUTPUT_DIR}/best_model"); tokenizer.save_pretrained(f"{OUTPUT_DIR}/best_model")
pd.DataFrame({"text": [d["raw"] for d in test], "label": y_te, "p_ai": p_te}).to_csv(
    f"{OUTPUT_DIR}/test_predictions.csv", index=False)
df.to_csv(f"{OUTPUT_DIR}/robust_predictions.csv", index=False)
json.dump({"seed": SEED, "T": best_T, "thr": thr, "test_05": m_cal, "test_thr": m_thr, "train": m_tr,
           "tfidf": m_tf, "robust": rob.reset_index().to_dict("records")},
          open(f"results/xlmr_model1_seed{SEED}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"\nĐã lưu mô hình vào {OUTPUT_DIR}/ và kết quả vào results/xlmr_model1_seed{SEED}.json")

# %% ============================================================
# VẼ ĐỒ THỊ ĐỒNG BỘ (PNG + HTML): LOSS, VALIDATION TỔNG HỢP & TẤN CÔNG (XLM-R)
# ================================================================
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from scipy.interpolate import PchipInterpolator
import plotly.graph_objects as go
from plotly.subplots import make_subplots

os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. Tạo sẵn 2 thư mục con ngay đầu CELL 10
IMG_DIR = f"{OUTPUT_DIR}/image"
HTML_DIR = f"{OUTPUT_DIR}/html"
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(HTML_DIR, exist_ok=True)

IS_M1 = "train1" in OUTPUT_DIR
MODEL_TITLE = f"XLM-R {'Model 1' if IS_M1 else 'Model 2'} (Seed {SEED})"
RECALL_COL = "recall_nguong" if IS_M1 else "recall"
BAR_COLOR_ATTACK = "#f59e0b" if IS_M1 else "#10b981"

tr_raw = log[log["loss"].notna()].copy()
tr_raw["epoch_int"] = np.ceil(tr_raw["epoch"]).astype(int)
tr_ep = tr_raw.groupby("epoch_int", as_index=False)["loss"].mean()

va_ep = log[log["eval_loss"].notna()].copy()
va_ep["epoch_int"] = np.round(va_ep["epoch"]).astype(int)

def smooth_xy(x, y, n=200):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3:
        return x, y
    xs = np.linspace(x.min(), x.max(), n)
    ys = PchipInterpolator(x, y)(xs)
    return xs, ys

def style_ax(ax, title, xlabel, ylabel):
    ax.set_facecolor("#ffffff")
    ax.set_title(title, fontsize=11.5, fontweight="bold", color="#1e293b", pad=12)
    ax.set_xlabel(xlabel, fontsize=10, color="#475569", labelpad=6)
    ax.set_ylabel(ylabel, fontsize=10, color="#475569", labelpad=6)
    ax.tick_params(colors="#64748b", labelsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#cbd5e1")
        ax.spines[sp].set_linewidth(0.9)
    ax.grid(True, linestyle="--", linewidth=0.75, color="#cbd5e1", alpha=0.6)

def draw_top_rounded_bar(ax, x, h, width=0.46, color="#3b82f6", r_px=9):
    if h <= 0:
        return
    x0, x1 = x - width / 2, x + width / 2
    p0 = ax.transData.transform((x0, 0))
    p1 = ax.transData.transform((x1, h))
    w_px, h_px = p1[0] - p0[0], p1[1] - p0[1]
    r = min(r_px, w_px / 2.0, h_px / 2.0)
    dx = (x1 - x0) * (r / w_px) if w_px > 0 else 0
    dy = h * (r / h_px) if h_px > 0 else 0
    verts = [(x0, 0), (x0, h - dy), (x0, h), (x0 + dx, h), (x1 - dx, h), (x1, h), (x1, h - dy), (x1, 0), (x0, 0)]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), facecolor=color, edgecolor="none", alpha=0.92, zorder=3))

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

# 1. Train vs Eval Loss & Eval F1/AUROC
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=160)
fig.patch.set_facecolor("#f8fafc")

xs, ys = smooth_xy(tr_ep["epoch_int"], tr_ep["loss"])
ax1.plot(xs, ys, color="#3b82f6", lw=2.6, alpha=0.9)
ax1.plot(tr_ep["epoch_int"], tr_ep["loss"], linestyle="None", marker="o", markersize=8.5,
         markerfacecolor="#2563eb", markeredgecolor="#ffffff", markeredgewidth=1.8, label="Train Loss (TB epoch)", zorder=4)

xs, ys = smooth_xy(va_ep["epoch_int"], va_ep["eval_loss"])
ax1.plot(xs, ys, color="#f97316", lw=2.6, alpha=0.9)
ax1.plot(va_ep["epoch_int"], va_ep["eval_loss"], linestyle="None", marker="s", markersize=8.5,
         markerfacecolor="#ea580c", markeredgecolor="#ffffff", markeredgewidth=1.8, label="Eval Loss (cuối epoch)", zorder=4)

style_ax(ax1, f"{MODEL_TITLE} – Train vs Eval Loss", "Epoch", "Loss")
ax1.set_xticks(va_ep["epoch_int"])
ax1.set_ylim(bottom=0)
ax1.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=9)

xs, ys = smooth_xy(va_ep["epoch_int"], va_ep["eval_f1"])
ax2.plot(xs, ys, color="#10b981", lw=2.6, alpha=0.95)
ax2.fill_between(xs, 0, ys, color="#10b981", alpha=0.08)
ax2.plot(va_ep["epoch_int"], va_ep["eval_f1"], linestyle="None", marker="o", markersize=8.5,
         markerfacecolor="#059669", markeredgecolor="#ffffff", markeredgewidth=1.8, label="Eval F1", zorder=4)
for x, y in zip(va_ep["epoch_int"], va_ep["eval_f1"]):
    ax2.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 9),
                 ha="center", fontsize=8.5, fontweight="bold", color="#065f46")

style_ax(ax2, f"{MODEL_TITLE} – Eval F1 qua từng Epoch", "Epoch", "F1 Score")
ax2.set_xticks(va_ep["epoch_int"])
ax2.set_ylim(0, 1.10)
ax2.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=9, loc="lower right")

plt.tight_layout(pad=1.8)
plt.savefig(f"{IMG_DIR}/Do_Thi_Train.png", dpi=160, facecolor=fig.get_facecolor())
plt.close()

fig_html = make_subplots(rows=1, cols=2, subplot_titles=(f"{MODEL_TITLE} – Train vs Eval Loss", f"{MODEL_TITLE} – Eval F1 qua từng Epoch"))
fig_html.add_trace(go.Scatter(x=tr_ep["epoch_int"], y=tr_ep["loss"], mode="lines+markers", name="Train Loss (TB epoch)",
                              line=dict(color="#3b82f6", width=3, shape="spline", smoothing=0.8),
                              marker=dict(size=10, color="#2563eb", line=dict(color="#ffffff", width=2))), row=1, col=1)
fig_html.add_trace(go.Scatter(x=va_ep["epoch_int"], y=va_ep["eval_loss"], mode="lines+markers", name="Eval Loss (cuối epoch)",
                              line=dict(color="#f97316", width=3, shape="spline", smoothing=0.8),
                              marker=dict(symbol="square", size=10, color="#ea580c", line=dict(color="#ffffff", width=2))), row=1, col=1)
fig_html.add_trace(go.Scatter(x=va_ep["epoch_int"], y=va_ep["eval_f1"], mode="lines+markers+text", name="Eval F1",
                              text=[f"{v:.3f}" for v in va_ep["eval_f1"]], textposition="top center",
                              line=dict(color="#10b981", width=3, shape="spline", smoothing=0.8),
                              fill="tozeroy", fillcolor="rgba(16, 185, 129, 0.08)",
                              marker=dict(size=10, color="#059669", line=dict(color="#ffffff", width=2))), row=1, col=2)
fig_html.update_xaxes(title_text="Epoch", dtick=1, gridcolor="#e2e8f0")
fig_html.update_yaxes(title_text="Loss", rangemode="tozero", gridcolor="#e2e8f0", row=1, col=1)
fig_html.update_yaxes(title_text="F1 Score", range=[0, 1.10], gridcolor="#e2e8f0", row=1, col=2)
fig_html.update_layout(template="plotly_white", hovermode="x unified", height=460, paper_bgcolor="#f8fafc", plot_bgcolor="#ffffff",
                       legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1))
fig_html.write_html(f"{HTML_DIR}/Do_Thi_Train.html", include_plotlyjs="cdn")

# 2. Biểu đồ tổng hợp các chỉ số Validation
val_pos_metrics = [
    ("eval_accuracy", "Accuracy", "#2563eb", "o"),
    ("eval_precision", "Precision", "#0891b2", "s"),
    ("eval_recall", "Recall", "#d97706", "^"),
    ("eval_f1", "F1 Score", "#059669", "D"),
    ("eval_auroc", "AUROC", "#7c3aed", "P"),
    ("eval_tpr@1%fpr", "TPR @ 1% FPR", "#db2777", "v"),
]
val_err_metrics = [
    ("eval_fpr_nghi_oan", "FPR (Nghi oan)", "#dc2626", "o"),
    ("eval_ece", "ECE (Sai số hiệu chỉnh)", "#ea580c", "s"),
]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=160)
fig.patch.set_facecolor("#f8fafc")

for col_name, label, color, mk_style in val_pos_metrics:
    if col_name in va_ep.columns:
        xs, ys = smooth_xy(va_ep["epoch_int"], va_ep[col_name])
        ax1.plot(xs, ys, color=color, lw=2.2, alpha=0.88)
        ax1.plot(va_ep["epoch_int"], va_ep[col_name], linestyle="None", marker=mk_style, markersize=7.5,
                 markerfacecolor=color, markeredgecolor="#ffffff", markeredgewidth=1.5, label=label, zorder=4)

style_ax(ax1, f"{MODEL_TITLE} – Chỉ số Validation (Càng cao càng tốt)", "Epoch", "Giá trị (0 – 1)")
ax1.set_xticks(va_ep["epoch_int"])
ax1.set_ylim(0, 1.08)
ax1.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=8.5, ncol=2, loc="lower right")

max_err_val = 0.05
for col_name, label, color, mk_style in val_err_metrics:
    if col_name in va_ep.columns:
        max_err_val = max(max_err_val, float(va_ep[col_name].max()))
        xs, ys = smooth_xy(va_ep["epoch_int"], va_ep[col_name])
        ax2.plot(xs, ys, color=color, lw=2.4, alpha=0.9)
        ax2.plot(va_ep["epoch_int"], va_ep[col_name], linestyle="None", marker=mk_style, markersize=8.0,
                 markerfacecolor=color, markeredgecolor="#ffffff", markeredgewidth=1.6, label=label, zorder=4)
        for x, y in zip(va_ep["epoch_int"], va_ep[col_name]):
            ax2.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8),
                         ha="center", fontsize=8, fontweight="bold", color=color)

style_ax(ax2, f"{MODEL_TITLE} – Sai số Validation (Càng thấp càng tốt)", "Epoch", "Tỷ lệ sai số")
ax2.set_xticks(va_ep["epoch_int"])
ax2.set_ylim(0, max_err_val * 1.35)
ax2.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=9, loc="upper right")

plt.tight_layout(pad=1.8)
plt.savefig(f"{IMG_DIR}/Do_Thi_Validation.png", dpi=160, facecolor=fig.get_facecolor())
plt.close()

fig_val_html = make_subplots(rows=1, cols=2, subplot_titles=(
    f"{MODEL_TITLE} – Chỉ số Validation (Càng cao càng tốt)",
    f"{MODEL_TITLE} – Sai số Validation (Càng thấp càng tốt)"
))
for col_name, label, color, _ in val_pos_metrics:
    if col_name in va_ep.columns:
        fig_val_html.add_trace(go.Scatter(
            x=va_ep["epoch_int"], y=va_ep[col_name], mode="lines+markers", name=label,
            line=dict(color=color, width=2.6, shape="spline", smoothing=0.8),
            marker=dict(size=8.5, color=color, line=dict(color="#ffffff", width=1.6)),
            hovertemplate=f"Epoch %{{x}}<br>{label}: %{{y:.4f}}<extra></extra>"
        ), row=1, col=1)
for col_name, label, color, _ in val_err_metrics:
    if col_name in va_ep.columns:
        fig_val_html.add_trace(go.Scatter(
            x=va_ep["epoch_int"], y=va_ep[col_name], mode="lines+markers+text", name=label,
            text=[f"{v:.3f}" for v in va_ep[col_name]], textposition="top center",
            line=dict(color=color, width=2.6, shape="spline", smoothing=0.8),
            marker=dict(size=9, color=color, line=dict(color="#ffffff", width=1.6)),
            hovertemplate=f"Epoch %{{x}}<br>{label}: %{{y:.4f}}<extra></extra>"
        ), row=1, col=2)
fig_val_html.update_xaxes(title_text="Epoch", dtick=1, gridcolor="#e2e8f0")
fig_val_html.update_yaxes(title_text="Giá trị (0 – 1)", range=[0, 1.08], gridcolor="#e2e8f0", row=1, col=1)
fig_val_html.update_yaxes(title_text="Tỷ lệ sai số", range=[0, max_err_val * 1.35], gridcolor="#e2e8f0", row=1, col=2)
fig_val_html.update_layout(template="plotly_white", hovermode="x unified", height=480, paper_bgcolor="#f8fafc", plot_bgcolor="#ffffff",
                           legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="center", x=0.5))
fig_val_html.write_html(f"{HTML_DIR}/Do_Thi_Validation.html", include_plotlyjs="cdn")

# 3. Đồ thị độ bền tấn công (Đồng bộ PNG & HTML)
rob_plot = rob.sort_values(RECALL_COL, ascending=False)
vals = (rob_plot[RECALL_COL] * 100).values
colors = ["#3b82f6" if k == "AI sạch" else BAR_COLOR_ATTACK for k in rob_plot.index]
x_pos = np.arange(len(rob_plot))
sub_title = f" (Ngưỡng {thr:.2f})" if IS_M1 else ""

fig, ax = plt.subplots(figsize=(10.2, 5.0), dpi=160)
fig.patch.set_facecolor("#f8fafc")
style_ax(ax, f"{MODEL_TITLE} – Tỷ lệ bắt được AI theo kiểu tấn công{sub_title}", "Kiểu văn bản / Tấn công", "Recall (%)")
ax.set_xticks(x_pos)
ax.set_xticklabels(rob_plot.index, rotation=20, ha="right")
ax.set_xlim(-0.55, len(rob_plot) - 0.45)
ax.set_ylim(0, 114)
fig.canvas.draw()

for xi, h, col in zip(x_pos, vals, colors):
    draw_top_rounded_bar(ax, xi, h, width=0.46, color=col, r_px=9)
    ax.annotate(f"{h:.1f}%", (xi, h), textcoords="offset points", xytext=(0, 6),
                ha="center", fontsize=8.5, fontweight="bold", color="#334155")

plt.tight_layout(pad=1.5)
plt.savefig(f"{IMG_DIR}/Do_Thi_TanCong.png", dpi=160, facecolor=fig.get_facecolor())
plt.close()

fig_rob_html = go.Figure(go.Bar(
    x=list(rob_plot.index), y=vals,
    text=[f"{v:.1f}%" for v in vals], textposition="outside",
    marker=dict(color=colors, cornerradius=9),
    width=0.46, hovertemplate="Kiểu: %{x}<br>Recall: %{y:.2f}%<extra></extra>"
))
fig_rob_html.update_layout(
    title=dict(text=f"<b>{MODEL_TITLE} – Tỷ lệ bắt được AI theo kiểu tấn công{sub_title}</b>", font=dict(size=15, color="#1e293b")),
    xaxis=dict(title="Kiểu văn bản / Tấn công", tickangle=-20),
    yaxis=dict(title="Recall (%)", range=[0, 114], gridcolor="#e2e8f0", zerolinecolor="#cbd5e1"),
    paper_bgcolor="#f8fafc", plot_bgcolor="#ffffff", template="plotly_white", width=920, height=480
)
fig_rob_html.write_html(f"{HTML_DIR}/Do_Thi_TanCong.html", include_plotlyjs="cdn")
print(f"Đã lưu đầy đủ Do_Thi_Train, Do_Thi_Validation và Do_Thi_TanCong (PNG + HTML) vào {OUTPUT_DIR}/")