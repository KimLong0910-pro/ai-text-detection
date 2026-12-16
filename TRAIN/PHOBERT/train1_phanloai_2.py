# -*- coding: utf-8 -*-
"""
MÔ HÌNH 1 – PHÂN LOẠI NGƯỜI / AI   (bộ 2k, MacBook M4 Pro – giới hạn ~16GB)
Train:  goc_2k_final.jsonl + AI_2k_final.jsonl  (KHÔNG có bài tấn công)
Cách ghép (cùng chủ đề, cân bằng 1:1): mỗi bài gốc -> 1 mẫu NGƯỜI (0) + bài AI của nó (1)
Thêm:  - so với TF-IDF trên cùng tập test (mốc so sánh)
       - thử trên bài bị tấn công (AIattack) -> để so với Mô hình 2
       - chia tập GIỐNG HỆT Mô hình 2 (cùng SEED) -> so sánh công bằng

Cài (1 lần): pip install torch transformers datasets scikit-learn underthesea pandas accelerate
Chạy:        caffeinate -i python train1_phanloai.py
"""

# %% ============================================================
# CELL 1: Cấu hình
# ================================================================
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.85"   # chặn trên ~16GB
os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"]  = "0.7"    # phải nhỏ hơn số ở trên
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json, random, re, collections
import numpy as np

# FILE_HUMAN  = "data/processed/goc_2k.jsonl"
# FILE_AI     = "data/processed/AI_2k.jsonl"
# FILE_ATTACK = "data/processed/AIattack_2k.jsonl"

FILE_HUMAN  = "data/processed/goc_10k.jsonl"
FILE_AI     = "data/processed/AI_10k.jsonl"
FILE_ATTACK = "data/processed/AIattack_10k.jsonl"

CUT_WORDS   = 90           # GIỐNG kiem_tra_meo.py

MODEL_NAME  = "vinai/phobert-base-v2"
MAX_LEN     = 160          # 90 từ ~ 120-150 token
BATCH       = 16           # nếu báo "out of memory": BATCH=8, GRAD_ACC=4
GRAD_ACC    = 2            # batch hiệu dụng = 32
EVAL_BATCH  = 32
EPOCHS      = 6            # có early stopping
LR          = 2e-5
WARMUP      = 0.1
WEIGHT_DECAY= 0.01
SEED        = 42
OUTPUT_DIR  = "models/PHOBERT/train1/out_model1"
SEG_CACHE   = "data/cache/PHOBERT/seg_cache_model1.json"

random.seed(SEED); np.random.seed(SEED)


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

cut = lambda t: " ".join(norm(t).split()[:CUT_WORDS])
read = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

human  = {r["id"]: r for r in read(FILE_HUMAN)}
ai     = {r["parent_id"]: r for r in read(FILE_AI)}               # gốc -> bài AI
attack = collections.defaultdict(list)                             # id AI -> các bản tấn công
for r in read(FILE_ATTACK):
    attack[r["parent_id"]].append(r)

parents = sorted(p for p in human if p in ai)                      # chỉ bài gốc có bài AI
print(f"Số bài gốc dùng được: {len(parents)}")

data = []          # mẫu dùng để train/val/test
for p in parents:
    data.append({"group": p, "raw": human[p]["text"], "label": 0, "kind": "người", "llm": "human"})
    a = ai[p]
    data.append({"group": p, "raw": a["text"], "label": 1, "kind": "AI sạch", "llm": a["llm"]})

for d in data:
    d["raw"] = cut(d["raw"])
print("Số mẫu theo loại:", dict(collections.Counter(d["kind"] for d in data)))


# %% ============================================================
# CELL 3: Chia train/val/test THEO BÀI GỐC (70/15/15) – chống rò rỉ
# ================================================================
from sklearn.model_selection import GroupShuffleSplit

groups = [d["group"] for d in data]
idx = np.arange(len(data))
tr_idx, tmp_idx = next(GroupShuffleSplit(1, test_size=0.3, random_state=SEED).split(idx, groups=groups))
va_rel, te_rel  = next(GroupShuffleSplit(1, test_size=0.5, random_state=SEED).split(
                       tmp_idx, groups=[groups[i] for i in tmp_idx]))
va_idx, te_idx = tmp_idx[va_rel], tmp_idx[te_rel]
test_groups = {groups[i] for i in te_idx}

# Bộ thử tấn công (mô hình 1 CHƯA từng thấy bài tấn công): bài AI test + bản bị tấn công
robust = []
for p in test_groups:
    a = ai[p]
    robust.append({"raw": cut(a["text"]), "label": 1, "kind": "AI sạch", "llm": a["llm"]})
    for k in attack.get(a["id"], []):
        robust.append({"raw": cut(k["text"]), "label": 1, "kind": k["attack"], "llm": a["llm"]})

for n, ids in [("Train", tr_idx), ("Val", va_idx), ("Test", te_idx)]:
    print(f"{n}: {len(ids)} mẫu (AI {sum(data[i]['label'] for i in ids)})")
print(f"Bộ test độ bền: {len(robust)} mẫu AI")


# %% ============================================================
# CELL 4: Tách từ (underthesea) – có cache để lần sau chạy nhanh
# ================================================================
from underthesea import word_tokenize

cache = json.load(open(SEG_CACHE, encoding="utf-8")) if os.path.exists(SEG_CACHE) else {}
def segment(t):
    if t not in cache:
        cache[t] = word_tokenize(t, format="text")
    return cache[t]

for d in data + robust:
    d["text"] = segment(d["raw"])
os.makedirs(os.path.dirname(SEG_CACHE), exist_ok=True)
json.dump(cache, open(SEG_CACHE, "w", encoding="utf-8"), ensure_ascii=False)


# %% ============================================================
# CELL 5: Tokenize
# ================================================================
from datasets import Dataset
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tok = lambda b: tokenizer(b["text"], truncation=True, max_length=MAX_LEN)
mk  = lambda rows: Dataset.from_list([{"text": r["text"], "label": r["label"]} for r in rows]).map(tok, batched=True)

train = [data[i] for i in tr_idx]; val = [data[i] for i in va_idx]; test = [data[i] for i in te_idx]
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

def prob_ai(ds):
    return torch.softmax(torch.tensor(trainer.predict(ds).predictions), -1)[:, 1].numpy()


# %% ============================================================
# CELL 7: Huấn luyện
# ================================================================
from transformers import (AutoModelForSequenceClassification, TrainingArguments, Trainer,
                          DataCollatorWithPadding, EarlyStoppingCallback, TrainerCallback)

class ClearMPSCache(TrainerCallback):              # giải phóng bộ nhớ MPS định kỳ
    def on_step_end(self, args, state, control, **kw):
        if state.global_step % 50 == 0 and torch.backends.mps.is_available(): torch.mps.empty_cache()
    def on_evaluate(self, args, state, control, **kw):
        if torch.backends.mps.is_available(): torch.mps.empty_cache()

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
    max_grad_norm=1.0,
    fp16=(dev == "cuda"),
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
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
# CELL 8: Kết quả trên tập TEST + kiểm tra overfit
# ================================================================
import pandas as pd

y_te = np.array([d["label"] for d in test]); p_te = prob_ai(ds_test)
y_tr = np.array([d["label"] for d in train]); p_tr = prob_ai(ds_train)
m_te, m_tr = all_metrics(y_te, p_te), all_metrics(y_tr, p_tr)

print("\n===== KẾT QUẢ – MÔ HÌNH 1 =====")
print(f"{'metric':<14}{'train':>9}{'test':>9}")
for k in m_te:
    print(f"{k:<14}{m_tr[k]:>9.4f}{m_te[k]:>9.4f}")
gap = m_tr["f1"] - m_te["f1"]
print(f"\nChênh F1 train - test = {gap:.3f} ->",
      "OVERFIT" if gap > 0.05 else "ổn (không overfit rõ)")

log = pd.DataFrame(trainer.state.log_history)
print("\nLoss theo epoch (val loss tăng trong khi train loss giảm = overfit):")
print(log.groupby("epoch")[["loss", "eval_loss", "eval_f1"]].last().round(4))


# ---- Mốc so sánh: TF-IDF + LogReg trên CÙNG tập train/test ----
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
Xtr = vec.fit_transform([d["raw"] for d in train])
lr_ = LogisticRegression(max_iter=3000, C=4).fit(Xtr, y_tr)
m_tf = all_metrics(y_te, lr_.predict_proba(vec.transform([d["raw"] for d in test]))[:, 1])
print(f"\nSo sánh trên tập test:  PhoBERT F1 = {m_te['f1']:.4f} | TF-IDF F1 = {m_tf['f1']:.4f}"
      f" | AUROC {m_te['auroc']:.4f} vs {m_tf['auroc']:.4f}")

# %% ============================================================
# CELL 9: Thử tấn công – mô hình 1 có bị qua mặt không? (so với Mô hình 2)
# ================================================================
p_rob = prob_ai(ds_rob)
df = pd.DataFrame({"kind": [r["kind"] for r in robust], "llm": [r["llm"] for r in robust], "p_ai": p_rob})
df["bat_duoc"] = df.p_ai >= 0.5

rob = df.groupby("kind").agg(so_mau=("bat_duoc", "size"), recall=("bat_duoc", "mean"))
rob["giam_so_voi_AI_sach"] = rob.loc["AI sạch", "recall"] - rob["recall"]
print("\nTỉ lệ bắt được AI theo kiểu tấn công (giảm càng ít càng bền):")
print(rob.sort_values("recall", ascending=False).round(3))

print("\nTỉ lệ bắt được theo LLM sinh bài:")
print(df.groupby("llm").bat_duoc.mean().round(3))

nghi_oan = [(d["raw"][:120], p) for d, p in zip(test, p_te) if d["label"] == 0 and p >= 0.5]
print(f"\nSố bài NGƯỜI bị nghi oan trong test: {len(nghi_oan)}")
for t, p in sorted(nghi_oan, key=lambda x: -x[1])[:3]:
    print(f"  p_AI={p:.2f} | {t}...")


# %% ============================================================
# CELL 10: Lưu mô hình + dự đoán
# ================================================================
trainer.save_model(f"{OUTPUT_DIR}/best_model"); tokenizer.save_pretrained(f"{OUTPUT_DIR}/best_model")
pd.DataFrame({"text": [d["raw"] for d in test], "label": y_te, "kind": [d["kind"] for d in test],
              "p_ai": p_te}).to_csv(f"{OUTPUT_DIR}/test_predictions.csv", index=False)
df.to_csv(f"{OUTPUT_DIR}/robust_predictions.csv", index=False)
print(f"\nĐã lưu mô hình và dự đoán vào {OUTPUT_DIR}/")

# %% ============================================================
# CELL 11: Vẽ đồ thị mềm mại, bo tròn, có nút nối (PNG + HTML)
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

MODEL_TITLE = "Mô hình 1" if "train1" in OUTPUT_DIR else "Mô hình 2"
BAR_COLOR_ATTACK = "#f59e0b" if "train1" in OUTPUT_DIR else "#10b981"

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

def draw_top_rounded_bar(ax, x, h, width=0.48, color="#3b82f6", r_px=8):
    """Vẽ cột bo tròn đúng 2 góc trên theo pixel thực tế -> giống hệt Plotly cornerradius."""
    if h <= 0:
        return
    x0, x1 = x - width / 2, x + width / 2
    p0 = ax.transData.transform((x0, 0))
    p1 = ax.transData.transform((x1, h))
    w_px, h_px = p1[0] - p0[0], p1[1] - p0[1]
    r = min(r_px, w_px / 2.0, h_px / 2.0)
    dx = (x1 - x0) * (r / w_px) if w_px > 0 else 0
    dy = h * (r / h_px) if h_px > 0 else 0

    verts = [
        (x0, 0), (x0, h - dy),
        (x0, h), (x0 + dx, h),
        (x1 - dx, h),
        (x1, h), (x1, h - dy),
        (x1, 0), (x0, 0)
    ]
    codes = [
        Path.MOVETO, Path.LINETO,
        Path.CURVE3, Path.CURVE3,
        Path.LINETO,
        Path.CURVE3, Path.CURVE3,
        Path.LINETO, Path.CLOSEPOLY
    ]
    ax.add_patch(PathPatch(Path(verts, codes), facecolor=color, edgecolor="none", alpha=0.92, zorder=3))

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

# ================================================================
# 1. ĐỒ THỊ TRAIN VS EVAL LOSS & EVAL F1 (PNG + HTML)
# ================================================================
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

# ================================================================
# 2. BIỂU ĐỒ TỔNG HỢP CÁC CHỈ SỐ VALIDATION (PNG + HTML)
# ================================================================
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

# ================================================================
# 3. ĐỒ THỊ ĐỘ BỀN TẤN CÔNG (ĐỒNG BỘ TUYỆT ĐỐI PNG & HTML)
# ================================================================
rob_plot = rob.sort_values("recall", ascending=False)
vals = (rob_plot["recall"] * 100).values
colors = ["#3b82f6" if k == "AI sạch" else BAR_COLOR_ATTACK for k in rob_plot.index]
x_pos = np.arange(len(rob_plot))

fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=160)
fig.patch.set_facecolor("#f8fafc")
style_ax(ax, f"{MODEL_TITLE} – Tỷ lệ bắt được AI theo kiểu tấn công", "Kiểu văn bản / Tấn công", "Recall (%)")
ax.set_xticks(x_pos)
ax.set_xticklabels(rob_plot.index, rotation=15, ha="right")
ax.set_xlim(-0.55, len(rob_plot) - 0.45)
ax.set_ylim(0, 114)
fig.canvas.draw()  # cố định hệ tọa độ pixel trước khi bo 2 góc trên

for xi, h, col in zip(x_pos, vals, colors):
    draw_top_rounded_bar(ax, xi, h, width=0.46, color=col, r_px=9)
    ax.annotate(f"{h:.1f}%", (xi, h), textcoords="offset points", xytext=(0, 6),
                ha="center", fontsize=9, fontweight="bold", color="#334155")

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
    title=dict(text=f"<b>{MODEL_TITLE} – Tỷ lệ bắt được AI theo kiểu tấn công</b>", font=dict(size=15, color="#1e293b")),
    xaxis=dict(title="Kiểu văn bản / Tấn công", tickangle=-15),
    yaxis=dict(title="Recall (%)", range=[0, 114], gridcolor="#e2e8f0", zerolinecolor="#cbd5e1"),
    paper_bgcolor="#f8fafc", plot_bgcolor="#ffffff", template="plotly_white", width=860, height=460
)
fig_rob_html.write_html(f"{HTML_DIR}/Do_Thi_TanCong.html", include_plotlyjs="cdn")
print(f"Đã lưu đầy đủ Do_Thi_Train, Do_Thi_Validation và Do_Thi_TanCong (PNG + HTML) vào {OUTPUT_DIR}/")