# -*- coding: utf-8 -*-
"""
====================================================================================
MÔ HÌNH 2 – PHÂN LOẠI CHỐNG TẤN CÔNG (ANTI-ATTACK CLASSIFIER)
====================================================================================
- Mục tiêu: Huấn luyện PhoBERT phân biệt văn bản Người viết (0) và AI viết (1),
  kể cả khi văn bản AI đã bị viết lại (paraphrase), làm mượt (humanize),
  dịch ngược (backtranslate) hoặc chèn lỗi gõ (typo).
- Điểm nâng cấp so với file mẫu trên Drive:
  1. Trỏ đúng đường dẫn thư mục data/processed/ của dự án.
  2. Chuẩn hóa mã ID ('mau2_0001' == 'mau2_1') để chống rò rỉ dữ liệu tuyệt đối.
  3. Tương thích pandas 3.x và tự động tính thời gian chạy để ghi vào file Excel.
====================================================================================
"""

import collections
import json
import os
import random
import re
import time

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit, cross_val_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)
from underthesea import word_tokenize

# ==================================================================================
# PHẦN 1: CẤU HÌNH ĐƯỜNG DẪN & SIÊU THAM SỐ (HYPERPARAMETERS)
# ==================================================================================
# NOTE: Bật cơ chế dự phòng CPU nếu có phép toán PyTorch nào chưa hỗ trợ GPU MPS của Mac M4
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

# NOTE: Đường dẫn 3 nguồn dữ liệu đầu vào
FILE_HUMAN = "data/processed/human_binhvq_10k.jsonl"  # Nhãn 0: Văn bản người viết gốc
FILE_AI = "data/processed/AI.jsonl"  # Nhãn 1: Văn bản AI nguyên bản (chưa tấn công)
FILE_ATTACK = (
    "data/processed/AIattack.jsonl"  # Nhãn 1: Văn bản AI đã bị chỉnh sửa/tấn công
)

# NOTE: Số lượng mẫu lấy ra để chạy thử Lần 1 (tổng 1.000 mẫu, cân bằng 500 Người : 500 AI).
# Khi chạy thật toàn bộ dataset ở các lần sau, nâng lên ví dụ: N_HUMAN=10000, N_AI=5000, N_ATTACK=5000
N_HUMAN, N_AI, N_ATTACK = 500, 250, 250

# NOTE: Thông số huấn luyện PhoBERT (dùng để ghi vào cột "Ghi chú" trong file Excel)
MODEL_NAME = "vinai/phobert-base-v2"  # Mô hình ngôn ngữ tiếng Việt chuẩn của VinAI
MAX_LEN = 256  # Giới hạn tối đa 256 token của PhoBERT (vượt quá sẽ bị cắt đuôi)
BATCH = 8  # Số mẫu học mỗi bước (nhỏ để không tràn RAM/VRAM của MacBook)
GRAD_ACC = 2  # Cộng dồn gradient 2 bước -> Batch hiệu dụng thực tế = 8 * 2 = 16
EPOCHS = 3  # Số vòng học hết toàn bộ tập Train (tăng quá cao dễ gây Overfitting)
LR = 2e-5  # Tốc độ học (Learning Rate = 0.00002). Nếu Underfit tăng 3e-5; Overfit giảm 1e-5
SEED = (
    42  # Hạt giống ngẫu nhiên cố định để kết quả tái lập giống nhau giữa các lần chạy
)
OUTPUT_DIR = "models/out_model2"  # Thư mục lưu checkpoint mô hình sau khi train

start_time = time.time()
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ==================================================================================
# PHẦN 2: ĐỌC DỮ LIỆU, LẤY MẪU CÂN BẰNG & CHUẨN HÓA ID CHỐNG RÒ RỈ
# ==================================================================================
def read_all(path):
    """Đọc toàn bộ các dòng JSON hợp lệ từ file .jsonl."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Không tìm thấy file: {path} (Kiểm tra lại thư mục data/processed/)"
        )
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def sample(rows, n, name):
    """Xáo trộn ngẫu nhiên và rút đúng n mẫu từ danh sách dữ liệu."""
    rows = rows[:]
    random.shuffle(rows)
    if len(rows) < n:
        print(f"⚠️  {name} chỉ có {len(rows)} dòng (ít hơn mức yêu cầu {n})")
    return rows[:n]


def normalize_id(raw_id):
    """
    NOTE (Bản vá chống Data Leakage):
    - File AI.jsonl ghi id là 'mau2_1', nhưng file AIattack.jsonl lại ghi parent_id là 'mau2_0001'.
    - Hàm này ép cả hai về chung dạng 'mau2_1' để hệ thống nhận diện chúng là cùng 1 bài gốc,
      bắt buộc xếp chung vào Train hoặc chung vào Test (không bao giờ chia đôi 2 tập).
    """
    if not raw_id:
        return raw_id
    m = re.match(r"^([a-zA-Z0-9]+)_0*(\d+)$", str(raw_id).strip())
    if m:
        return f"{m.group(1)}_{int(m.group(2))}"
    return str(raw_id).strip()


all_h, all_a, all_k = read_all(FILE_HUMAN), read_all(FILE_AI), read_all(FILE_ATTACK)

# NOTE: Lập bản đồ ánh xạ từ ID con -> ID bài gốc (parent_id)
PARENT = {}
for r in all_h + all_a + all_k:
    nid = normalize_id(r.get("id"))
    pid = normalize_id(r.get("parent_id"))
    if nid:
        PARENT[nid] = pid


def root(i):
    """Truy ngược về ID gốc ban đầu của một đoạn văn bất kỳ."""
    curr = normalize_id(i)
    seen = set()
    while PARENT.get(curr) and curr not in seen:
        seen.add(curr)
        curr = PARENT[curr]
    return curr


# NOTE: Gom 3 nguồn dữ liệu về cùng định dạng thống nhất
data = []
for r in sample(all_h, N_HUMAN, FILE_HUMAN):
    data.append({"id": r["id"], "raw": r["text"], "label": 0, "attack": "none"})
for r in sample(all_a, N_AI, FILE_AI):
    data.append({"id": r["id"], "raw": r["text"], "label": 1, "attack": "none"})
for r in sample(all_k, N_ATTACK, FILE_ATTACK):
    data.append(
        {
            "id": r["id"],
            "raw": r["text"],
            "label": 1,
            "attack": r.get("attack") or "attack",
        }
    )
for d in data:
    d["group"] = root(d["id"])  # Gắn nhãn nhóm bài gốc để chia tập an toàn ở Phần 4

print(
    "Số mẫu theo loại:",
    dict(
        collections.Counter(
            "người" if d["label"] == 0 else f"AI-{d['attack']}" for d in data
        )
    ),
)


# ==================================================================================
# PHẦN 3: KIỂM TRA NHANH "DỮ LIỆU CÓ HỌC TỦ KHÔNG" (SANITY CHECK)
# ==================================================================================
# NOTE: Dùng một mô hình hồi quy tuyến tính cực đơn giản chỉ nhìn vào ĐỘ DÀI và TẦN SUẤT DẤU CÂU
# (hoàn toàn không đọc nghĩa chữ). Nếu nó đã đoán trúng >75%, chứng tỏ độ dài bài Người và
# bài AI đang lệch nhau quá lớn -> PhoBERT có nguy cơ học vẹt theo độ dài thay vì văn phong.
def surface_features(t):
    w = t.split()
    return [
        len(w),  # Tổng số từ
        len(t),  # Tổng số ký tự
        np.mean([len(x) for x in w]) if w else 0,  # Độ dài trung bình mỗi từ
        t.count(",") / max(1, len(w)),  # Tỷ lệ dấu phẩy
        t.count(".") / max(1, len(w)),  # Tỷ lệ dấu chấm
        len(re.findall(r"[\"“”:;()\-]", t)) / max(1, len(w)),  # Tỷ lệ dấu câu đặc biệt
    ]


X_s = np.array([surface_features(d["raw"]) for d in data])
y_s = np.array([d["label"] for d in data])
acc_s = cross_val_score(LogisticRegression(max_iter=2000), X_s, y_s, cv=5).mean()
print(f"Độ chính xác chỉ dựa vào độ dài/dấu câu: {acc_s:.1%}")
print(
    "  -> Gần 50%: tốt | Trên ~75%: dữ liệu có dấu hiệu tủ, cần cân bằng lại độ dài/làm sạch"
)

for lab, name in [(0, "Người"), (1, "AI")]:
    lens = [len(d["raw"].split()) for d in data if d["label"] == lab]
    print(
        f"  Độ dài {name}: trung bình {np.mean(lens):.0f} từ (min {min(lens)}, max {max(lens)})"
    )


# ==================================================================================
# PHẦN 4: TÁCH TỪ TIẾNG VIỆT CHO PHOBERT & CHIA TẬP TRAIN / VAL / TEST THEO NHÓM
# ==================================================================================
def segment(text):
    """
    NOTE: PhoBERT được huấn luyện trên văn bản đã nối từ ghép bằng dấu gạch dưới
    (ví dụ: 'học sinh' -> 'học_sinh'). Bắt buộc phải chạy hàm này trước khi tokenize,
    nếu không PhoBERT sẽ hiểu sai nghĩa và tụt điểm F1.
    """
    return word_tokenize(text, format="text")


print("\nĐang tách từ tiếng Việt (underthesea)...")
for d in data:
    d["text"] = segment(d["raw"])

# NOTE: Chia tỷ lệ 70% Train (học) - 15% Val (chọn checkpoint tốt nhất) - 15% Test (chấm điểm cuối)
# Dùng GroupShuffleSplit dựa trên cột 'group' để đảm bảo cùng 1 bài gốc không bao giờ nằm ở 2 tập.
groups = [d["group"] for d in data]
idx = np.arange(len(data))
gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=SEED)
tr_idx, tmp_idx = next(gss.split(idx, groups=groups))
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=SEED)
va_rel, te_rel = next(gss2.split(tmp_idx, groups=[groups[i] for i in tmp_idx]))
va_idx, te_idx = tmp_idx[va_rel], tmp_idx[te_rel]

split = lambda ids: [
    {"text": data[i]["text"], "label": data[i]["label"], "attack": data[i]["attack"]}
    for i in ids
]
train, val, test = split(tr_idx), split(va_idx), split(te_idx)
for n, s in [("Train", train), ("Val", val), ("Test", test)]:
    print(f"{n}: {len(s)} mẫu (AI {sum(x['label'] for x in s)})")


# ==================================================================================
# PHẦN 5: TOKENIZE (CHUYỂN CHỮ THÀNH MÃ SỐ ID CHO MÔ HÌNH)
# ==================================================================================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tok = lambda b: tokenizer(b["text"], truncation=True, max_length=MAX_LEN)
drop = lambda rows: [{"text": r["text"], "label": r["label"]} for r in rows]

ds_train = Dataset.from_list(drop(train)).map(tok, batched=True)
ds_val = Dataset.from_list(drop(val)).map(tok, batched=True)
ds_test = Dataset.from_list(drop(test)).map(tok, batched=True)

# NOTE: Kiểm tra xem có bao nhiêu bài dài hơn 256 token bị cắt bớt phần đuôi
n_trunc = sum(len(tokenizer(d["text"])["input_ids"]) > MAX_LEN for d in train)
print(f"Số mẫu train bị cắt vì dài hơn {MAX_LEN} token: {n_trunc}/{len(train)}")


# ==================================================================================
# PHẦN 6: ĐỊNH NGHĨA 8 CHỈ SỐ ĐÁNH GIÁ THEO YÊU CẦU ĐỀ TÀI NCKH
# ==================================================================================
def tpr_at_fpr(y, p, target=0.01):
    """
    NOTE (TPR @ 1% FPR): Metric chuẩn quốc tế của các bài báo AI Detection (RAID, Binoculars).
    Ý nghĩa: Nếu siết ngưỡng khắt khe sao cho chỉ báo oan tối đa 1% bài Người viết,
    thì mô hình còn bắt được bao nhiêu % bài AI? (Càng cao càng tốt).
    """
    fpr, tpr, _ = roc_curve(y, p)
    ok = fpr <= target
    return float(tpr[ok].max()) if ok.any() else 0.0


def ece(y, p, n_bins=10):
    """
    NOTE (Expected Calibration Error - Độ tin cậy xác suất):
    Đo xem con số xác suất mô hình đưa ra có thật thà không (ví dụ: khi máy báo '80% là AI'
    thì thực tế có đúng khoảng 80% số bài đó là AI không). Càng gần 0 càng tốt (< 0.05 là chuẩn).
    """
    conf = np.where(p >= 0.5, p, 1 - p)
    pred = (p >= 0.5).astype(int)
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def all_metrics(y, p, thr=0.5):
    """Tính trọn bộ 8 chỉ số để điền trực tiếp vào bảng Excel."""
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= thr).astype(int)
    human = y == 0
    return {
        "accuracy": accuracy_score(y, pred),  # Tỷ lệ đoán đúng tổng thể
        "precision": precision_score(
            y, pred, zero_division=0
        ),  # Trong các bài đoán là AI, bao nhiêu % là AI thật
        "recall": recall_score(
            y, pred, zero_division=0
        ),  # Trong các bài AI thật, bắt được bao nhiêu %
        "f1": f1_score(
            y, pred, zero_division=0
        ),  # Trung bình hài hòa Precision & Recall (Metric chính)
        "auroc": roc_auc_score(y, p)
        if len(set(y)) > 1
        else float("nan"),  # Khả năng tách 2 lớp ở mọi ngưỡng
        "tpr@1%fpr": tpr_at_fpr(y, p),  # Tỷ lệ bắt AI khi chỉ cho phép nghi oan 1%
        "fpr_nghi_oan": float(pred[human].mean())
        if human.any()
        else float("nan"),  # Tỷ lệ bài Người bị vu oan là AI
        "ece": ece(y, p),  # Sai số hiệu chỉnh độ tự tin
    }


def compute_metrics(eval_pred):
    logits, y = eval_pred
    p = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
    return all_metrics(y, p)


# ==================================================================================
# PHẦN 7: KHỞI TẠO & HUẤN LUYỆN PHOBERT
# ==================================================================================
use_cuda = torch.cuda.is_available()
print(
    "Thiết bị:",
    "cuda" if use_cuda else ("mps" if torch.backends.mps.is_available() else "cpu"),
)

model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    learning_rate=LR,
    per_device_train_batch_size=BATCH,
    per_device_eval_batch_size=BATCH * 2,
    gradient_accumulation_steps=GRAD_ACC,
    num_train_epochs=EPOCHS,
    warmup_ratio=0.1,  # Tăng dần LR trong 10% bước đầu để tránh sốc trọng số
    weight_decay=0.01,  # Phạt trọng số lớn giúp giảm Overfitting (học vẹt)
    fp16=use_cuda,  # Chỉ bật trên GPU NVIDIA (Colab); Mac MPS để False
    eval_strategy="epoch",  # Đánh giá trên tập Val sau mỗi vòng Epoch
    save_strategy="epoch",  # Lưu checkpoint sau mỗi vòng Epoch
    load_best_model_at_end=True,  # Kết thúc train tự động nạp lại bản tốt nhất (không lấy bản bị overfit)
    metric_for_best_model="f1",  # Lấy F1 làm tiêu chuẩn chọn mô hình tốt nhất
    save_total_limit=1,  # Chỉ giữ lại đúng 1 checkpoint tốt nhất để tiết kiệm ổ cứng MacBook
    logging_steps=10,
    seed=SEED,
    report_to="none",
    dataloader_pin_memory=False,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=ds_train,
    eval_dataset=ds_val,
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics,
    # NOTE: Nếu F1 trên tập Val không tăng trong 2 epoch liên tiếp thì tự dừng sớm
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)
trainer.train()


# ==================================================================================
# PHẦN 8: CHẤM ĐIỂM TẬP TEST & XUẤT BẢNG BÁO CÁO EXCEL
# ==================================================================================
res = trainer.evaluate(ds_test)
print("\n===== KẾT QUẢ TRÊN TẬP TEST – MÔ HÌNH 2 =====")
for k, v in res.items():
    if k.startswith("eval_") and isinstance(v, float) and k != "eval_loss":
        print(f"  {k[5:]:<14}: {v:.4f}")

# NOTE: Bảng theo dõi Overfitting / Underfitting qua từng Epoch:
# - Tốt (Good fit): loss giảm đều, eval_loss giảm đều, eval_f1 tăng dần.
# - Overfit (Học vẹt): loss giảm sâu nhưng eval_loss quay đầu tăng ngược lên.
# - Underfit (Học kém): cả loss và eval_loss đều đứng yên ở mức cao (> 0.60).
log = pd.DataFrame(trainer.state.log_history)
print(
    "\nTrain loss / Val loss theo epoch (val loss tăng trong khi train loss giảm = overfit):"
)
cols = [c for c in ["loss", "eval_loss", "eval_f1"] if c in log.columns]
print(log.groupby("epoch")[cols].last().round(4))

# NOTE: Bảng phân tích độ bền theo từng kiểu tấn công (paraphrase, humanize, backtranslate, typo...)
# Cột 'giam_so_voi_AI_sach' càng nhỏ (gần 0.00) chứng tỏ mô hình chống tấn công càng vững.
pred_out = trainer.predict(ds_test)
p_test = torch.softmax(torch.tensor(pred_out.predictions), dim=-1)[:, 1].numpy()
df_t = pd.DataFrame(
    {
        "attack": [r["attack"] for r in test],
        "label": [r["label"] for r in test],
        "p_ai": p_test,
    }
)
ai_part = df_t[df_t["label"] == 1].copy()
ai_part["correct"] = (ai_part["p_ai"] >= 0.5).astype(float)

rob = ai_part.groupby("attack", as_index=True).agg(
    so_mau=("correct", "count"),
    recall=("correct", "mean"),
)
base = float(rob.loc["none", "recall"]) if "none" in rob.index else float("nan")
rob["giam_so_voi_AI_sach"] = base - rob["recall"]

print("\nTỷ lệ bắt được văn bản AI theo kiểu tấn công (giảm càng ít càng bền):")
print(rob.round(3))

elapsed_min = (time.time() - start_time) / 60
print(f"\nTổng thời gian chạy: {elapsed_min:.2f} phút")
