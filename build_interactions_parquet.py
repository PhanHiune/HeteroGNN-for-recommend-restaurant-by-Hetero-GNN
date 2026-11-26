"""
build_interactions_parquet.py
Ghép interactions_manual.csv (nhãn 4 tiêu chí đã gán) với danang_review.json (user_id, business_id, date, stars)
→ xuất interactions.parquet cho notebook multicrit-heterognn.ipynb
"""
import json, re, hashlib, warnings
import pandas as pd
import numpy as np
from pathlib import Path

# ── Đường dẫn ─────────────────────────────────────────────────────────────────
REVIEW_JSON  = Path(r"D:\code\lab_dss\result-heteroGNN\danang_1500_dataset_and_eda\danang\danang_review.json")
MANUAL_CSV   = Path(r"D:\code\lab_dss\result-heteroGNN\danang_review_remark.csv")
OUT_PARQUET  = Path(r"D:\code\lab_dss\result-heteroGNN\danang_preprocessed\interactions.parquet")

CRITERIA = ["food", "service", "price", "ambience"]

# ── Bước 1: Normalize text (giống split_reviews.py) ──────────────────────────
_RE_T1  = re.compile(r"\(\s*translated by google\s*\)", re.IGNORECASE)
_RE_T2  = re.compile(r"translated by google", re.IGNORECASE)
_RE_OR  = re.compile(r"\(\s*original\s*\)", re.IGNORECASE)
_RE_WS  = re.compile(r"\s+")

def normalize_text(raw: str) -> str:
    if not raw:
        return ""
    t = _RE_T1.sub(" ", raw)
    t = _RE_T2.sub(" ", t)
    t = _RE_OR.sub(" ", t)
    t = _RE_WS.sub(" ", t).strip()
    return t

def hash_text(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()[:16]

# ── Bước 2: Đọc danang_review.json ───────────────────────────────────────────
print("Đang đọc danang_review.json ...")
reviews = []
with open(REVIEW_JSON, encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        r = json.loads(line)
        t_norm = normalize_text(r.get("text") or "")
        reviews.append({
            "user_id"  : r["user_id"],
            "item_id"  : r["business_id"],
            "date"     : r.get("date"),
            "stars"    : float(r["stars"]),
            "text_norm": t_norm,
            "text_hash": hash_text(t_norm) if t_norm else "",
            "has_text" : bool(t_norm),
        })

df_rev = pd.DataFrame(reviews)
print(f"  Tổng review: {len(df_rev):,} | có text: {df_rev['has_text'].sum():,}")

# Chỉ giữ review có text (vì chỉ những review đó mới có nhãn)
df_rev = df_rev[df_rev["has_text"]].copy()
df_rev["date"] = pd.to_datetime(df_rev["date"], errors="coerce")

# ── Bước 3: Build text_hash → (id r_XXXXX) mapping từ split_reviews logic ────
# Dùng lại thứ tự unique text hash ĐÚNG như split_reviews.py đã làm
print("Xây dựng text_hash → id mapping ...")
seen = {}
unique_rows = []
for _, row in df_rev.iterrows():
    h = row["text_hash"]
    if h and h not in seen:
        seen[h] = f"r_{len(seen):05d}"
        unique_rows.append(h)

hash2id = seen
print(f"  Unique text hashes: {len(hash2id):,}")

# ── Bước 4: Đọc interactions_manual.csv ──────────────────────────────────────
print("Đọc interactions_manual.csv ...")
df_manual = pd.read_csv(MANUAL_CSV, encoding="utf-8-sig", dtype={"id": str})
print(f"  Shape: {df_manual.shape}")
print(f"  Columns: {df_manual.columns.tolist()}")

# Tạo mapping id → scores
id2scores = {}
for _, row in df_manual.iterrows():
    rid = str(row["id"]).strip()
    scores = {}
    for c in CRITERIA:
        val = row.get(c)
        try:
            v = int(float(val))
            scores[c] = v if 1 <= v <= 5 else np.nan
        except (ValueError, TypeError):
            scores[c] = np.nan
    id2scores[rid] = scores

# ── Bước 5: Ghép ─────────────────────────────────────────────────────────────
print("Ghép nhãn vào review ...")
records = []
for _, row in df_rev.iterrows():
    h = row["text_hash"]
    rid = hash2id.get(h)
    if rid is None:
        continue
    scores = id2scores.get(rid, {c: np.nan for c in CRITERIA})
    records.append({
        "user_id"  : row["user_id"],
        "item_id"  : row["item_id"],
        "date"     : row["date"],
        "stars"    : row["stars"],
        "food"     : scores.get("food", np.nan),
        "service"  : scores.get("service", np.nan),
        "price"    : scores.get("price", np.nan),
        "ambience" : scores.get("ambience", np.nan),
    })

df_inter = pd.DataFrame(records)

# Chỉ giữ review có ít nhất 1 tiêu chí không null
has_any = df_inter[CRITERIA].notna().any(axis=1)
df_inter = df_inter[has_any].copy().reset_index(drop=True)

# Kiểm tra date
n_bad_date = df_inter["date"].isna().sum()
if n_bad_date > 0:
    warnings.warn(f"{n_bad_date} review có date không hợp lệ — sẽ bị notebook báo lỗi!")
    df_inter = df_inter[df_inter["date"].notna()].reset_index(drop=True)

# ── Bước 6: In thống kê ──────────────────────────────────────────────────────
print(f"\n✅ interactions.parquet — tổng: {len(df_inter):,} review | {df_inter['item_id'].nunique():,} quán | {df_inter['user_id'].nunique():,} user")
print("Null rates:")
for c in CRITERIA:
    n = df_inter[c].notna().sum()
    print(f"  {c:10}: {n:,} non-null ({100*n/len(df_inter):.1f}%)")

# ── Bước 7: Xuất parquet ─────────────────────────────────────────────────────
OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
df_inter.to_parquet(OUT_PARQUET, index=False)
print(f"\n📦 Đã lưu: {OUT_PARQUET}")
print(f"   Columns: {df_inter.columns.tolist()}")
