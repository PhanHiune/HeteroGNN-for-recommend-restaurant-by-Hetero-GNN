"""
Model Loader — HGT H2 Multi-Criteria Recommendation Engine
Dành cho dữ liệu quán ăn Đà Nẵng với model hgt_h2_best.pt
"""

import json
import pickle
import unicodedata
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np


# ─── Pure-NumPy PyTorch .pt reader (không cần import torch / DLL) ───────────
_TORCH_DTYPE_MAP = {
    "FloatStorage": np.float32,
    "DoubleStorage": np.float64,
    "HalfStorage": np.float16,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
    "ShortStorage": np.int16,
    "CharStorage": np.int8,
    "ByteStorage": np.uint8,
    "BoolStorage": np.bool_,
}


def _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad, backward_hooks):
    if len(size) == 0:
        return np.array(storage[storage_offset])
    itemsize = storage.dtype.itemsize
    np_strides = tuple(s * itemsize for s in stride)
    return np.lib.stride_tricks.as_strided(
        storage[storage_offset:], shape=tuple(size), strides=np_strides
    ).copy()


def _rebuild_tensor(storage, storage_offset, size, stride):
    return _rebuild_tensor_v2(storage, storage_offset, size, stride, False, OrderedDict())


class _TorchZipUnpickler(pickle.Unpickler):
    def __init__(self, file, zf: zipfile.ZipFile, prefix: str):
        super().__init__(file)
        self.zf = zf
        self.prefix = prefix
        self._storage_cache = {}

    def persistent_load(self, saved_id):
        _, storage_type, key, _, size = saved_id
        if key not in self._storage_cache:
            raw = self.zf.read(f"{self.prefix}/data/{key}")
            self._storage_cache[key] = np.frombuffer(raw, dtype=storage_type, count=size)
        return self._storage_cache[key]

    def find_class(self, module, name):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "torch._utils" and name == "_rebuild_tensor":
            return _rebuild_tensor
        if module == "torch" and name in _TORCH_DTYPE_MAP:
            return _TORCH_DTYPE_MAP[name]
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        return super().find_class(module, name)


def _load_pt_numpy(path: Path) -> Dict[str, Any]:
    with zipfile.ZipFile(path, "r") as zf:
        pkl_name = next(n for n in zf.namelist() if n.endswith("data.pkl"))
        prefix = pkl_name.rsplit("/", 1)[0]
        with zf.open(pkl_name) as f:
            return _TorchZipUnpickler(f, zf, prefix).load()

BASE_DIR      = Path(__file__).resolve().parent.parent
RESULTS_DIR   = BASE_DIR / "h2_results_export"
BIZ_JSON      = BASE_DIR / "data_train_kaggle" / "danang_business.json"
PARQUET_PATH  = BASE_DIR / "data_train_kaggle" / "interactions.parquet"
CHECKPOINT    = RESULTS_DIR / "hgt_h2_best.pt"
MAPPINGS_FILE = RESULTS_DIR / "id_mappings.json"
SPLITS_FILE   = RESULTS_DIR / "splits.json"

CRITERIA = ["food", "service", "price", "ambience"]

# ─── Category quick-tags (tiếng Anh/Việt → match categories trong data) ──────
CATEGORY_ALIASES: Dict[str, List[str]] = {
    "hải sản": ["Seafood", "Seafood restaurant", "Seafood market"],
    "seafood":  ["Seafood", "Seafood restaurant", "Seafood market"],
    "cafe":     ["Cafe", "Coffee & Tea", "Coffee shop", "Bubble Tea", "Bubble tea store"],
    "coffee":   ["Cafe", "Coffee & Tea", "Coffee shop"],
    "noodle":   ["Noodle shop", "Noodles", "Noodles"],
    "mì quảng": ["Noodle shop", "Noodles", "Vietnamese restaurant"],
    "bún":      ["Noodle shop", "Vietnamese restaurant"],
    "pizza":    ["Pizza", "Pizza restaurant"],
    "bbq":      ["Barbecue restaurant", "Barbeque", "Korean restaurant", "Grill"],
    "korean":   ["Korean restaurant", "Barbecue restaurant"],
    "nhật":     ["Japanese restaurant"],
    "japanese": ["Japanese restaurant"],
    "fast food":["Fast Food", "Fast food restaurant"],
    "bánh mì":  ["Sandwiches", "Street Food", "Vietnamese restaurant"],
    "lẩu":      ["Hot Pot", "Hot pot restaurant"],
    "hotpot":   ["Hot Pot", "Hot pot restaurant"],
    "buffet":   ["Barbecue restaurant", "Seafood restaurant"],
    "chay":     ["Vegetarian restaurant"],
    "vegetarian":["Vegetarian restaurant"],
    "breakfast":["Breakfast restaurant"],
    "bakery":   ["Bakery"],
    "bánh":     ["Bakery", "Snack bar"],
    "cháo":     ["Porridge restaurant"],
    "cơm":      ["Rice restaurant", "Vietnamese restaurant"],
    "nightlife":["Nightlife", "Pubs", "Beer garden"],
    "beer":     ["Beer garden", "Pubs", "Nightlife"],
}


class HGTRecommendationEngine:
    def __init__(self):
        self.businesses: Dict[str, Dict] = {}
        self.biz2idx: Dict[str, int] = {}
        self.idx2biz: Dict[int, str] = {}
        self.cat2idx: Dict[str, int] = {}
        self.dist2idx: Dict[str, int] = {}
        self.rating_cols: List[str] = CRITERIA
        self.checkpoint: Dict = {}
        self.model_config: Dict = {}

        # Torch model tensors (kept as numpy for lightweight inference)
        self.biz_features: Optional[np.ndarray] = None
        self.warm_biz_mask: Optional[np.ndarray] = None
        self.edge_index_dict: Dict = {}
        self.model_state: Dict = {}
        self.hidden: int = 64
        self.n_criteria: int = 4

        # Precomputed business scores cache (lazy, filled on first recommend)
        self._biz_scores_cache: Optional[np.ndarray] = None   # (B, 4)

        self._load_businesses()
        self._load_mappings()
        self._load_model()
        print("[Engine] ✅ HGT H2 Engine cho Đà Nẵng sẵn sàng.")

    # ─── Data loading ──────────────────────────────────────────────────────────
    def _load_businesses(self):
        text = BIZ_JSON.read_text(encoding="utf-8").strip()
        recs = json.loads(text) if text.startswith("[") else [json.loads(l) for l in text.splitlines() if l.strip()]
        for b in recs:
            bid = b["business_id"]
            cats = b.get("categories", "")
            if isinstance(cats, list):
                cats = ", ".join(cats)
            self.businesses[bid] = {
                "business_id": bid,
                "name":        b.get("name", ""),
                "address":     b.get("address", ""),
                "district":    b.get("district", ""),
                "latitude":    float(b.get("latitude", 16.05)),
                "longitude":   float(b.get("longitude", 108.22)),
                "stars":       float(b.get("stars", 4.0)),
                "review_count":int(b.get("review_count", 0)),
                "categories":  cats,
            }
        print(f"[Engine] Loaded {len(self.businesses)} quán ăn Đà Nẵng.")

    def _load_mappings(self):
        m = json.loads(MAPPINGS_FILE.read_text(encoding="utf-8"))
        self.biz2idx  = m["biz2idx"]
        self.cat2idx  = m.get("cat2idx", {})
        self.dist2idx = m.get("dist2idx", {})
        self.idx2biz  = {v: k for k, v in self.biz2idx.items()}
        self.rating_cols = m.get("rating_cols", CRITERIA)
        self.n_criteria  = len(self.rating_cols)
        print(f"[Engine] Mappings: {len(self.biz2idx)} quán, {len(self.cat2idx)} cat, {len(self.dist2idx)} quận.")

    def _load_model(self):
        ckpt = _load_pt_numpy(CHECKPOINT)
        self.model_config  = ckpt.get("config", {})
        self.hidden        = self.model_config.get("hidden", 64)
        self.heads         = self.model_config.get("heads", 2)
        self.num_layers    = self.model_config.get("num_layers", 2)
        self.model_state   = {k: np.asarray(v) for k, v in ckpt["model_state_dict"].items()}
        self.biz_features  = np.asarray(ckpt["biz_features"], dtype=np.float32)
        self.warm_biz_mask = np.asarray(ckpt["warm_biz_mask"], dtype=bool)
        self.edge_index_dict = {k: np.asarray(v) for k, v in ckpt["edge_index_dict"].items()}
        print(f"[Engine] Model loaded (pure-numpy). hidden={self.hidden}, heads={self.heads}, layers={self.num_layers}, n_criteria={self.n_criteria}.")

    # ─── Inference helpers ─────────────────────────────────────────────────────
    @staticmethod
    def _relu(x: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, x)

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-x))

    @staticmethod
    def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        mean = x.mean(axis=-1, keepdims=True)
        var  = x.var(axis=-1, keepdims=True)
        return ((x - mean) / np.sqrt(var + eps)) * weight + bias

    @staticmethod
    def _softmax_scatter(scores: np.ndarray, dst_idx: np.ndarray, num_dst: int) -> np.ndarray:
        max_per_dst = np.full((num_dst, scores.shape[1]), -1e9, dtype=np.float32)
        np.maximum.at(max_per_dst, dst_idx, scores)
        exp_s = np.exp(scores - max_per_dst[dst_idx])
        sum_per_dst = np.zeros((num_dst, scores.shape[1]), dtype=np.float32)
        np.add.at(sum_per_dst, dst_idx, exp_s)
        return exp_s / np.maximum(sum_per_dst[dst_idx], 1e-12)

    def _encode_all_businesses(self) -> np.ndarray:
        """Chạy 2-layer HGTEncoder trên toàn đồ thị Đà Nẵng -> (B, hidden)."""
        sd = self.model_state
        warm_f = self.warm_biz_mask[:, None].astype(np.float32)
        id_emb = sd["encoder.embeddings.business.weight"] * warm_f
        x_biz  = id_emb + self.biz_features @ sd["encoder.biz_feat_proj.weight"].T + sd["encoder.biz_feat_proj.bias"]

        x_dict = {
            "business": x_biz,
            "category": sd["encoder.embeddings.category.weight"],
            "district": sd["encoder.embeddings.district.weight"],
        }

        edge_types = list(self.edge_index_dict.keys())
        heads = self.heads
        dim   = self.hidden // heads

        for l in range(self.num_layers):
            p = f"encoder.convs.{l}"
            K, Q, V = {}, {}, {}
            for nt, x in x_dict.items():
                kqv = x @ sd[f"{p}.kqv_lin.lins.{nt}.weight"].T + sd[f"{p}.kqv_lin.lins.{nt}.bias"]
                k, q, v = np.split(kqv, 3, axis=-1)
                K[nt] = k.reshape(-1, heads, dim)
                Q[nt] = q.reshape(-1, heads, dim)
                V[nt] = v.reshape(-1, heads, dim)

            k_rel = sd[f"{p}.k_rel.weight"].reshape(len(edge_types), heads, dim, dim)
            v_rel = sd[f"{p}.v_rel.weight"].reshape(len(edge_types), heads, dim, dim)

            msg_scores = {nt: [] for nt in x_dict}
            msg_vals   = {nt: [] for nt in x_dict}
            msg_dst    = {nt: [] for nt in x_dict}

            for e_idx, et in enumerate(edge_types):
                src_t, rel, dst_t = et
                rel_key = f"{src_t}__{rel}__{dst_t}"
                ei = self.edge_index_dict[et]
                src_idx, dst_idx = ei[0], ei[1]

                k_proj = np.einsum("ehi,hio->eho", K[src_t][src_idx], k_rel[e_idx])
                v_proj = np.einsum("ehi,hio->eho", V[src_t][src_idx], v_rel[e_idx])
                att    = (Q[dst_t][dst_idx] * k_proj).sum(axis=-1) * sd[f"{p}.p_rel.{rel_key}"] / np.sqrt(dim)

                msg_scores[dst_t].append(att)
                msg_vals[dst_t].append(v_proj)
                msg_dst[dst_t].append(dst_idx)

            next_dict = {}
            for nt, x in x_dict.items():
                if msg_scores[nt]:
                    all_scores = np.concatenate(msg_scores[nt], axis=0)
                    all_vals   = np.concatenate(msg_vals[nt], axis=0)
                    all_dst    = np.concatenate(msg_dst[nt], axis=0)

                    alpha = self._softmax_scatter(all_scores, all_dst, len(x))
                    out = np.zeros((len(x), heads, dim), dtype=np.float32)
                    np.add.at(out, all_dst, all_vals * alpha[:, :, None])
                    out = out.reshape(len(x), heads * dim)
                    out = out @ sd[f"{p}.out_lin.lins.{nt}.weight"].T + sd[f"{p}.out_lin.lins.{nt}.bias"]
                    skip_a = self._sigmoid(sd[f"{p}.skip.{nt}"])
                    h = skip_a * out + (1.0 - skip_a) * x
                else:
                    h = np.zeros_like(x)

                nw = sd[f"encoder.norms.{l}.{nt}.weight"]
                nb = sd[f"encoder.norms.{l}.{nt}.bias"]
                next_dict[nt] = self._relu(self._layer_norm(x + h, nw, nb))
            x_dict = next_dict

        return x_dict["business"]

    def _predict_all_scores(self) -> np.ndarray:
        """Forward: HGTEncoder -> MultiCriteriaBusinessHead -> (B, n_criteria) scores in [1,5]."""
        sd = self.model_state
        z_biz = self._encode_all_businesses()  # (B, hidden)

        h1  = self._relu(z_biz @ sd["head.mlp.0.weight"].T + sd["head.mlp.0.bias"])
        raw = h1 @ sd["head.mlp.3.weight"].T + sd["head.mlp.3.bias"]

        crit_bias = sd.get("head.crit_bias")
        if crit_bias is not None:
            raw = raw + crit_bias

        biz_bias_w = sd.get("head.biz_bias.weight")
        if biz_bias_w is not None:
            warm = self.warm_biz_mask[:, None].astype(np.float32)
            raw  = raw + biz_bias_w * warm

        scores = 2.0 * np.tanh(raw) + 3.0
        return np.clip(scores, 1.0, 5.0)

    @property
    def biz_scores(self) -> np.ndarray:
        """Lazy-compute scores for ALL businesses once and cache."""
        if self._biz_scores_cache is None:
            self._biz_scores_cache = self._predict_all_scores()
        return self._biz_scores_cache

    # ─── TOPSIS + Entropy ──────────────────────────────────────────────────────
    @staticmethod
    def entropy_weights(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
        x = np.array(matrix, dtype=np.float64)
        x = x - x.min(axis=0, keepdims=True) + eps
        p = x / x.sum(axis=0, keepdims=True)
        n = max(x.shape[0], 2)
        H = -(p * np.log(np.maximum(p, eps))).sum(axis=0) / np.log(n)
        d = 1.0 - H
        return d / max(d.sum(), eps)

    @staticmethod
    def topsis(matrix: np.ndarray, weights: np.ndarray) -> np.ndarray:
        x = np.array(matrix, dtype=np.float64)
        w = np.maximum(np.array(weights, dtype=np.float64), 0)
        w /= max(w.sum(), 1e-12)
        denom = np.sqrt((x ** 2).sum(axis=0, keepdims=True))
        norm  = x / np.maximum(denom, 1e-12)
        wx    = norm * w
        d_best  = np.sqrt(((wx - wx.max(axis=0)) ** 2).sum(axis=1))
        d_worst = np.sqrt(((wx - wx.min(axis=0)) ** 2).sum(axis=1))
        return d_worst / np.maximum(d_best + d_worst, 1e-12)

    # ─── Keyword → candidate biz_ids ──────────────────────────────────────────
    @staticmethod
    def _normalize_vi(text: str) -> str:
        s = text.strip().lower().replace("đ", "d")
        s = unicodedata.normalize("NFD", s)
        return "".join(ch for ch in s if unicodedata.category(ch) != "Mn")

    def _keyword_filter(self, keyword: str) -> List[str]:
        kw = keyword.strip().lower()
        if not kw:
            return list(self.businesses.keys())
        kw_norm = self._normalize_vi(kw)
        # Expand aliases (hỗ trợ cả có dấu và không dấu)
        target_cats = set()
        for alias, cats in CATEGORY_ALIASES.items():
            alias_norm = self._normalize_vi(alias)
            if alias_norm in kw_norm or (len(kw_norm) >= 2 and kw_norm in alias_norm):
                target_cats.update(c.lower() for c in cats)
        matched = []
        for bid, b in self.businesses.items():
            name     = b["name"].lower()
            cats     = b["categories"].lower()
            district = b["district"].lower()
            address  = b["address"].lower()
            direct = (
                kw in name or kw in cats or kw in district or kw in address
                or kw_norm in self._normalize_vi(name)
                or kw_norm in self._normalize_vi(cats)
                or kw_norm in self._normalize_vi(district)
                or kw_norm in self._normalize_vi(address)
            )
            alias_match = any(tc in cats for tc in target_cats)
            if direct or alias_match:
                matched.append(bid)
        return matched

    # ─── Main recommend ────────────────────────────────────────────────────────
    def recommend(
        self,
        keyword: str = "",
        custom_weights: Optional[List[float]] = None,
        top_k: int = 10,
    ) -> Dict[str, Any]:
        # 1. Filter candidates
        candidates = self._keyword_filter(keyword)

        # 2. Get indices
        cand_idx = np.array(
            [self.biz2idx[bid] for bid in candidates if bid in self.biz2idx],
            dtype=np.int64
        )
        cand_bids = [bid for bid in candidates if bid in self.biz2idx]
        if len(cand_idx) == 0:
            return {"keyword": keyword, "recommendations": [], "entropy_weights": {}}

        # 3. Scores
        scores = self.biz_scores[cand_idx]   # (N, 4)

        # 4. Weights
        ew = self.entropy_weights(scores)
        if custom_weights and len(custom_weights) == self.n_criteria and sum(custom_weights) > 0:
            w = np.array(custom_weights, dtype=np.float64)
            w /= w.sum()
            is_entropy = False
        else:
            w = ew
            is_entropy = True

        # 5. TOPSIS
        topsis_scores = self.topsis(scores, w)
        ranked_idx    = np.argsort(-topsis_scores)[:top_k]

        recs = []
        for rank, j in enumerate(ranked_idx, 1):
            bid    = cand_bids[j]
            b_meta = self.businesses[bid]
            sc     = scores[j]
            recs.append({
                "rank":          rank,
                "business_id":   bid,
                "name":          b_meta["name"],
                "address":       b_meta["address"],
                "district":      b_meta["district"],
                "latitude":      b_meta["latitude"],
                "longitude":     b_meta["longitude"],
                "categories":    b_meta["categories"],
                "stars":         b_meta["stars"],
                "review_count":  b_meta["review_count"],
                "topsis_score":  round(float(topsis_scores[j]), 4),
                "scores": {c: round(float(sc[i]), 2) for i, c in enumerate(self.rating_cols)},
            })

        return {
            "keyword":          keyword,
            "is_entropy_mode":  is_entropy,
            "entropy_weights":  {c: round(float(ew[i]), 4) for i, c in enumerate(self.rating_cols)},
            "weights_used":     {c: round(float(w[i]),  4) for i, c in enumerate(self.rating_cols)},
            "total_candidates": len(cand_idx),
            "recommendations":  recs,
        }

    # ─── Map / static endpoints ────────────────────────────────────────────────
    def get_all_businesses_light(self, limit: int = 1500) -> List[Dict]:
        result = []
        for bid, b in list(self.businesses.items())[:limit]:
            result.append({
                "business_id": bid,
                "name":        b["name"],
                "district":    b["district"],
                "latitude":    b["latitude"],
                "longitude":   b["longitude"],
                "categories":  b["categories"],
                "stars":       b["stars"],
            })
        return result

    def get_districts(self) -> List[str]:
        return sorted(self.dist2idx.keys())

    def get_categories(self) -> List[str]:
        return sorted(self.cat2idx.keys())
