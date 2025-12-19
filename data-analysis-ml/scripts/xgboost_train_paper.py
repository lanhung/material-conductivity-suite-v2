
"""
xgboost_train_paper.py

A "paper-ready" training script that fuses the strengths of:
- xgboost_train_gpt.py (richer structured features, masked pooling, embedding cache, PCA)
- xgboost_train_gemini.py (early stopping, plots)

Key reproducibility / anti-leakage choices for a paper:
- Train/Val/Test split (val used only for early stopping; test held out)
- OneHotEncoder is fit on TRAIN only (handle_unknown='ignore')
- PCA is fit on TRAIN text embeddings only

Expected input TSVs in DATA_DIR:
- material_samples.tsv
- sample_dopants.tsv
- sintering_steps.tsv
- sample_crystal_phases.tsv
- crystal_structure_dict.tsv

Author: merged by ChatGPT
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple, Optional, List

import numpy as np
import pandas as pd

import torch
from transformers import AutoTokenizer, AutoModel

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
import joblib

from xgboost import XGBRegressor


# ----------------------------
# Utilities
# ----------------------------
def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def ensure_columns(df: pd.DataFrame, required: List[str], df_name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"{df_name} is missing required columns: {missing}")


# ----------------------------
# Load TSVs
# ----------------------------
def load_tsvs(data_dir: Path) -> Dict[str, pd.DataFrame]:
    files = {
        "material_samples": "material_samples.tsv",
        "sample_dopants": "sample_dopants.tsv",
        "sintering_steps": "sintering_steps.tsv",
        "sample_crystal_phases": "sample_crystal_phases.tsv",
        "crystal_structure_dict": "crystal_structure_dict.tsv",
    }
    out: Dict[str, pd.DataFrame] = {}
    for k, fn in files.items():
        p = data_dir / fn
        if not p.exists():
            raise FileNotFoundError(f"Missing TSV: {p.resolve()}")
        out[k] = pd.read_csv(p, sep="\t")
    return out


# ----------------------------
# Feature engineering
# ----------------------------
def build_phase_features(
    sample_crystal_phases: pd.DataFrame,
    crystal_structure_dict: pd.DataFrame,
) -> pd.DataFrame:
    """
    Produces:
      - phase_any_<code>: whether the phase appears (0/1)
      - phase_major_<code>: whether the phase is a major phase (0/1)
    """
    ensure_columns(sample_crystal_phases, ["sample_id", "crystal_id", "is_major_phase"], "sample_crystal_phases")
    # code is more compact/stable than full_name for column naming
    ensure_columns(crystal_structure_dict, ["id", "code"], "crystal_structure_dict")

    ph = sample_crystal_phases.merge(
        crystal_structure_dict[["id", "code"]],
        left_on="crystal_id",
        right_on="id",
        how="left",
    )
    # If mapping missing, label as unknown
    ph["code"] = ph["code"].fillna("UNKNOWN").astype(str)

    ph["present"] = 1
    phase_any = ph.pivot_table(
        index="sample_id",
        columns="code",
        values="present",
        aggfunc="max",
        fill_value=0,
    )
    phase_any.columns = [f"phase_any_{c}" for c in phase_any.columns]

    ph["major"] = ph["is_major_phase"].astype(int)
    phase_major = ph.pivot_table(
        index="sample_id",
        columns="code",
        values="major",
        aggfunc="max",
        fill_value=0,
    )
    phase_major.columns = [f"phase_major_{c}" for c in phase_major.columns]

    phase_feat = phase_any.join(phase_major, how="outer").reset_index()
    return phase_feat


def _weighted_avg(group: pd.DataFrame, val_col: str, w_col: str) -> float:
    w = group[w_col].to_numpy(dtype=float)
    v = group[val_col].to_numpy(dtype=float)
    mask = np.isfinite(w) & np.isfinite(v)
    w = w[mask]
    v = v[mask]
    s = w.sum()
    if s <= 0:
        return 0.0
    return float((w * v).sum() / s)


def build_dopant_features(sample_dopants: pd.DataFrame) -> pd.DataFrame:
    """
    Produces:
      - dopant_frac_<element>: sum molar fraction per element
      - n_dopants: number of dopant entries (rows) for sample
      - dopant_total_frac: sum dopant molar fraction
      - dopant_wavg_radius: weighted avg ionic radius by molar fraction
      - dopant_wavg_valence: weighted avg valence by molar fraction
    """
    ensure_columns(
        sample_dopants,
        ["sample_id", "dopant_element", "dopant_molar_fraction", "dopant_ionic_radius", "dopant_valence"],
        "sample_dopants",
    )

    dop = sample_dopants.copy()
    dop["dopant_molar_fraction"] = pd.to_numeric(dop["dopant_molar_fraction"], errors="coerce").fillna(0.0)

    # Ensure numeric for weighted stats
    dop["dopant_ionic_radius"] = pd.to_numeric(dop["dopant_ionic_radius"], errors="coerce")
    dop["dopant_valence"] = pd.to_numeric(dop["dopant_valence"], errors="coerce")

    dop_pivot = dop.pivot_table(
        index="sample_id",
        columns="dopant_element",
        values="dopant_molar_fraction",
        aggfunc="sum",
        fill_value=0.0,
    )
    dop_pivot.columns = [f"dopant_frac_{c}" for c in dop_pivot.columns]

    # Vectorized aggregation (avoids pandas GroupBy.apply deprecation warnings)
    frac = dop["dopant_molar_fraction"].to_numpy(dtype=float)
    rad = dop["dopant_ionic_radius"].to_numpy(dtype=float)
    val = dop["dopant_valence"].to_numpy(dtype=float)

    mask_r = np.isfinite(frac) & np.isfinite(rad)
    mask_v = np.isfinite(frac) & np.isfinite(val)

    dop["_num_r"] = np.where(mask_r, frac * rad, 0.0)
    dop["_den_r"] = np.where(mask_r, frac, 0.0)
    dop["_num_v"] = np.where(mask_v, frac * val, 0.0)
    dop["_den_v"] = np.where(mask_v, frac, 0.0)

    g = dop.groupby("sample_id", sort=False)
    dop_agg = g.agg(
        n_dopants=("dopant_element", "size"),
        dopant_total_frac=("dopant_molar_fraction", "sum"),
        _num_r=("_num_r", "sum"),
        _den_r=("_den_r", "sum"),
        _num_v=("_num_v", "sum"),
        _den_v=("_den_v", "sum"),
    ).reset_index()

    dop_agg["dopant_wavg_radius"] = np.where(
        dop_agg["_den_r"].to_numpy(dtype=float) > 0,
        dop_agg["_num_r"].to_numpy(dtype=float) / dop_agg["_den_r"].to_numpy(dtype=float),
        0.0,
    )
    dop_agg["dopant_wavg_valence"] = np.where(
        dop_agg["_den_v"].to_numpy(dtype=float) > 0,
        dop_agg["_num_v"].to_numpy(dtype=float) / dop_agg["_den_v"].to_numpy(dtype=float),
        0.0,
    )

    dop_agg = dop_agg.drop(columns=["_num_r", "_den_r", "_num_v", "_den_v"])

    dop_feat = dop_pivot.reset_index().merge(dop_agg, on="sample_id", how="outer")
    return dop_feat


def build_sinter_features(sintering_steps: pd.DataFrame) -> pd.DataFrame:
    """
    Produces:
      - n_sinter_steps
      - sinter_temp_max/min/mean
      - sinter_dur_sum/max/mean
      - sinter_last_temp / sinter_last_dur (last step by step_order)
    """
    ensure_columns(sintering_steps, ["sample_id", "step_order", "sintering_temperature", "sintering_duration"], "sintering_steps")

    st = sintering_steps.copy()
    st["sintering_temperature"] = pd.to_numeric(st["sintering_temperature"], errors="coerce")
    st["sintering_duration"] = pd.to_numeric(st["sintering_duration"], errors="coerce")

    st_sorted = st.sort_values(["sample_id", "step_order"])
    last_step = st_sorted.groupby("sample_id").tail(1)[["sample_id", "sintering_temperature", "sintering_duration"]]
    last_step = last_step.rename(
        columns={
            "sintering_temperature": "sinter_last_temp",
            "sintering_duration": "sinter_last_dur",
        }
    )

    st_agg = st.groupby("sample_id").agg(
        n_sinter_steps=("step_order", "count"),
        sinter_temp_max=("sintering_temperature", "max"),
        sinter_temp_min=("sintering_temperature", "min"),
        sinter_temp_mean=("sintering_temperature", "mean"),
        sinter_dur_sum=("sintering_duration", "sum"),
        sinter_dur_max=("sintering_duration", "max"),
        sinter_dur_mean=("sintering_duration", "mean"),
    ).reset_index()

    sinter_feat = st_agg.merge(last_step, on="sample_id", how="left")
    return sinter_feat


def build_model_table(
    material_samples: pd.DataFrame,
    dop_feat: pd.DataFrame,
    sinter_feat: pd.DataFrame,
    phase_feat: pd.DataFrame,
    categorical_cols: List[str],
) -> pd.DataFrame:
    required = ["sample_id", "material_source_and_purity", "conductivity"]
    ensure_columns(material_samples, required, "material_samples")
    # optional columns are handled gracefully
    df = material_samples.copy()
    df = df.merge(dop_feat, on="sample_id", how="left")
    df = df.merge(sinter_feat, on="sample_id", how="left")
    df = df.merge(phase_feat, on="sample_id", how="left")

    # Ensure categorical cols exist (if missing, create empty)
    for c in categorical_cols:
        if c not in df.columns:
            df[c] = np.nan

    return df


# ----------------------------
# MatBERT embedding (masked mean pooling) + cache
# ----------------------------
@torch.no_grad()
def matbert_embed_texts(
    texts: List[str],
    model_dir: Path,
    batch_size: int = 32,
    max_length: int = 128,
    device: Optional[str] = None,
) -> np.ndarray:
    texts = ["" if (t is None or (isinstance(t, float) and np.isnan(t))) else str(t) for t in texts]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModel.from_pretrained(str(model_dir))
    model.to(device)
    model.eval()

    all_vecs: List[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)

        out = model(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = out.last_hidden_state  # (B, L, H)

        mask = attention_mask.unsqueeze(-1).type_as(last_hidden)  # (B, L, 1)
        summed = (last_hidden * mask).sum(dim=1)                  # (B, H)
        denom = mask.sum(dim=1).clamp(min=1e-6)                   # (B, 1)
        pooled = summed / denom                                   # (B, H)

        all_vecs.append(pooled.detach().cpu().numpy().astype(np.float32))

    return np.vstack(all_vecs)


def get_or_compute_embeddings(
    texts: List[str],
    model_dir: Path,
    cache_path: Optional[Path],
    batch_size: int,
    max_length: int,
    device: Optional[str],
) -> np.ndarray:
    if cache_path is not None and cache_path.exists():
        emb = np.load(cache_path)
        if emb.shape[0] == len(texts):
            return emb.astype(np.float32)
        # shape mismatch -> recompute
    emb = matbert_embed_texts(
        texts=texts,
        model_dir=model_dir,
        batch_size=batch_size,
        max_length=max_length,
        device=device,
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, emb)
    return emb


# ----------------------------
# Structured preprocessing (train-only fit)
# ----------------------------
def build_struct_preprocessor(
    df_struct: pd.DataFrame,
    categorical_cols: List[str],
) -> ColumnTransformer:
    # numeric columns: everything except categorical/text/label/id
    num_cols = [c for c in df_struct.columns if c not in categorical_cols]
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    pre = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return pre


# ----------------------------
# Training
# ----------------------------
def train_xgb_with_early_stopping(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    params_override: Optional[Dict] = None,
) -> XGBRegressor:
    params = dict(
        objective="reg:squarederror",
        n_estimators=3000,        # upper bound; early stopping will pick best_iteration
        learning_rate=0.03,
        max_depth=4,
        subsample=0.7,
        colsample_bytree=0.7,
        reg_alpha=0.1,
        reg_lambda=5.0,
        min_child_weight=3,
        tree_method="hist",
        n_jobs=-1,
        random_state=seed,
        early_stopping_rounds=50,
    )
    if params_override:
        params.update(params_override)

    model = XGBRegressor(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    return model


def evaluate_all(
    y_true_log: np.ndarray,
    y_pred_log: np.ndarray,
) -> Dict[str, float]:
    # log-domain metrics
    out = {
        "rmse_log": rmse(y_true_log, y_pred_log),
        "mae_log": float(mean_absolute_error(y_true_log, y_pred_log)),
        "r2_log": float(r2_score(y_true_log, y_pred_log)),
    }

    # back to conductivity domain
    y_true = np.power(10.0, y_true_log)
    y_pred = np.power(10.0, y_pred_log)

    out.update(
        {
            "rmse_sigma": rmse(y_true, y_pred),
            "mae_sigma": float(mean_absolute_error(y_true, y_pred)),
            "r2_sigma": float(r2_score(y_true, y_pred)),
        }
    )
    return out


# ----------------------------
# Main
# ----------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="../data")
    ap.add_argument("--model_dir", type=str, default="../model/matbert-base-cased")
    ap.add_argument("--out_dir", type=str, default="./runs/paper_xgb")
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--test_size", type=float, default=0.15)
    ap.add_argument("--val_size", type=float, default=0.15)  # fraction of full data

    ap.add_argument("--use_text", action="store_true", help="include MatBERT features")
    ap.add_argument("--pca_dim", type=int, default=32, help="PCA components for text embeddings (train-fit). Use 0 to disable.")
    ap.add_argument("--embed_cache", type=str, default="embeddings_matbert.npy")

    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_length", type=int, default=128)

    ap.add_argument("--plot", action="store_true", help="show scatter + top-20 importance")
    ap.add_argument("--save_model", action="store_true", help="save XGB model + preprocessors + metrics to out_dir")

    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    set_global_seed(args.seed)

    tsv = load_tsvs(data_dir)

    categorical_cols = ["synthesis_method", "processing_route"]

    phase_feat = build_phase_features(tsv["sample_crystal_phases"], tsv["crystal_structure_dict"])
    dop_feat = build_dopant_features(tsv["sample_dopants"])
    sinter_feat = build_sinter_features(tsv["sintering_steps"])
    df = build_model_table(tsv["material_samples"], dop_feat, sinter_feat, phase_feat, categorical_cols)

    # Filter: must have label
    df_model = df.dropna(subset=["conductivity"]).copy()
    df_model["conductivity"] = pd.to_numeric(df_model["conductivity"], errors="coerce")
    df_model = df_model.dropna(subset=["conductivity"]).copy()
    if (df_model["conductivity"] <= 0).any():
        # log10 requires positive conductivity
        df_model = df_model[df_model["conductivity"] > 0].copy()

    # Target: log10(conductivity)
    y_log = np.log10(df_model["conductivity"].to_numpy(dtype=float))

    # Structured features base (exclude id/text/label)
    drop_cols = ["sample_id", "reference", "material_source_and_purity", "conductivity"]
    drop_cols = [c for c in drop_cols if c in df_model.columns]
    df_struct = df_model.drop(columns=drop_cols).copy()

    # Split: train/val/test (val used for early stopping; test held out)
    X_idx = np.arange(len(df_model))
    idx_trainval, idx_test = train_test_split(
        X_idx,
        test_size=args.test_size,
        random_state=args.seed,
        shuffle=True,
    )
    # val_size is fraction of full data; convert to fraction of trainval
    val_ratio_in_trainval = args.val_size / max(1e-9, (1.0 - args.test_size))
    idx_train, idx_val = train_test_split(
        idx_trainval,
        test_size=val_ratio_in_trainval,
        random_state=args.seed,
        shuffle=True,
    )

    # Fit structured preprocessor on TRAIN only
    pre = build_struct_preprocessor(df_struct, categorical_cols)
    pre.fit(df_struct.iloc[idx_train])

    Xs_train = pre.transform(df_struct.iloc[idx_train]).astype(np.float32)
    Xs_val = pre.transform(df_struct.iloc[idx_val]).astype(np.float32)
    Xs_test = pre.transform(df_struct.iloc[idx_test]).astype(np.float32)

    # Text features (optional)
    if args.use_text:
        if not model_dir.exists():
            raise FileNotFoundError(f"MatBERT model_dir not found: {model_dir.resolve()}")

        texts = df_model["material_source_and_purity"].tolist()
        cache_path = out_dir / args.embed_cache if args.embed_cache else None
        emb = get_or_compute_embeddings(
            texts=texts,
            model_dir=model_dir,
            cache_path=cache_path,
            batch_size=args.batch_size,
            max_length=args.max_length,
            device=None,
        )

        if args.pca_dim and args.pca_dim > 0:
            pca = PCA(n_components=args.pca_dim, random_state=args.seed)
            pca.fit(emb[idx_train])  # train-only fit
            Xt_train = pca.transform(emb[idx_train]).astype(np.float32)
            Xt_val = pca.transform(emb[idx_val]).astype(np.float32)
            Xt_test = pca.transform(emb[idx_test]).astype(np.float32)
        else:
            pca = None
            Xt_train = emb[idx_train].astype(np.float32)
            Xt_val = emb[idx_val].astype(np.float32)
            Xt_test = emb[idx_test].astype(np.float32)

        X_train = np.hstack([Xs_train, Xt_train])
        X_val = np.hstack([Xs_val, Xt_val])
        X_test = np.hstack([Xs_test, Xt_test])
    else:
        pca = None
        X_train, X_val, X_test = Xs_train, Xs_val, Xs_test

    y_train = y_log[idx_train]
    y_val = y_log[idx_val]
    y_test = y_log[idx_test]

    model = train_xgb_with_early_stopping(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        seed=args.seed,
        params_override=None,
    )

    # Predict
    pred_train = model.predict(X_train)
    pred_val = model.predict(X_val)
    pred_test = model.predict(X_test)

    metrics = {
        "train": evaluate_all(y_train, pred_train),
        "val": evaluate_all(y_val, pred_val),
        "test": evaluate_all(y_test, pred_test),
        "best_iteration": int(getattr(model, "best_iteration", -1)) if getattr(model, "best_iteration", None) is not None else -1,
    }

    print(json.dumps(metrics, indent=2, ensure_ascii=False))

    # Optional plots
    if args.plot:
        import matplotlib.pyplot as plt
        from xgboost import plot_importance

        plt.figure(figsize=(8, 6))
        plt.scatter(y_test, pred_test, alpha=0.6)
        lo = float(min(y_test.min(), pred_test.min()))
        hi = float(max(y_test.max(), pred_test.max()))
        plt.plot([lo, hi], [lo, hi], linestyle="--", linewidth=2)
        plt.xlabel("Actual Log10(Conductivity)")
        plt.ylabel("Predicted Log10(Conductivity)")
        plt.title(f"XGBoost (test R2={metrics['test']['r2_log']:.3f})")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

        plt.figure(figsize=(10, 8))
        plot_importance(model, max_num_features=20, height=0.5, importance_type="weight")
        plt.title("Top 20 Feature Importance (weight)")
        plt.tight_layout()
        plt.show()

    if args.save_model:
        # Save artifacts (paper-friendly)
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        # Some xgboost/sklearn version combinations raise
        # TypeError: `_estimator_type` undefined in XGBRegressor.save_model().
        # Saving via the underlying Booster is robust across versions.
        try:
            model.save_model(str(out_dir / "xgb_model.json"))
        except TypeError:
            model.get_booster().save_model(str(out_dir / "xgb_model.json"))

        # Also persist the sklearn wrapper for convenience (predict() etc.).
        joblib.dump(model, out_dir / "xgb_model.joblib")
        joblib.dump(pre, out_dir / "structured_preprocessor.joblib")
        if pca is not None:
            joblib.dump(pca, out_dir / "text_pca.joblib")


if __name__ == "__main__":
    import sys

    # Paper defaults: run with text features + PCA(64) + save artifacts + plots
    # when the user does not pass any CLI arguments.
    if len(sys.argv) == 1:
        sys.argv += [
            "--data_dir", "../data",
            "--model_dir", "../model/matbert-base-cased",
            "--out_dir", "./runs/paper_xgb",
            "--use_text",
            "--pca_dim", "64",
            "--save_model",
            "--plot",
        ]

    main()
