from pathlib import Path
import numpy as np
import pandas as pd

from transformers import AutoTokenizer, AutoModel
import torch

from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from xgboost import XGBRegressor

# ========= 路径配置 =========
DATA_DIR  = Path("../../data")                  # 你的 5 个 tsv 文件目录
MODEL_DIR = Path("../../model/matbert-base-cased")  # 本地 matbert

# 可选：如果你在别的环境跑，确保路径存在
assert DATA_DIR.exists(), f"DATA_DIR not found: {DATA_DIR.resolve()}"
assert MODEL_DIR.exists(), f"MODEL_DIR not found: {MODEL_DIR.resolve()}"

# ========= 读取 TSV =========
material_samples       = pd.read_csv(DATA_DIR / "material_samples.tsv", sep="\t")
sample_dopants         = pd.read_csv(DATA_DIR / "sample_dopants.tsv", sep="\t")
sintering_steps        = pd.read_csv(DATA_DIR / "sintering_steps.tsv", sep="\t")
sample_crystal_phases  = pd.read_csv(DATA_DIR / "sample_crystal_phases.tsv", sep="\t")
crystal_structure_dict = pd.read_csv(DATA_DIR / "crystal_structure_dict.tsv", sep="\t")

# ========= 特征：晶型（多标签 one-hot，含主相标记） =========
ph = sample_crystal_phases.merge(
    crystal_structure_dict[["id", "code"]],
    left_on="crystal_id",
    right_on="id",
    how="left"
)
ph["present"] = 1
phase_any = ph.pivot_table(index="sample_id", columns="code", values="present", aggfunc="max", fill_value=0)
phase_any.columns = [f"phase_any_{c}" for c in phase_any.columns]

ph["major"] = ph["is_major_phase"].astype(int)
phase_major = ph.pivot_table(index="sample_id", columns="code", values="major", aggfunc="max", fill_value=0)
phase_major.columns = [f"phase_major_{c}" for c in phase_major.columns]

phase_feat = phase_any.join(phase_major, how="outer").reset_index()

# ========= 特征：掺杂（元素分数 pivot + 聚合统计） =========
dop = sample_dopants.copy()
dop["dopant_molar_fraction"] = dop["dopant_molar_fraction"].astype(float)

dop_pivot = dop.pivot_table(
    index="sample_id",
    columns="dopant_element",
    values="dopant_molar_fraction",
    aggfunc="sum",
    fill_value=0.0
)
dop_pivot.columns = [f"dopant_frac_{c}" for c in dop_pivot.columns]

def _weighted_avg(group, val_col, w_col):
    w = group[w_col].to_numpy(dtype=float)
    v = group[val_col].to_numpy(dtype=float)
    s = w.sum()
    return float((v * w).sum() / s) if s > 0 else np.nan

dop_agg = dop.groupby("sample_id").apply(
    lambda g: pd.Series({
        "n_dopants": g.shape[0],
        "dopant_total_frac": g["dopant_molar_fraction"].sum(),
        "dopant_wavg_radius": _weighted_avg(g, "dopant_ionic_radius", "dopant_molar_fraction"),
        "dopant_wavg_valence": _weighted_avg(g, "dopant_valence", "dopant_molar_fraction"),
    })
).reset_index()

dop_feat = dop_pivot.reset_index().merge(dop_agg, on="sample_id", how="outer")

# ========= 特征：烧结（多步骤聚合） =========
st = sintering_steps.copy()
st["sintering_temperature"] = st["sintering_temperature"].astype(float)
st["sintering_duration"] = st["sintering_duration"].astype(float)

st_sorted = st.sort_values(["sample_id", "step_order"])
last_step = st_sorted.groupby("sample_id").tail(1)[["sample_id", "sintering_temperature", "sintering_duration"]]
last_step = last_step.rename(columns={
    "sintering_temperature": "sinter_last_temp",
    "sintering_duration": "sinter_last_dur"
})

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

# ========= MatBERT：对 material_source_and_purity 做句向量 =========
def matbert_embed_texts(texts, model_dir: Path, batch_size=32, max_length=128, device=None):
    texts = ["" if (t is None or (isinstance(t, float) and np.isnan(t))) else str(t) for t in texts]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModel.from_pretrained(str(model_dir))
    model.to(device)
    model.eval()

    all_vecs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            enc = tokenizer(
                batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc)  # last_hidden_state: [B, T, H]
            last = out.last_hidden_state

            mask = enc["attention_mask"].unsqueeze(-1).expand(last.size()).float()
            summed = (last * mask).sum(dim=1)
            denom = mask.sum(dim=1).clamp(min=1e-9)
            mean_pool = summed / denom  # [B, H]

            all_vecs.append(mean_pool.cpu().numpy())

    return np.vstack(all_vecs).astype(np.float32)

# 可选：缓存嵌入，避免每次重跑
EMB_CACHE = DATA_DIR / "matbert_material_source_and_purity.npy"

if EMB_CACHE.exists():
    emb = np.load(EMB_CACHE)
else:
    emb = matbert_embed_texts(material_samples["material_source_and_purity"].tolist(), MODEL_DIR, batch_size=32)
    np.save(EMB_CACHE, emb)

# ========= 合并所有特征 =========
base = material_samples[[
    "sample_id",
    "material_source_and_purity",
    "synthesis_method",
    "processing_route",
    "operating_temperature",
    "conductivity"
]].copy()

feat = base.merge(dop_feat, on="sample_id", how="left") \
    .merge(sinter_feat, on="sample_id", how="left") \
    .merge(phase_feat, on="sample_id", how="left")

# 类别列 one-hot（不强制，但通常有效）
feat = pd.get_dummies(feat, columns=["synthesis_method", "processing_route"], dummy_na=True)

# 目标值
y = feat["conductivity"].to_numpy(dtype=float)

# 用 log10 预测（电导率通常跨数量级；你也可改成直接预测）
y_log = np.log10(y)

# 取数值特征（去掉原始文本、目标）
drop_cols = ["material_source_and_purity", "conductivity"]
X_num = feat.drop(columns=drop_cols).set_index("sample_id")
X_num = X_num.apply(pd.to_numeric, errors="coerce").fillna(0.0)

# 拼接：数值特征 + MatBERT 向量
X = np.hstack([X_num.to_numpy(dtype=np.float32), emb])

# ========= 训练/验证划分 =========
X_train, X_test, y_train, y_test = train_test_split(
    X, y_log, test_size=0.2, random_state=42
)

# 可选：对 BERT 向量做 PCA 降维（减少噪声/过拟合）
# 如果不想降维，把这段注释掉，并直接用 X_train/X_test 训练即可
n_num = X_num.shape[1]
pca_dim = 64

pca = PCA(n_components=pca_dim, random_state=42)
X_train_emb = pca.fit_transform(X_train[:, n_num:])
X_test_emb  = pca.transform(X_test[:, n_num:])

X_train2 = np.hstack([X_train[:, :n_num], X_train_emb])
X_test2  = np.hstack([X_test[:, :n_num],  X_test_emb])

# ========= XGBoost 回归 =========
model = XGBRegressor(
    n_estimators=3000,
    learning_rate=0.03,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    objective="reg:squarederror",
    random_state=42,
    tree_method="hist"
)

model.fit(
    X_train2, y_train,
    eval_set=[(X_test2, y_test)],
    verbose=False
)

# ========= 评估（还原到原始电导率单位） =========
pred_log = model.predict(X_test2)
pred = 10 ** pred_log
true = 10 ** y_test

rmse = np.sqrt(mean_squared_error(true, pred))

mae  = mean_absolute_error(true, pred)
r2   = r2_score(true, pred)

print(f"RMSE: {rmse:.6g}")
print(f"MAE : {mae:.6g}")
print(f"R^2 : {r2:.4f}")
