import numpy as np
import pandas as pd
import torch
import xgboost as xgb
import matplotlib.pyplot as plt
from pathlib import Path
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==========================================
# 1. 全局配置 (Configuration)
# ==========================================
# 请修改为你实际的路径
DATA_DIR  = Path("../../data")
MODEL_DIR = Path("../../model/matbert-base-cased")

# 绘图风格设置 (为了论文美观)
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'sans-serif' # 论文通常用无衬线字体

# 检查路径
if not DATA_DIR.exists():
    raise FileNotFoundError(f"数据目录不存在: {DATA_DIR.resolve()}")
if not MODEL_DIR.exists():
    # 如果本地没有模型，尝试改为 HuggingFace 在线模型名称，如 "m3rg-iitd/matbert"
    print(f"警告: 本地模型路径 {MODEL_DIR} 不存在，请检查。")

# ==========================================
# 2. 数据读取与特征工程 (Feature Engineering)
# ==========================================
print(">>> 正在读取数据并构建物理特征...")

material_samples       = pd.read_csv(DATA_DIR / "material_samples.tsv", sep="\t")
sample_dopants         = pd.read_csv(DATA_DIR / "sample_dopants.tsv", sep="\t")
sintering_steps        = pd.read_csv(DATA_DIR / "sintering_steps.tsv", sep="\t")
sample_crystal_phases  = pd.read_csv(DATA_DIR / "sample_crystal_phases.tsv", sep="\t")
crystal_structure_dict = pd.read_csv(DATA_DIR / "crystal_structure_dict.tsv", sep="\t")

# --- A. 晶型特征 (Phases) ---
ph = sample_crystal_phases.merge(
    crystal_structure_dict[["id", "code"]], left_on="crystal_id", right_on="id", how="left"
)
# 区分“是否存在”和“是否为主相”
ph["present"] = 1
phase_any = ph.pivot_table(index="sample_id", columns="code", values="present", aggfunc="max", fill_value=0).add_prefix("phase_any_")

ph["major"] = ph["is_major_phase"].astype(int)
phase_major = ph.pivot_table(index="sample_id", columns="code", values="major", aggfunc="max", fill_value=0).add_prefix("phase_major_")

phase_feat = phase_any.join(phase_major, how="outer").reset_index()

# --- B. 掺杂特征 (Dopants) ---
# 计算加权价态和半径，这对解释电导率机制至关重要
dop = sample_dopants.copy()
dop["dopant_molar_fraction"] = dop["dopant_molar_fraction"].astype(float)

# 1. 元素具体含量
dop_pivot = dop.pivot_table(index="sample_id", columns="dopant_element", values="dopant_molar_fraction", aggfunc="sum", fill_value=0.0).add_prefix("dopant_frac_")

# 2. 物理统计量 (加权平均)
def _weighted_avg(group, val_col, w_col):
    w = group[w_col].to_numpy(dtype=float)
    v = group[val_col].to_numpy(dtype=float)
    s = w.sum()
    return float((v * w).sum() / s) if s > 0 else np.nan

dop_agg = dop.groupby("sample_id").apply(lambda g: pd.Series({
    "n_dopants": g.shape[0],
    "dopant_total_frac": g["dopant_molar_fraction"].sum(),
    "dopant_wavg_radius": _weighted_avg(g, "dopant_ionic_radius", "dopant_molar_fraction"),
    "dopant_wavg_valence": _weighted_avg(g, "dopant_valence", "dopant_molar_fraction"), # 关键物理特征
})).reset_index()

dop_feat = dop_pivot.reset_index().merge(dop_agg, on="sample_id", how="outer")

# --- C. 烧结特征 (Sintering) ---
# 提取最后一步工艺（决定最终微观结构）
st = sintering_steps.sort_values(["sample_id", "step_order"])
last_step = st.groupby("sample_id").tail(1)[["sample_id", "sintering_temperature", "sintering_duration"]]
last_step = last_step.rename(columns={"sintering_temperature": "sinter_last_temp", "sintering_duration": "sinter_last_dur"})

# 聚合统计
st_agg = st.groupby("sample_id").agg(
    n_sinter_steps=("step_order", "count"),
    sinter_temp_max=("sintering_temperature", "max"),
    sinter_dur_sum=("sintering_duration", "sum"),
).reset_index()

sinter_feat = st_agg.merge(last_step, on="sample_id", how="left")

# --- D. 合并结构化特征 ---
base = material_samples[["sample_id", "material_source_and_purity", "synthesis_method", "processing_route", "conductivity"]].copy()
feat = base.merge(dop_feat, on="sample_id", how="left") \
    .merge(sinter_feat, on="sample_id", how="left") \
    .merge(phase_feat, on="sample_id", how="left")

# 类别 One-Hot
feat = pd.get_dummies(feat, columns=["synthesis_method", "processing_route"], dummy_na=True)

# 清洗：去除没有目标值的数据
feat = feat.dropna(subset=["conductivity"])
y = feat["conductivity"].to_numpy(dtype=float)
y_log = np.log10(y) # 使用 Log10 作为训练目标

# ==========================================
# 3. NLP 特征提取 (MatBERT + PCA)
# ==========================================
# 严谨的学术处理：Masked Mean Pooling + PCA
print(">>> 正在处理 MatBERT 文本特征...")

def get_matbert_embeddings(texts, model_path):
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModel.from_pretrained(str(model_path))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    vecs = []
    batch_size = 32
    # 填充空文本
    texts = [str(t) if pd.notnull(t) else "" for t in texts]

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)

            out = model(input_ids=input_ids, attention_mask=attention_mask)
            last_hidden = out.last_hidden_state # [B, L, 768]

            # Masked Mean Pooling: 只对非Padding部分求均值 (学术标准做法)
            mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
            sum_embeddings = torch.sum(last_hidden * mask, 1)
            sum_mask = torch.clamp(mask.sum(1), min=1e-9)
            mean_embeddings = sum_embeddings / sum_mask

            vecs.append(mean_embeddings.cpu().numpy())

    return np.vstack(vecs)

# 缓存机制：避免重复跑模型
EMB_CACHE = DATA_DIR / "matbert_cache.npy"
raw_texts = feat["material_source_and_purity"].tolist()

if EMB_CACHE.exists():
    print("加载缓存的 Embedding...")
    emb_full = np.load(EMB_CACHE)
else:
    print("开始提取 Embedding (可能需要几分钟)...")
    emb_full = get_matbert_embeddings(raw_texts, MODEL_DIR)
    np.save(EMB_CACHE, emb_full)

# ==========================================
# 4. 数据集构建与训练
# ==========================================
# 分离数值特征
drop_cols = ["sample_id", "material_source_and_purity", "conductivity"]
X_structure = feat.drop(columns=drop_cols).fillna(0.0)
feature_names_structure = list(X_structure.columns) # 保存特征名用于绘图

# 划分数据集 (在 PCA 之前划分，防止数据泄露)
X_struc_train, X_struc_test, X_nlp_train, X_nlp_test, y_train, y_test = train_test_split(
    X_structure.values, emb_full, y_log, test_size=0.2, random_state=42
)

# PCA 降维 (针对 NLP 特征)
pca_dim = 64
print(f">>> 对 MatBERT 向量进行 PCA 降维 (768 -> {pca_dim})...")
pca = PCA(n_components=pca_dim, random_state=42)
X_nlp_train_pca = pca.fit_transform(X_nlp_train)
X_nlp_test_pca  = pca.transform(X_nlp_test)

# 拼接最终特征
X_train = np.hstack([X_struc_train, X_nlp_train_pca])
X_test  = np.hstack([X_struc_test,  X_nlp_test_pca])

# 生成最终的特征名称列表
pca_names = [f"Text_PCA_{i}" for i in range(pca_dim)]
final_feature_names = feature_names_structure + pca_names

print(f"最终特征数量: {X_train.shape[1]} (物理: {len(feature_names_structure)} + NLP: {pca_dim})")

# XGBoost 训练
print(">>> 开始训练 XGBoost...")
model = xgb.XGBRegressor(
    n_estimators=3000,
    learning_rate=0.03,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.7,
    reg_lambda=1.0,
    objective="reg:squarederror",
    n_jobs=-1,
    random_state=42,
    tree_method="hist",  # 加速
    early_stopping_rounds=50
)

model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=500
)

# ==========================================
# 5. 评估与可视化 (Paper-Quality Figures)
# ==========================================
print("\n>>> 正在生成图表...")

# 预测与还原
pred_log = model.predict(X_test)
pred_real = 10 ** pred_log
true_real = 10 ** y_test

# 计算指标
rmse_log = np.sqrt(mean_squared_error(y_test, pred_log))
r2_log = r2_score(y_test, pred_log)
mae_real = mean_absolute_error(true_real, pred_real)

print(f"=== 最终结果 ===")
print(f"Log10 Space - R^2 : {r2_log:.4f}")
print(f"Log10 Space - RMSE: {rmse_log:.4f}")
print(f"Real Space  - MAE : {mae_real:.4g} S/cm")

# --- 图 1: 预测值 vs 真实值 (对数坐标) ---
plt.figure(figsize=(7, 6))
plt.scatter(true_real, pred_real, alpha=0.6, edgecolors='w', s=60, c='#2b7bba')

# 绘制对角线
min_val = min(true_real.min(), pred_real.min())
max_val = max(true_real.max(), pred_real.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Ideal Fit')

plt.xscale('log')
plt.yscale('log')
plt.xlabel('Experimental Conductivity (S/cm)', fontsize=12)
plt.ylabel('Predicted Conductivity (S/cm)', fontsize=12)
plt.title(f'XGBoost Model Performance\n($R^2={r2_log:.3f}$)', fontsize=14)
plt.legend()
plt.tight_layout()
plt.savefig(DATA_DIR / "fig1_prediction_accuracy.png", dpi=300)
print("已保存: fig1_prediction_accuracy.png")

# --- 图 2: 特征重要性 (Top 20) ---
# 必须先给模型赋予特征名，plot_importance 才能显示名字而不是 f0, f1
model.get_booster().feature_names = final_feature_names

plt.figure(figsize=(10, 8))
xgb.plot_importance(model, max_num_features=20, importance_type='weight',
                    height=0.6, grid=False, title='Top 20 Feature Importance')
plt.xlabel('F Score (Weight)', fontsize=12)
plt.title('Feature Importance Analysis', fontsize=14)
plt.tight_layout()
plt.savefig(DATA_DIR / "fig2_feature_importance.png", dpi=300)
print("已保存: fig2_feature_importance.png")

plt.show()