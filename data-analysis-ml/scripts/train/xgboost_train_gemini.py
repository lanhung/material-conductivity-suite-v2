import pandas as pd
import numpy as np
import os
import torch
import xgboost as xgb
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# ============================
# 1. 配置路径
# ============================
DATA_DIR = '../../data'  # 数据文件所在目录
MODEL_PATH = '../../model/matbert-base-cased'  # 您的本地 MatBERT 模型路径

# ============================
# 2. 加载数据
# ============================
def load_data(filename):
    path = os.path.join(DATA_DIR, filename)
    if os.path.exists(path):
        return pd.read_csv(path, sep='\t')
    else:
        print(f"警告: 文件 {filename} 不存在！")
        return None

print("正在加载数据...")
df_samples = load_data('material_samples.tsv')
df_dopants = load_data('sample_dopants.tsv')
df_phases = load_data('sample_crystal_phases.tsv')
df_sintering = load_data('sintering_steps.tsv')
df_dict = load_data('crystal_structure_dict.tsv')

# 检查一下主表数据量
print(f"数据加载完成。样本总数: {len(df_samples)}")
df_samples.head(2)
print("正在进行结构化特征工程...")

# --- A. 处理掺杂 (Dopants) ---
# 1. 计算物理统计量：总掺杂量 & 加权平均离子半径
# 加权半径 = Σ(半径 * 摩尔分数) / Σ(摩尔分数)
df_dopants['weighted_r'] = df_dopants['dopant_ionic_radius'] * df_dopants['dopant_molar_fraction']
dopant_agg = df_dopants.groupby('sample_id').agg(
    total_dopant_fraction=('dopant_molar_fraction', 'sum'),
    sum_weighted_r=('weighted_r', 'sum')
).reset_index()

dopant_agg['weighted_avg_ionic_radius'] = dopant_agg['sum_weighted_r'] / dopant_agg['total_dopant_fraction']
dopant_agg.drop(columns=['sum_weighted_r'], inplace=True)

# 2. 生成具体元素的掺杂列 (例如: dopant_frac_Y, dopant_frac_Sc)
dopant_pivot = df_dopants.pivot_table(
    index='sample_id',
    columns='dopant_element',
    values='dopant_molar_fraction',
    fill_value=0
).add_prefix('dopant_frac_')

# --- B. 处理晶相 (Phases) ---
# 1. 关联晶相名称
df_phases_named = pd.merge(df_phases, df_dict, left_on='crystal_id', right_on='id')
# 2. 生成 0/1 特征 (例如: phase_is_Cubic)
phase_pivot = df_phases_named.pivot_table(
    index='sample_id',
    columns='full_name',
    values='is_major_phase',
    aggfunc='max',
    fill_value=0
).add_prefix('phase_is_')

# --- C. 处理烧结工艺 (Sintering) ---
# 提取最高温度和总时间
sintering_agg = df_sintering.groupby('sample_id').agg(
    max_sintering_temp=('sintering_temperature', 'max'),
    total_sintering_duration=('sintering_duration', 'sum')
).reset_index()

# --- D. 合并到主表 ---
df_structured = df_samples.copy()
df_structured = df_structured.merge(dopant_agg, on='sample_id', how='left')
df_structured = df_structured.merge(dopant_pivot, on='sample_id', how='left')
df_structured = df_structured.merge(phase_pivot, on='sample_id', how='left')
df_structured = df_structured.merge(sintering_agg, on='sample_id', how='left')

# 填充特定列的缺失值 (未匹配到表示该特征为0，如无掺杂)
fill_cols = [c for c in df_structured.columns if 'dopant_' in c or 'phase_' in c]
df_structured[fill_cols] = df_structured[fill_cols].fillna(0)
df_structured['total_dopant_fraction'] = df_structured['total_dopant_fraction'].fillna(0)
df_structured['weighted_avg_ionic_radius'] = df_structured['weighted_avg_ionic_radius'].fillna(0)

# 注意：烧结温度缺失可能表示未烧结或数据缺失，暂时保留 NaN 让 XGBoost 处理或后续填充
print(f"结构化特征处理完毕。当前特征数: {df_structured.shape[1]}")
print(f"正在加载本地 MatBERT 模型: {MODEL_PATH} ...")

# 1. 加载本地模型和分词器
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModel.from_pretrained(MODEL_PATH)

    # 检查 GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"模型加载成功！使用设备: {device}")

except Exception as e:
    print(f"错误: 无法从 {MODEL_PATH} 加载模型。请检查路径。")
    print(f"详细错误: {e}")
    # 为了代码不中断，如果加载失败，这里定义一个空模型标记
    model = None

# 2. 定义特征提取函数
def extract_embeddings(text_list, model, tokenizer, batch_size=32):
    if model is None:
        return np.zeros((len(text_list), 768)) # 失败时的占位符

    all_embeddings = []
    model.eval() # 切换到评估模式

    # 分批处理以防内存溢出
    for i in tqdm(range(0, len(text_list), batch_size), desc="提取文本特征"):
        batch_texts = text_list[i:i+batch_size]

        # Tokenize
        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        # 获取 Last Hidden State 的均值作为句向量
        embeddings = outputs.last_hidden_state.mean(dim=1).cpu().numpy()
        all_embeddings.append(embeddings)

    return np.vstack(all_embeddings)

# 3. 执行提取
# 准备文本：填充空值，转换为字符串
raw_texts = df_structured['material_source_and_purity'].fillna("").astype(str).tolist()

if model is not None:
    matbert_vectors = extract_embeddings(raw_texts, model, tokenizer)

    # 转换为 DataFrame
    matbert_cols = [f'matbert_feat_{i}' for i in range(matbert_vectors.shape[1])]
    df_matbert = pd.DataFrame(matbert_vectors, columns=matbert_cols)

    # 合并到主表 (直接按索引合并，因为顺序未变)
    df_final = pd.concat([df_structured.reset_index(drop=True), df_matbert], axis=1)
    print(f"MatBERT 特征已合并。总列数: {df_final.shape[1]}")
else:
    df_final = df_structured.copy()
    print("跳过 MatBERT 处理，仅使用结构化数据。")
print("正在准备训练数据...")

# 1. 数据清洗与分割
# 去除没有电导率 (Label) 的样本
df_model = df_final.dropna(subset=['conductivity']).copy()

# 处理类别变量 (如合成方法)，进行 One-Hot 编码
cat_cols = ['synthesis_method', 'processing_route']
df_model = pd.get_dummies(df_model, columns=cat_cols, dummy_na=True)

# 定义特征 X 和目标 y
# 排除非特征列
drop_cols = ['sample_id', 'reference', 'material_source_and_purity', 'conductivity']
X = df_model.drop(columns=drop_cols)
y = df_model['conductivity']

# === 关键：对数变换 ===
# 电导率跨度极大 (10^-6 到 10^-1)，直接预测数值很难，预测 Log10 值效果更好
y_log = np.log10(y)

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y_log, test_size=0.2, random_state=42)

print(f"训练集: {X_train.shape}, 测试集: {X_test.shape}")

# 2. XGBoost 训练
print("开始 XGBoost 训练...")

xgb_reg = xgb.XGBRegressor(
    objective='reg:squarederror',
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.6,
    early_stopping_rounds=50,  # <--- 移到这里 (新版本写法)
    n_jobs=-1,
    random_state=42
)

# 训练并使用 Early Stopping
xgb_reg.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    # early_stopping_rounds=50, # <--- 这一行删除
    verbose=100
)

# 3. 评估与可视化
y_pred = xgb_reg.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\n=== 模型评估结果 (Log10 Conductivity) ===")
print(f"RMSE: {np.sqrt(mse):.4f}")
print(f"R2 Score: {r2:.4f}")

# 绘制预测对比图
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.6, color='#1f77b4', label='Data Points')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Ideal Fit')
plt.xlabel('Actual Log10(Conductivity)')
plt.ylabel('Predicted Log10(Conductivity)')
plt.title(f'XGBoost Prediction (R2={r2:.3f})')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# 绘制特征重要性 (Top 20)
plt.figure(figsize=(10, 8))
xgb.plot_importance(xgb_reg, max_num_features=20, height=0.5, importance_type='weight', title='Top 20 Feature Importance')
plt.show()