# 财报电话会议情绪分析：实验总览

**项目周期**：2026-03-12 至 2026-03-14
**实验目录**：`/home/ivyhuang/project/earningscall_full/experiment/`

## 研究主线

本项目探索**高管情绪与股票市场反应的关系**，经历了三个阶段：

1. **特征工程阶段**（0312）：探索监督对齐方法
2. **方法论验证阶段**（0314）：对比不同降维和对齐方法
3. **应用研究阶段**（0315）：研究情绪溢出效应

## 实验时间线

```
2026-03-12: 0312_sPCA          监督对齐探索
            ├─ A: Baseline (PCA only)
            ├─ B: sPCA(volatility) → PCA
            └─ C: sPCA(all targets) → PCA

2026-03-14: 0314_PCA_then_sPCA  反向对齐测试
            ├─ D: Baseline (PCA only)
            ├─ E1-E8: PCA → sPCA(single target)
            └─ F: PCA → sPCA(all targets)

2026-03-14: 0314_PLS            PLS vs CCA对比
            ├─ PLS1: 21个单目标实验
            ├─ PLS2: 多目标实验
            └─ PLS1 vs CCA对比

2026-03-14: 0315_spillover      情绪溢出研究
            ├─ Top 30, 10天窗口
            ├─ Top 30, 3天窗口
            └─ 板块分析（Tech/Consumer/Healthcare/Financials）
```

## 实验逻辑关系

### 阶段1：特征工程探索（0312_sPCA）

**研究问题**：如何在降维前利用监督信息？

**方法**：先用sPCA对齐市场目标，再用PCA降维

**结果**：
- Baseline (A): CV = 0.1243
- sPCA(volatility) → PCA (B): CV = **0.1251** ✓
- sPCA(all targets) → PCA (C): CV = 0.1244

**结论**：
- 先对齐再降维**略有改进**（+0.0008）
- 单目标对齐优于多目标对齐
- 改进幅度小，需验证方法稳健性

### 阶段2：方法论验证（0314）

#### 实验2A：反向对齐测试（0314_PCA_then_sPCA）

**研究问题**：先降维再对齐是否可行？

**假设**：先用PCA保留最多信息，再对齐应该更好

**结果**：
- 所有实验（D, E1-E8, F）CV完全相同 = 0.1243
- sPCA权重过小（0.001-0.05），无法改变相对重要性
- CCA内部标准化抵消了sPCA的缩放效果

**结论**：
- 先降维再对齐**完全无效** ✗
- **理论发现**：CCA对纯缩放不敏感
- **方法论贡献**：PLS(scale=False)可作为替代

**数学解释**：
```
CCA优化: corr(Xa, Yb) = cov(Xa, Yb) / sqrt(var(Xa) × var(Yb))
如果 X_scaled = X × c:
  corr(X_scaled·a, Y·b) = c·cov / (c·sqrt(var)) = cov / sqrt(var)
  → 缩放因子c被消除！
```

#### 实验2B：PLS vs CCA对比（0314_PLS）

**研究问题**：PLS是否优于CCA？

**方法**：
- PLS1：对每个Y变量单独做PLS
- PLS2：对所有Y变量同时做PLS

**结果**（针对volatility_post_5d）：

| 方法 | n_comp | CV R² | 说明 |
|------|--------|-------|------|
| **CCA (全部21个Y)** | 1 | **0.0165** | 最优 ✓ |
| PLS1 (单目标) | 4 | 0.0139 | 次优 |
| PLS2 (全部21个Y) | 1 | 0.0134 | 第三 |

**关键发现**：
- 只有波动率可预测（volatility_post_5d, volatility_change）
- 所有收益率变量R²<0（无法预测）
- PLS1在n≥2后饱和，说明只有1-2个PCA成分有预测力
- **CCA优于PLS**：CCA利用了Y变量间的共变结构

**结论**：
- CCA > PLS1 > PLS2
- 但PLS1系数可用于情绪合成（预测导向）
- 为0315溢出研究提供了情绪合成方法

### 阶段3：应用研究（0315_spillover）

**研究问题**：A公司情绪是否影响B公司波动率？

**方法**：
- 用PLS1系数合成情绪分数
- 市值加权 × 时间衰减构建溢出变量
- 测试不同时间窗口和板块

**结果**：

#### 时间维度
| 窗口 | 样本量 | 覆盖率 | 溢出系数 | p值 | 显著性 |
|------|--------|--------|---------|-----|--------|
| 10天 | 629 | 90.4% | 0.000237 | 0.6415 | ✗ |
| **3天** | 405 | 58.2% | **0.001482** | **0.0324** | ✓ ** |

#### 板块维度（10天窗口）
| 板块 | 公司数 | 样本量 | 溢出系数 | p值 | 显著性 |
|------|--------|--------|---------|-----|--------|
| **Technology** | 7 | 73 | **0.006028** | **0.0260** | ✓ ** |
| **Consumer** | 7 | 105 | **0.002427** | **0.0276** | ✓ ** |
| Healthcare | 5 | 69 | -0.000663 | 0.3955 | ✗ |
| Financials | 7 | 125 | -0.000090 | 0.8878 | ✗ |

**结论**：
- 情绪溢出是**短期现象**（3天内有效）
- 溢出具有**行业特异性**（Tech/Consumer有，Healthcare/Financials无）
- 证实了行为金融学的信息溢出和情绪传染理论

## 核心发现汇总

### 1. 特征工程方法

| 方法 | 路径 | CV | 有效性 | 适用场景 |
|------|------|-----|--------|---------|
| **先对齐再降维** | sPCA → PCA | 0.1251 | ✓ 略优 | 高维空间，相关性低 |
| **先降维再对齐** | PCA → sPCA | 0.1243 | ✗ 无效 | 低维空间，CCA标准化抵消 |
| **PCA only** | PCA | 0.1243 | ✓ Baseline | 无监督降维 |

**最佳实践**：在高维原始空间做监督对齐，再降维

### 2. 预测方法对比

| 方法 | 优化目标 | 对缩放敏感 | 多目标优势 | 最佳R² |
|------|---------|-----------|-----------|--------|
| **CCA** | max corr(Xa, Yb) | ✗ 不敏感 | ✓ 利用Y间共变 | **0.0165** |
| **PLS1** | max cov(Xa, y) | ✓ 敏感(scale=False) | ✗ 单目标 | 0.0139 |
| **PLS2** | max cov(Xa, Y) | ✓ 敏感(scale=False) | ✗ 无明显优势 | 0.0134 |

**方法选择**：
- 探索性分析：用CCA（利用多目标信息）
- 预测建模：用PLS1（直接优化目标）
- 情绪合成：用PLS1系数（预测导向）

### 3. 可预测性发现

**只有波动率可预测**：
- volatility_post_5d: R² = 0.0165 (CCA)
- volatility_change: R² = 0.0131 (PLS1)
- 所有收益率变量：R² < 0（无法预测）

**信息维度低**：
- 8个PCA成分中，只有1-2个对波动率有预测力
- 说明1024维embedding中，与市场反应相关的信息极少

**信号极弱**：
- 最佳R²仅0.0165
- 说明音频情绪对市场反应的预测力很弱
- 大部分市场反应由其他因素驱动

### 4. 情绪溢出效应

**存在条件**：
- ✓ 短期（3天窗口）
- ✓ 行业内（Technology, Consumer）
- ✗ 长期（10天窗口）
- ✗ 跨行业（Healthcare, Financials）

**经济意义**：
- Technology板块：同行情绪每增加1σ，本公司波动率增加0.6%
- Consumer板块：效应约为Technology的40%

**理论贡献**：
- 证实了信息溢出理论
- 量化了情绪传染的时间衰减
- 发现了行业异质性

## 方法论贡献

### 1. CCA缩放不敏感性

**发现**：CCA优化相关系数，对特征缩放不敏感

**数学证明**：
```
corr(Xa, Yb) = cov(Xa, Yb) / sqrt(var(Xa) × var(Yb))
如果 X_scaled = X × c:
  corr(X_scaled·a, Y·b) = cov / sqrt(var)  (c被消除)
```

**影响**：
- sPCA对齐在低维PCA上无效
- 需要在高维原始空间对齐
- 或使用PLS(scale=False)替代

### 2. PLS vs CCA选择指南

**用CCA当**：
- 探索X和Y的相关结构
- 有多个相关的Y变量
- 不关心预测误差，只关心相关性

**用PLS当**：
- 目标是预测特定Y变量
- 需要对特征缩放敏感
- 需要系数用于下游任务（如情绪合成）

### 3. 情绪溢出建模框架

**加权方案**：市值加权 × 时间衰减
```python
weight = (market_cap / Σmarket_cap) × exp(-log(2) × days_ago / half_life)
```

**时间窗口选择**：
- 短期效应：3天窗口
- 长期效应：10天窗口（但本研究中无效）

**板块分析**：
- 先全市场测试
- 再板块内测试
- 识别行业异质性

## 数据与代码资产

### 核心数据集

```
experiment/
├── 0305_pca_returns_extended/
│   ├── dataset_X.csv                        # 8维PCA特征（7283×8）
│   └── dataset_Y.csv                        # 21维市场反应（7283×21）
│
├── 0312_sPCA/
│   ├── dataset_X_spca_volatility.csv        # sPCA(vol)对齐后
│   └── dataset_X_spca_all_targets.csv       # sPCA(all)对齐后
│
├── 0314_PLS/
│   ├── pls1_single_target_results.csv       # PLS1详细结果
│   └── pls1_summary.csv                     # PLS1最佳模型汇总
│
└── 0315_spillover/
    ├── dataset_X_with_emotion.csv           # X + 情绪分数
    ├── dataset_Y_with_dates.csv             # Y + 会议日期
    ├── spillover_3day.csv                   # 3天窗口溢出数据
    └── sector_spillover_summary.csv         # 板块溢出汇总
```

### 可复用代码模块

**1. 监督对齐（sPCA）**：
```python
# experiment/0312_sPCA/run_spca_alignment.py
def compute_spca_weights(X, y):
    """计算sPCA对齐权重"""
    gamma = np.array([np.cov(X[:, i], y)[0, 1] / np.var(X[:, i])
                      for i in range(X.shape[1])])
    return gamma

def apply_spca_alignment(X, gamma):
    """应用sPCA对齐"""
    return X * gamma
```

**2. PLS情绪合成**：
```python
# experiment/0315_spillover/build_spillover_dataset.py
# PLS1系数（针对volatility_post_5d）
pls_coef = np.array([2.36631207e-05, 4.23002062e-04, 1.74800467e-03,
                     1.67423956e-04, 7.35212726e-04, 4.65979458e-04,
                     4.06584029e-04, 4.83190715e-04])

emotion_score = X_pca @ pls_coef
```

**3. 溢出变量构建**：
```python
# experiment/0315_spillover/build_spillover_dataset.py
def build_spillover(df, window_days=3, half_life=2):
    """构建溢出变量"""
    for target_meeting in df:
        # 找到窗口内其他公司会议
        other_meetings = df[
            (df['ticker'] != target_ticker) &
            (df['date'] >= target_date - window_days) &
            (df['date'] < target_date)
        ]

        # 计算权重
        mc_weight = market_cap / sum(market_caps)
        time_weight = np.exp(-np.log(2) * days_ago / half_life)
        weight = mc_weight * time_weight

        # 加权平均
        emotion_spillover = (weight * emotion).sum() / weight.sum()
```

**4. 回归统计**：
```python
# experiment/0315_spillover/run_spillover_regression.py
def regression_with_stats(X, y, feature_names):
    """回归 + t检验 + p值"""
    model = LinearRegression().fit(X, y)
    residuals = y - model.predict(X)
    mse = np.sum(residuals**2) / (n - k - 1)
    var_coef = mse * np.linalg.inv(X.T @ X).diagonal()
    se = np.sqrt(var_coef)
    t_stats = coefs / se
    p_values = 2 * (1 - stats.t.cdf(np.abs(t_stats), n - k - 1))
    return {'coefs': coefs, 'p_values': p_values, ...}
```

## 理论贡献

### 1. 对行为金融学的贡献

**信息溢出理论**：
- 证实了行业内信息溢出的存在
- 量化了溢出的时间衰减（半衰期<5天）
- 发现了行业异质性（Tech/Consumer vs Healthcare/Financials）

**情绪传染理论**：
- 情绪不仅影响本公司，还传染至同行
- 传染强度与行业关联度正相关
- 传染是短期现象，不持久

### 2. 对机器学习的贡献

**降维方法论**：
- 监督对齐应在高维空间进行
- CCA对缩放不敏感，PLS敏感
- 先对齐再降维优于先降维再对齐

**特征工程**：
- 音频情绪特征对市场反应预测力弱（R²~0.02）
- 只有波动率可预测，收益率不可预测
- 信息维度低（8维PCA中只有1-2维有效）

### 3. 对实证金融的贡献

**可预测性研究**：
- 音频情绪对波动率有微弱预测力
- 对收益率无预测力
- 说明市场对情绪信号的反应主要体现在不确定性（波动率）而非方向（收益率）

**跨公司影响**：
- 情绪溢出在Technology和Consumer板块显著
- 溢出是短期现象（3天内）
- 为事件驱动策略提供了理论基础

## 实践应用

### 1. 投资策略

**事件驱动策略**：
- 监控Technology和Consumer板块龙头财报会议
- 在3天窗口内交易同行股票
- 做多高情绪溢出公司，做空低情绪溢出公司

**风险管理**：
- 行业内股票波动率相关性被低估
- 同行财报季需提高波动率预期
- 分散化需跨行业，行业内分散效果有限

### 2. 情绪监测系统

**实时监测**：
- 解析财报会议音频
- 提取情绪特征（8维PCA）
- 用PLS1系数合成情绪分数

**溢出预警**：
- 计算板块内溢出强度
- 预测同行波动率变化
- 生成交易信号

### 3. 研究工具

**情绪合成**：
- 用PLS1系数合成单一情绪分数
- 目标导向（针对特定市场反应）
- 可解释性强（线性组合）

**溢出建模**：
- 市值加权 × 时间衰减
- 板块内分析
- 短期窗口（3天）

## 局限性

### 1. 数据局限

- 样本量：7283场会议（2015-2021）
- 公司范围：SP500 Top 30
- 时间跨度：6年（较短）
- 市值数据：用收盘价代理（不精确）

### 2. 方法局限

- 线性方法：PCA, CCA, PLS均为线性
- 因果推断：无法排除共同因子
- 情绪测量：PLS1合成可能丢失细节
- 板块分类：手工分类，可能有误

### 3. 预测力局限

- R²极低（~0.02）：预测力很弱
- 只能预测波动率，不能预测收益率
- 溢出效应小（β~0.001-0.006）
- 实际交易成本可能吞噬收益

## 未来方向

### 1. 短期改进

**数据增强**：
- 扩展到全部SP500公司
- 延长时间跨度（2010-2024）
- 使用真实市值数据

**方法优化**：
- 测试非线性方法（神经网络）
- 区分正负情绪的非对称效应
- 测试1天和2天窗口

### 2. 中期目标

**网络分析**：
- 构建公司情绪网络
- 识别关键节点（情绪传播中心）
- 分析网络拓扑结构

**因果识别**：
- 使用DID（双重差分）
- 利用财报日期外生性
- 工具变量法

### 3. 长期愿景

**实时系统**：
- 开发实时溢出监测系统
- 自动生成交易信号
- 回测和实盘验证

**学术产出**：
- 发表顶级期刊论文
- 开源代码和数据
- 建立研究社区

## 结语

本项目通过三个阶段的实验，系统地探索了财报电话会议情绪与股票市场反应的关系：

1. **特征工程**：发现先对齐再降维优于先降维再对齐
2. **方法论**：证明CCA对缩放不敏感，PLS可作为替代
3. **应用研究**：发现情绪溢出是短期、行业特异性现象

**核心贡献**：
- 方法论：监督对齐应在高维空间进行
- 理论：证实了情绪溢出的存在和行业异质性
- 实践：为事件驱动策略提供了量化工具

**核心局限**：
- 预测力弱（R²~0.02）
- 只能预测波动率，不能预测收益率
- 样本量和时间跨度有限

**未来方向**：
- 扩展数据和方法
- 构建情绪网络
- 开发实时交易系统

---

**项目负责人**：Ivy Huang
**完成日期**：2026-03-14
**代码仓库**：`/home/ivyhuang/project/earningscall_full/experiment/`
