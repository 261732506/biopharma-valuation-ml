# 机器学习在生物医药企业价值评估中的应用

> 本仓库为硕士学位论文《机器学习在企业价值评估中的应用——以生物医药企业为例》的可复现实验代码。

本项目以 2018—2022 年 A 股 95 家生物医药上市公司为样本，在价值相关性（value relevance）框架下，
将**财务与估值指标**、**年报文本结构化指标**（由大语言模型提取）与**日频 K 线市场表征**（由金融基础模型 Kronos 嵌入并经 PCA 降维）
三类信息融合，使用梯度提升树（XGBoost）对（标准化）企业市场价值进行同期估值映射，并与传统估值方法及线性价值相关性回归进行比较。

## 方法概览

| 模块 | 信息源 | 维度 | 说明 |
|------|--------|------|------|
| 财务与估值 | Tushare Pro | 18 | 盈利、偿债营运、成长、研发投入、估值倍数 |
| 年报文本 | 巨潮资讯 + DeepSeek | 61 | 研发管线、临床试验、注册审批、市场准入、商务拓展、知识产权等医药专属指标 |
| K 线市场表征 | Tushare Pro + Kronos | 16 | Kronos 嵌入经 PCA 降维所得趋势/波动/成交主成分 |
| 季节控制 | — | 1 | 季度标识 |

合计 96 维多源特征，输入 XGBoost（`n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42`）。

## 目录结构

```
src/                  数据采集与面板构建、特征选择、模型训练
  01_fetch.py           财务/估值/行情数据采集（需自备 Tushare Pro token）
  02_build_panel.py     面板构建
  03_feature_select_rf.py / 04_train_ffnn.py / 05_train_xgb.py / 06_train_lstm_forecast.py
experiments/          口径对齐与标准化协议实验
kronos_integration/   Kronos K 线嵌入生成（M*/Q* 流程）与多源融合
analysis/             论文正文实验与图表
  run_thesis_experiments.py   主实验（产出论文正文全部真实数字）
  run_finance_analysis.py     财务与多源信息分析
  run_regression_*.py         价值相关性回归（HC1 稳健/聚类标准误）
  run_heterogeneity.py / run_subperiod.py / run_model_compare.py / run_case_study.py
  make_*.py                   论文图表
requirements.txt      依赖版本
```

## 运行

```bash
pip install -r requirements.txt
# 复现论文正文主要数字（需 merged_biotech_dataset_with_indicators.csv，见下）
python analysis/run_thesis_experiments.py
python analysis/run_finance_analysis.py
```

随机种子在 Python / NumPy / XGBoost 三个层面统一固定为 42，关键依赖版本见 `requirements.txt`。

## 数据说明

本仓库**仅包含代码**，不含原始数据集。处理后的特征数据（含 95 家公司面板与各源指标）涉及第三方行情数据许可与论文核心数据资产，**未在公开仓库发布**；如需用于学术复核，可向作者索取。

- 财务与行情数据来自 Tushare Pro，需自备 token；
- 年报文本指标由 DeepSeek 大语言模型对年报（来自巨潮资讯）结构化提取得到；
- K 线嵌入依赖金融基础模型 Kronos（见其官方仓库），本仓库仅提供调用与融合脚本，不包含其模型权重与第三方源码。

## 第三方依赖

- [Kronos](https://github.com/shiyu-coder/Kronos) — 金融 K 线基础模型（按其许可使用）
- Tushare Pro — 行情与财务数据接口
- DeepSeek — 大语言模型文本结构化提取

## 许可

本仓库代码用于学术复现目的。第三方数据与模型的使用须遵循各自的许可条款。
