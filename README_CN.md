# GLD 波动率预测论文复现仓库

这是论文 **Does Forecasting Complexity Pay in Volatility-Managed Gold Exposure?** 的完整复现代码仓库。

## 基准设计

- 交易资产：SPDR Gold Shares (`GLD`)
- 基准风险代理：隔夜收益平方 + Rogers--Satchell 日内方差
- 预测频率：日度，一步向前
- 标准化窗口：252个交易日
- 估计窗口：756个交易日
- 论文正文使用的主要模型：Historical Mean、EWMA、HAR、HAR+Macro、DMA
- 宏观变量：VIX、DXY收益、10年期TIPS实际收益率变化
- 目标波动率：年化10%
- 组合限制：只做多，不加杠杆
- 组合实施：考虑权重漂移、真实换手、交易成本和现金仓位

## 运行基准结果

```bash
pip install -r requirements.txt
python src/gold_volatility_thesis_pipeline.py
```

结果保存在：

```text
gold_thesis_corrected_outputs/yahoo_gld_overnight_rs/
```

## 运行自检

```bash
python src/gold_volatility_thesis_pipeline.py --self-test
```

## 完整稳健性检验

```bash
python src/gold_volatility_thesis_pipeline.py --run-all-robustness
```

完整稳健性检验耗时会明显更长。

## 数据

代码在运行时从Yahoo Finance下载GLD和DXY数据，并从FRED下载VIX、10年期TIPS实际收益率和3个月美国国债收益率。仓库不直接上传原始市场数据。

## 论文中放GitHub链接

```latex
\chapter{Replication Materials}

The code and replication instructions are available in the accompanying
GitHub repository:

\begin{center}
\href{https://github.com/YOUR-USERNAME/gld-volatility-thesis}
{\texttt{github.com/YOUR-USERNAME/gld-volatility-thesis}}
\end{center}

The version used for the final thesis is archived as
\texttt{v1.0-thesis-submission}.
```

把 `YOUR-USERNAME` 换成你的GitHub用户名。
