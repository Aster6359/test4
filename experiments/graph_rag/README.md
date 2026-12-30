# Graph-RAG M0–M2 实验

本目录延续报告《预算约束下基于联合互信息的多跳问答证据选择》的联合互信息选择方法，把它接到句子级 Graph-RAG 流程中。当前完成到 M2：图检索候选 → 查询相关依赖森林 → 标准选择器 / 联合互信息选择器 → T5 回答。

按课程要求补齐的逐边删除、逐跳信息增益、两条路径案例和个人分析见 [COURSE_REPORT.md](COURSE_REPORT.md)。

## 范围

- 数据：HotpotQA Distractor。
- 开发集：报告原有的 400 道题，继续用于按题五折训练概率模型。
- 留出集：报告原有的 500 道题，冻结模型后评价。
- 候选范围：每题给定的 10 个 distractor 段落；构图和检索不使用 `supporting_facts` 或答案。
- 主实验预算：最多 4 句、输入 Token ≤ 192。
- 图：实体（段落标题）与句子 claim 节点；边来自跨段落标题提及、同段落句、句子词集 Jaccard。
- 依赖森林：以问题/种子实体为根，句子节点最多一个父节点；根和父节点来自图路径。
- 答案类别 $T$：沿用报告 T5 候选答案位置/OTHER，500 题和 400 题使用报告已生成的假设，不在选择阶段改变 T。
- 选择器：
  - M1：祖先闭合子树内最大化 BM25 之和（弱标准选择器）；
  - M2：祖先闭合子树内最大化 $I((T,M);X_S)$；
  - 新增独立节点基线：同一 hybrid 候选、同一 T5/T 假设，但取消所有父节点，独立建模 $p(x_i\mid m,t)$ 并最大化联合互信息。它替代 BM25 作为更强的标准选择器。

## 代码

| 文件 | 作用 |
|---|---|
| `common.py` | 路径、文本规范化、BM25、T5 prompt |
| `graph_core.py` | 构图、图检索、混合候选与依赖森林 |
| `build_channels.py` | 为混合候选构建 T5 通道；已有 SetCE 节点复用原 logp，新增图节点按同 hypotheses 打分 |
| `augment_report.py` | 把图元数据加到报告原 SetCE 候选集上，用于受控对比 |
| `make_independent.py` | 从 hybrid 候选生成独立节点基线（去掉全部父节点） |
| `graph_features.py` | 图特征、T5/M 条件概率模型、祖先闭合子树打分 |
| `train_m2.py` | 用 400 道开发题五折训练 M2 模型 |
| `m1_m2.py` | 在留出集上选句、生成 T5 回答、评价 |
| `m0.py` | 候选池召回实验 |
| `compare_results.py` | 合并报告基线与图方法结果，计算配对 Bootstrap |
| `edge_analysis.py` | 用同一冻结 T5 计算阅读器条件熵、逐边删除、答案级删除（EM/F1）和逐跳信息增益 |
| `course_metrics.py` | 计算课程要求的支持事实 F1、路径长度、Token、冗余率等指标 |
| `course_analysis.py` | 汇总代理 $F_z$ 与 reader 熵的相关性及分组统计 |
| `build_cases.py` | 导出两条路径案例 |
| `make_figures.py` | 生成课程报告图 |
| `verify.py` | 检查行数、预算、祖先闭合、答案非空 |

## M0：候选池召回

留出集 500 题，候选句上限 16（报告原候选为 12）：

| 候选来源 | 支持事实召回率 | 完整命中率（候选池含全部支持事实） |
|---|---:|---:|
| 报告原 SetCE 候选 | 94.41% | 90.00% |
| 纯图检索，16 句 | 93.17% | 87.40% |
| SetCE + 图扩展，16 句 | **98.19%** | **96.20%** |

纯图检索低于 SetCE，但混合候选把候选池召回提高了 3.78 个百分点。对应文件：`results/m0_candidate_recall.csv`。

## M1/M2 主结果

留出集 500 题，4 句 / 192 Token。报告基线直接取自 `experiments/reasoning_mi/holdout500/per_question.csv`。

| 方法 | 支持事实召回 | 完整命中 | 推理链命中 | 答案 F1 |
|---|---:|---:|---:|---:|
| 报告 BM25 | 77.15% | 53.80% | 68.55% | 55.84% |
| 报告 Joint | 79.55% | 57.60% | 77.74% | 56.67% |
| Graph SetCE M1（依赖森林 + BM25） | 76.96% | 54.00% | 69.96% | 55.67% |
| Graph SetCE M2（依赖森林 + $F_z$） | 78.58% | 56.60% | 78.09% | 57.48% |
| Graph Hybrid M1（16 候选 + BM25） | 61.60% | 28.60% | 38.54% | 43.39% |
| Graph Hybrid M2（16 候选 + 森林 $F_z$） | 77.69% | 54.20% | 72.09% | 54.05% |
| Graph Hybrid Independent（16 候选 + 独立节点 $F_z$） | 77.06% | 53.60% | 69.44% | 54.79% |

说明：

- 推理链指标按各方法“可识别桥接题”计算：报告和 SetCE 图方法为 283 题，Hybrid 为 301 题；配对比较使用交集。
- Graph SetCE 两行与报告使用同一 SetCE 候选句、同一 T 假设，只把报告的配对 DAG 换成图依赖森林并重新训练模型。
- Graph Hybrid 两行使用 SetCE + 图扩展的 16 个候选。
- Graph Hybrid Independent 与 Graph Hybrid M2 使用完全相同的 hybrid 候选、T5 特征和 $T$ 假设，只去掉依赖森林的父节点；它比 BM25 强得多，是更公平的标准选择器。

### 主要配对差异（95% Bootstrap 区间，5000 次）

| 对比 | 指标 | 差值 | 95% 区间 |
|---|---|---:|---|
| Graph SetCE M2 − 报告 Joint | 召回 | −0.97 pp | [−2.26, 0.27] |
| | 完整命中 | −1.00 pp | [−3.20, 1.40] |
| | 推理链 | +0.35 pp | [−2.47, 3.53] |
| | F1 | +0.81 pp | [−0.74, 2.38] |
| Graph SetCE M2 − Graph SetCE M1 | 召回 | +1.62 pp | [−0.44, 3.70] |
| | 推理链 | **+8.13 pp** | **[3.18, 13.43]** |
| | F1 | +1.81 pp | [−0.88, 4.47] |
| Graph Hybrid M2 − Graph Hybrid M1 | 召回 | **+16.09 pp** | **[13.32, 18.93]** |
| | 完整命中 | **+25.60 pp** | **[20.60, 30.40]** |
| | 推理链 | **+33.55 pp** | **[26.91, 39.87]** |
| | F1 | **+10.65 pp** | **[6.76, 14.40]** |
| Graph Hybrid M2 − 报告 Joint | 召回 | **−1.86 pp** | **[−3.57, −0.18]** |
| | 完整命中 | **−3.40 pp** | **[−6.60, −0.20]** |
| | 推理链 | −1.77 pp | [−5.65, 2.12] |
| | F1 | **−2.63 pp** | **[−5.24, −0.04]** |
| Graph Hybrid M2 − Graph Hybrid Independent | 召回 | +0.62 pp | [−0.69, 1.94] |
| | 完整命中 | +0.60 pp | [−1.60, 2.80] |
| | 推理链 | +2.66 pp | [−0.33, 5.98] |
| | F1 | −0.74 pp | [−2.69, 1.14] |
| Graph Hybrid Independent − 报告 Joint | 召回 | **−2.48 pp** | **[−4.18, −0.84]** |
| | 完整命中 | **−4.00 pp** | **[−7.20, −0.80]** |
| | 推理链 | **−4.59 pp** | **[−8.13, −1.06]** |
| | F1 | −1.88 pp | [−4.47, 0.53] |

## 目前能说明什么

1. **图扩展确实提高候选池覆盖**：SetCE + 图扩展由 94.41% 提高到 98.19%（16 句候选）。
2. **在相同 SetCE 候选集下，图依赖森林 + $F_z$ 相比 BM25 显著提高推理链覆盖率**（+8.13 pp），召回和 F1 的区间包含 0。
3. **相同 SetCE 候选集下，Graph SetCE M2 与报告 Joint 在召回/完整命中/F1 上无显著差异**；推理链和 F1 的点估计略高，但区间包含 0。也就是说，当前没有证据表明“图森林”已经稳定优于报告的配对 DAG。
4. **更换强基线后，依赖森林的结构收益基本消失**：Graph Hybrid M2（森林）相对 Graph Hybrid Independent（独立节点）召回仅 +0.62 pp（CI [−0.69, 1.94]）、推理链 +2.66 pp（CI [−0.33, 5.98]）、F1 −0.74 pp，均不显著。之前 M2 相对 BM25 的大幅提升，主要来自“有监督的节点条件模型 vs 词面 BM25”，不是来自森林结构。
5. **Graph Hybrid Independent 仍低于报告 Joint**：召回 −2.48 pp（CI [−4.18, −0.84]）、完整命中 −4.00 pp、推理链 −4.59 pp。说明扩大候选池后，目前的节点条件模型仍无法把候选覆盖增量转化为最终支持事实覆盖；同时 T 仍固定为报告由 SetCE 候选生成的假设，这可能是限制之一。
6. **Graph Hybrid M2 也显著低于报告 Joint**（召回 −1.86 pp、F1 −2.63 pp）。因此当前不能声称 Graph-RAG 方案已经优于报告原方法；它证明了图检索能提高候选覆盖，也证明了“强独立基线”能解释掉大部分先前看到的收益。

## 下一步（M3 之前）

- 让 $T$ 的候选答案由混合/图候选重新生成，而不是固定为报告 SetCE 候选的假设。
- 以 Graph Hybrid Independent 为新的强基线，继续检查：在更强的独立节点模型上，森林结构是否仍有可重复的增益。
- 比较更强的标准选择器（监督式节点 reranker、SetCE 分数、图路径分数），避免只依赖 BM25。
- 做预算扫描（2/3/4/5 句 × 128/192/256 Token）。
- 引入开源 Graph-RAG 基线（Microsoft GraphRAG / HippoRAG / LightRAG）作为外部对照。
- 从每题 10 段落局部图扩展到全库图，并考虑 LLM 作为最终 reader。
- 检查依赖森林的父节点规则：当前父节点来自标题提及/Jaccard 路径；可进一步用关系抽取或强实体链接改进。

## 复现

在仓库根目录运行（使用已有 venv 的 Python）：

```powershell
$py = 'experiments/setce_baseline/.venv/Scripts/python.exe'

& $py -B experiments/graph_rag/m0.py
& $py -B experiments/graph_rag/build_channels.py --split both --max-nodes 16
& $py -B experiments/graph_rag/augment_report.py --split both
& $py -B experiments/graph_rag/make_independent.py
& $py -B experiments/graph_rag/train_m2.py --channels dev400_hybrid16_channels.json --out m2_models.json
& $py -B experiments/graph_rag/train_m2.py --channels dev400_setce_graph_channels.json --out m2_models_setce.json
& $py -B experiments/graph_rag/train_m2.py --channels dev400_hybrid16_independent_channels.json --out m2_models_independent.json
& $py -B experiments/graph_rag/m1_m2.py
& $py -B experiments/graph_rag/m1_m2.py --channels holdout500_setce_graph_channels.json --models m2_models_setce.json --prefix m1_m2_setce
& $py -B experiments/graph_rag/m1_m2.py --channels holdout500_hybrid16_independent_channels.json --models m2_models_independent.json --prefix m1_m2_independent
& $py -B experiments/graph_rag/compare_results.py
& $py -B experiments/graph_rag/edge_analysis.py
& $py -B experiments/graph_rag/course_metrics.py
& $py -B experiments/graph_rag/course_analysis.py
& $py -B experiments/graph_rag/build_cases.py
& $py -B experiments/graph_rag/make_figures.py
& $py -B experiments/graph_rag/verify.py
```

需要本地 T5 权重缓存、CUDA 和原报告的 400/500 题产物。
