# 基于信息增益证据森林的本地 Graph-RAG 与逐边删除分析

## 1. 数据来源、字段与样本

本实验使用 HotpotQA 的 Distractor 设置。数据来自本地 HotpotQA dev 镜像，题目字段包括：

- `_id`：问题标识；
- `question`：问题文本；
- `answer`：标准答案；
- `type`：问题类型（bridge / comparison）；
- `level`：难度；
- `context`：候选段落，每个段落包含标题和句子列表；
- `supporting_facts`：标准支持事实，字段为“段落标题 + 句子索引”。

实验划分：

- 开发集：报告原有的 400 道题，共 985 条支持事实，用于按题五折训练概率模型；
- 留出集：报告原有的 500 道题，共 1,216 条支持事实，冻结参数后评价；
- 每题给定 10 个 distractor 段落，局部图只在这些段落上构建；
- 主预算：最多 4 个句子节点，阅读器输入 Token ≤ 192；
- 候选句：SetCE 候选与图扩展候选的混合集合，最多 16 个。

**不泄漏**：构图、图检索、候选答案生成和边删除都不使用标准答案或 `supporting_facts`；支持事实只在训练监督和最终评价中使用。`supporting_facts` 只用于构造训练标签以及报告中的评价指标。

## 2. 方法

### 2.1 轻量级局部知识图谱

每题在给定 10 个段落上构建实体—claim 图：

- 实体节点：段落标题；
- 句子节点：段落中的句子；
- 边：
  - 句子 → 其所在段落标题；
  - 句子 → 被它提及的其他段落标题（跨段标题提及）；
  - 同段落句子边；
  - 句子词集 Jaccard ≥ 0.3 的相似边。

图检索先用 BM25 与标题匹配确定种子，再做 1～2 跳扩展，与 SetCE 候选合并为混合候选。图检索结果与 BM25/TF-IDF 基线保持相同的最终阅读器与 192 Token 预算。

### 2.2 证据依赖森林与路径

查询时从候选集合中构造依赖森林：

- 每个句子节点最多一个父节点；
- 父节点从问题种子出发，沿图路径确定；
- 根节点是种子段落中的句子；
- 一个节点可以有多个子节点；
- 从根到叶抽取作为“路径”。

### 2.3 联合互信息选择与代理指标

对答案候选类别 $T$、桥接实体 $M$ 和句子的支持状态 $X_i$，选择集合 $S$：

$$
F_z(S)=I\big((T,M);X_S\mid Z=z\big).
$$

模型把 $T$、$M$ 作为根变量，把句子的支持状态作为条件变量，父节点来自依赖森林。贪心选择容易错过协同组合，因此候选集合在预算内枚举；每个节点最多一个父节点，选择集合要求祖先闭合。

这里 $T$ 是报告固定的候选答案位置/OTHER，$M$ 是候选桥接标题/未知，$X_i$ 是“是否属于标准支持事实”的二元变量。因此 $F_z$ 是**支持状态代理指标**，不是阅读器的答案熵，更不是逻辑正确性的直接度量。原文报告已明确这一点，本实验仍沿用该代理。

### 2.4 阅读器条件熵与逐边删除

为了满足“条件熵应使用同一固定阅读器输出的候选答案概率分布”的要求，另用冻结 T5 阅读器，对同一问题的固定候选答案集合计算：

$$
p(a\mid Q,P)=\operatorname{softmax}\big(\bar{\ell}(a\mid Q,P)\big),
$$

$$
H(A\mid Q,P)=-\sum_a p(a\mid Q,P)\log_2 p(a\mid Q,P).
$$

其中 $\bar{\ell}$ 是 T5 对候选答案的平均 token 对数似然，$P$ 是选中路径或集合的证据。所有实验使用同一 T5 权重、同一候选答案集合、同一 token 预算。

逐跳信息增益定义为：

$$
\Delta H_t=H(A\mid Q,P_{<t})-H(A\mid Q,P_{\le t}).
$$

删除一条边后的条件熵变化定义为：

$$
\Delta H_e=H(A\mid Q,P\setminus e)-H(A\mid Q,P).
$$

正值表示删除该证据后答案不确定性增加，即该证据对降低熵有贡献；负值表示删除后熵反而下降，说明该证据可能没有帮助，甚至使阅读器更不确定。**所有汇总均为 500 题平均，不使用单条样本的模型置信度作为总体条件熵。**

本文把一条证据边 $e$ 的文本实现定义为该边子句对应的证据句；删除边 $e$ 即在阅读器上下文 $P$ 中删除该子句。代理模型中的依赖森林边则对应父子依赖；逐边删除实验同时保留边所属的父子结构信息。候选答案分布只覆盖报告固定的候选答案集合：500 题中 68.8% 的题目的候选列表包含标准答案；未包含标准答案的题目，$H(A\mid Q,P)$ 衡量的只是候选列表内部的不确定性，不是开放式答案空间的熵。

## 3. 基线

- **BM25 统一基线**：与报告相同的问题/阅读器/预算，分别报告报告原 SetCE 候选上的 BM25 与混合候选上的 BM25；
- **报告 Joint**：原报告的配对 DAG + $F_z$；
- **同候选独立节点基线**：与 M2 完全相同的混合候选、T5 特征和 $T$ 假设，但取消所有依赖边，所有节点独立建模；
- **Graph SetCE Forest**：与报告相同候选集的受控版本；
- **Graph Hybrid Forest**：混合候选 + 依赖森林 + $F_z$，本文重点分析的方法。

## 4. 主要结果

### 4.1 候选池召回

| 候选来源 | 支持事实召回 | 候选池含全部支持事实 |
|---|---:|---:|
| 报告 SetCE 候选 | 94.41% | 90.00% |
| 纯图检索（16 句） | 93.17% | 87.40% |
| SetCE + 图扩展（16 句） | **98.19%** | **96.20%** |

图扩展提高了候选覆盖率，但图结构本身并不保证最终选句质量。

### 4.2 基线与主方法

（4 句、192 Token，留出 500 题；路径长度对无路径的基线记为 N/A）

| 方法 | 支持事实召回 | 支持事实精确率 | 支持事实 F1 | Answer EM | Answer F1 | 路径长度 | Token | 冗余率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 报告 BM25 | 77.15% | 53.48% | 61.70% | 43.60% | 55.84% | N/A | 165.1 | 0.05% |
| 报告 Joint | 79.55% | 55.08% | 63.58% | 43.00% | 56.67% | N/A | 167.4 | 0.00% |
| Graph SetCE BM25 | 76.96% | 53.60% | 61.70% | 43.40% | 55.67% | 1.268 | 164.9 | 0.05% |
| Graph SetCE Forest | 78.58% | 54.50% | 62.88% | 44.40% | 57.48% | 1.288 | 167.5 | 0.00% |
| Graph Hybrid BM25 | 61.60% | 38.57% | 46.58% | 33.00% | 43.39% | 1.526 | 170.6 | 0.67% |
| Graph Hybrid Independent | 77.06% | 49.67% | 59.19% | 41.20% | 54.79% | N/A | 173.3 | 0.20% |
| Graph Hybrid Forest | 77.69% | 50.57% | 59.98% | 41.20% | 54.05% | 1.488 | 173.2 | 0.17% |

关键配对结果：

- Graph Hybrid Forest 相对 Graph Hybrid Independent：召回 +0.62 个百分点（95% CI [-0.69, 1.94]）、推理链 +2.66 个百分点（[-0.33, 5.98]）、F1 −0.74 个百分点（[-2.69, 1.14]），均不显著；
- Graph Hybrid Forest 相对报告 Joint：召回 −1.86 个百分点（[-3.57, -0.18]）、F1 −2.63 个百分点（[-5.24, -0.04]）；
- Graph SetCE Forest 相对报告 Joint：召回 −0.97 个百分点（[-2.26, 0.27]），不显著；
- Graph SetCE Forest 相对 Graph SetCE BM25：推理链 +8.13 个百分点（[3.18, 13.43]），显著。

![方法对比](results/figures/fig_metrics.png)

## 5. 逐边删除实验

对选中森林中的每条父—子边，删除子句对应的证据，用同一冻结 T5 重新计算答案熵。500 题共得到 346 条森林边：

| 删除结果 | 边数 | 占比 |
|---|---:|---:|
| 删除后熵增加 > 0.01 bit（关键） | 132 | 38.2% |
| 删除前后 \|ΔH\| ≤ 0.01 bit（冗余/中性） | 35 | 10.1% |
| 删除后熵下降 < −0.01 bit | 179 | 51.7% |

按子句是否属于标准支持事实分组：

| 子句类型 | 边数 | 平均 ΔH | 关键 | 中性 | 删除后熵下降 |
|---|---:|---:|---:|---:|---:|
| 支持事实 | 140 | +0.0087 | 56 | 5 | 79 |
| 非支持事实 | 206 | −0.0254 | 76 | 30 | 100 |

解读：

- 仅约 38% 的选中边在删除后明显增加读者答案熵；约 10% 基本无影响；
- 超过一半的边删除后熵反而下降，说明当前选中集合中不少关系并未稳定降低阅读器不确定性；
- 支持事实边的平均 ΔH 仅略高于非支持事实边，说明“支持事实”本身也不自动等于“对阅读器有用”；
- 这与代理 $F_z$ 的集合最优并不矛盾：代理模型优化的是支持状态对 $(T,M)$ 的信息，而读者熵优化的是候选答案分布。

![逐边删除](results/figures/fig_edge_deletion.png)

## 6. 逐跳信息增益

从 500 题的选中森林中共抽取 1,614 条根到叶路径、1,960 个跳：

| Hop 位置 | 跳数 | Reader 平均增益 | 代理 $F_z$ 平均增益 |
|---:|---:|---:|---:|
| 1 | 1,614 | +0.1192 | +0.0869 |
| 2 | 339 | −0.0273 | +0.0776 |
| 3 | 7 | −0.1571 | +0.0763 |

- 第一跳平均降低读者熵；第二跳、第三跳的平均值转为负，说明后续证据并不总降低不确定性；
- 代理 $F_z$ 在每一跳仍为正，和读者熵的变化方向不完全一致；
- 路径级代理 $F_z$ 与读者增益的 Pearson 相关系数仅 0.09，跳级仅 0.17。

![逐跳增益](results/figures/fig_hop_gain.png)

![代理与读者](results/figures/fig_proxy_reader_scatter.png)

## 7. 两条路径案例

### 案例 A：支持事实路径（正确答案 + 支持路径）

- 问题：*At which university does the biographer of John Clare teach English Literature?*
- 标准答案：University of Oxford
- 选中森林：`[0, 2, 4, 6]`
- 路径：`[2, 6]`
  - 节点 2（John Clare）：“His biographer Jonathan Bate states...”
  - 节点 6（Jonathan Bate）：“He is Professor of English Literature at the University of Oxford...”
- 路径支持事实：2/2
- 问题单独 reader 熵：2.2015 bit
- 全森林 reader 熵：0.3234 bit
- 路径 reader 熵：0.3632 bit，路径总增益：1.8382 bit
- 删除边 2→6 后熵增加：+1.9537 bit
- 最终答案：correct，EM = 1

这条路径中，父句引入 Jonathan Bate，子句给出 Oxford；删除子句会大幅提高答案不确定性。它与支持事实和最终答案一致，是“端点正确且路径支持”的案例。

### 案例 B：正确答案但路径不支持（信息增益高，但路径不是逻辑支持）

- 问题：*The winner of the 1984 United States Senate election in Maine took on what political role from 1997-2001?*
- 标准答案：Secretary of Defense
- 选中森林：`[1, 2, 3, 4]`
- 路径：`[4, 1]`
  - 节点 4：“2014 United States Senate election in Maine...”
  - 节点 1：“Incumbent Republican U.S. Senator William Cohen won re-election...”
- 路径支持事实：0/2
- 问题单独 reader 熵：1.6822 bit
- 全森林 reader 熵：0.1187 bit
- 路径 reader 熵：0.7592 bit；路径总增益：0.9230 bit
- 删除边 4→1 后熵增加：+1.3304 bit
- 最终答案：correct，EM = 1

但这条路径的两个节点都不是标准支持事实；正确答案主要来自选中森林中另一条根节点（William Cohen 的“Secretary of Defense (1997–2001)”支持句）。这说明：

- 最终答案正确；
- 某条路径的 reader 增益很高；
- 但该路径不是逻辑支持路径；
- 仅凭 endpoint 或信息增益，不能断言路径正确。

## 8. 指标补充

- 支持事实 Precision/Recall/F1：见 4.2 节；
- 路径长度：Graph Hybrid Forest 平均最大路径长度 1.488；
- Token：173.2；
- 冗余率：按“与已选节点 Jaccard ≥ 0.8”的词汇近重复率为 0.17%；按“删除后 \|ΔH\| ≤ 0.01”的信息冗余率为 10.1%；
- 读者条件熵：问题单独 1.0087 bit，选中森林 0.9709 bit，平均下降 0.0377 bit；
- 候选答案列表包含标准答案的比例：68.8%。

## 9. 个人分析

1. **BM25 在扩展候选池中不是公平的强基线。** 增加图检索后，候选池召回从 94.41% 提高到 98.19%，但 BM25 在 16 个候选上召回下降到 61.60%。加入独立节点模型后，召回恢复到 77.06%；这说明图检索本身并不差，BM25 选择器才是弱环节。
2. **依赖森林相对强独立基线目前没有显著增益。** 森林相对独立节点：召回 +0.62 pp、推理链 +2.66 pp、F1 −0.74 pp，均不显著。因此目前不能把增益归因于森林结构。
3. **代理指标与读者熵明显不一致。** $F_z$ 与 reader 增益的相关系数仅 0.09（路径级）/0.17（跳级）；第二跳和第三跳的 mean reader gain 为负，而代理仍为正。这说明“支持状态信息”不能直接当作“阅读器答案不确定性下降”。
4. **删除实验显示许多边不是必要的。** 346 条边中，只有 38.2% 在删除后明显增加熵，51.7% 删除后熵下降。即使被标为支持事实的边，也只有 56/140 属于关键边。这支持“必要局部剪枝”的动机，也说明当前选中森林里存在冗余或误导性证据。
5. **T 固定为报告候选答案假设是限制。** 500 题中只有 68.8% 的标准答案在候选列表中；其余题目的 $H(A\mid Q,P)$ 只衡量候选列表内部的不确定性。若要让图节点充分进入目标空间，应根据图/混合候选重新生成 $T$。
6. **最终答案正确不等于路径正确。** 案例 B 是最直接的证据：最终 EM = 1，但分析的路径支持事实为 0/2，且路径的删除熵变很大。因此应把“答案正确”“路径支持”“读者熵下降”作为三个不同指标报告，而不是相互替代。

## 10. 开放思考：信息增益高的路径一定逻辑正确吗？

不一定。实验结果给出三层反例：

1. 代理 $F_z$ 和 reader 熵的相关性很弱，$F_z$ 高的路径不一定让 reader 更确定；
2. 高 reader 熵降的边可能是非支持事实，案例 B 中删除边 4→1 的 ΔH 为 +1.3304 bit，但该路径的支持事实为 0/2；
3. 删除后熵反而下降的边占 51.7%，说明“被选进路径”并不等于“提供了稳定信息”。

原因是条件熵/互信息衡量的是**统计依赖**，不是**因果或逻辑支持**。高信息增益可能来自排除错误候选答案、降低局部歧义，也可能来自表面上相关但逻辑上错误的关联；此外，代理标签、候选答案列表、阅读器偏差和选择时的集合效应都会影响数值。

因此更稳妥的结论是：信息增益可以作为路径排序和剪枝的**必要参考**，但不是逻辑正确性的**充分证据**；需要结合支持事实、删除实验、最终答案和人工路径审查共同判断。

## 11. 局限

- 局部图只覆盖每题 10 个段落，没有扩展到全库图；
- 依赖于报告固定的 $T$ 候选答案，68.8% 题目的候选列表含标准答案；
- reader 熵只在固定的最多 8 个候选答案上计算，不是开放域答案空间；
- 路径平均长度较短（1.488），2 跳和 3 跳样本仍偏少；
- 图边是标题提及、同段落与 Jaccard 的启发式关系，不是 LLM/人工关系抽取；
- 未接入 Microsoft GraphRAG、HippoRAG、LightRAG 等外部基线；
- 50 万级/全库图的扩展尚未验证。

## 12. 复现

在仓库根目录执行：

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

需要本地 T5 权重缓存、CUDA 和原报告的 400/500 题产物。主要输出：

- `results/edge_analysis_*.json/csv`：逐边删除、逐跳增益、路径级统计；
- `results/case_studies.json/csv`：两条路径案例；
- `results/course_metrics.json/csv`：课程要求的指标；
- `results/figures/`：关键图表。
