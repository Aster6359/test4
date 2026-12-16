# HotpotQA 信息论证据检索复现

本仓库整理了 HotpotQA 多跳问答证据检索实验的代码，包括 SetCE 段落检索方法复现、BM25 基线、信息论证据选择、DAG 节点依赖建模及问答评测工具。

## 代码内容

- `experiments/setce_baseline/`：小规模 SetCE 段落检索实现及相关检查代码。
- `experiments/setce_cmi/`：基于条件互信息的预算约束句子选择与评测代码。
- `experiments/dag_cmi/`：用于刻画候选证据节点依赖关系的 DAG 模型。
- `experiments/reasoning_mi/`：引入弱监督桥接实体，联合评估答案信息与推理信息。其子目录还包括留出集、预算、归一化及敏感性分析代码。
- `experiments/shannon_toy/`：用于检验若干信息论场景的合成示例。
- 根目录中的 Python 文件：BM25、信息增益、证据排序及信息重叠分析辅助代码。

## 复现范围与限制

SetCE 部分是对方法的独立实现，并非论文作者发布的官方代码，也不构成对原论文全部实验表格的复现。具体训练设置和与原论文的差异会记录在实验说明及运行时生成的协议文件中。

本仓库仅发布代码，不包含 HotpotQA 数据、预训练模型权重、缓存中间文件或实验结果。部分后续实验需要前序步骤生成的中间文件，以及本地数据和模型。运行前请阅读相应目录中的 README。不同软件版本、硬件和模型版本可能导致结果差异。

## 环境与运行

建议使用 Python 3.11 或更高版本。请先根据操作系统和 CUDA 版本安装适用的 PyTorch，再安装其余依赖：

```bash
python -m pip install -r requirements.txt
```

运行 SetCE 基线前，需要将 HotpotQA 开发集放置在 `data/hotpotqa/hotpot_dev_distractor_v1.json`。然后进入 `experiments/setce_baseline/`，运行下载脚本获取公开训练数据与编码器文件，并启动基线流程：

```bash
python download.py
python pipeline.py all
```

部分分析可在 CPU 上运行。模型训练和 T5 阅读器评测面向支持 CUDA 的环境。运行阅读器评测前，请将 `T5_QA_MODEL` 设置为本地 T5 QA 模型目录。条件互信息与推理信息实验还需要前序阶段生成的文件，详情见各实验目录中的说明。

## 参考文献

- Yang 等，2018， [HotpotQA：面向多样化、可解释多跳问答的数据集](https://aclanthology.org/D18-1259/)。
- Izacard 等，2022，[基于对比学习的无监督稠密信息检索](https://aclanthology.org/2022.acl-long.500/)。
- He 等，2023，[DeBERTaV3](https://arxiv.org/abs/2111.09543)。
- Song 和 Lee，2026，[对集合打分，而非累加段落分数：高效的集合检索](https://arxiv.org/html/2607.05712v2)。

原始数据集与预训练模型各自遵循其许可和署名要求，本仓库不重新分发这些资源。
