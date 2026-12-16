# HotpotQA 支持句核验的期望信息增益

固定题目与可见特征 Z（问题、候选句、候选答案、BM25 与冻结 T5 分数）。T 是标准答案在规范化候选列表中的索引，未命中时合并为 OTHER。X_i 为第 i 句是否属于 supporting_facts。模型计算获知这些二元标注的期望价值，用作句子选择的代理分数。阅读器只获得问题和所选文本。实际阅读文本的价值仍需通过 QA 指标验证。

## 联合分布

P(T,X|Z) = π(T) ∏根节点 P(X_i|T,Z) ∏子节点 P(X_j|X_i,T,Z)

π 取训练折的答案位置频率，加一平滑，排除不存在的位置后重新归一化。每条句子最多匹配一次，优先跨段标题提及，再按词集合 Jaccard 和同段标志排序。方向按候选下标从小到大，只定义概率分解顺序，不代表因果。给定 T 后不同配对相互独立。逻辑回归共享参数，以支持标注为监督，特征包括 BM25、句子位置与长度、候选答案匹配、T5 对数分数及变化、父句与边特征及其与父句标注的交互。训练使用真实父句状态，推断枚举两种状态。未选父句按全概率公式边缘化。

搜索枚举原预算内的全部集合，最大化 I(T;X_S|Z)。Independent 使用同一模型的单句边缘分布乘积。原 CMI 和 BM25 沿用已保存的选句。各组都使用最多 5 句、256 输入 token。dag_bits 为统一按 DAG 模型计算的分数。near_duplicate 按词集 Jaccard 至少 0.8 统计，不代表语义重复。

## 复现

在本目录依次运行以下 PowerShell 命令。依赖相邻 setce_cmi 的冻结输入与可行集合、原始开发集、现有虚拟环境。reader.py 还需本机缓存的 T5 和 CUDA。

    ..\setce_baseline\.venv\Scripts\python.exe -B model.py
    ..\setce_baseline\.venv\Scripts\python.exe -B verify.py
    ..\setce_baseline\.venv\Scripts\python.exe -B reader.py

按题 ID 的 SHA256 排序轮流分配五折，每折训练 320 题、预测 80 题。400 题此前已用于方法分析，属于探索性结果。verify.py 对不超过七个节点的问题枚举完整联合分布，核对所有至多五句的子集。predictions.json 中 conditional 的维度依次为答案类别、节点、父状态，值为支持概率，根节点两列相同。labels 末项 null 表示 OTHER。selected 和 edges 均使用从零开始的节点索引。
