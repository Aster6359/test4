# 桥接实体与答案的联合信息增益

在本目录依次运行下列命令。依赖原有 dag_cmi/model.py、setce_cmi 冻结输入与可行集合、本地 T5 权重、CUDA 和原始 HotpotQA 开发集。

    ..\setce_baseline\.venv\Scripts\python.exe -B reasoning.py
    ..\setce_baseline\.venv\Scripts\python.exe -B reader.py
    ..\setce_baseline\.venv\Scripts\python.exe -B report.py

## 变量和假设

Z 包含已知问题、候选文本和模型特征。T 为答案候选位置或 OTHER。M 为桥接标题，取候选句跨段提到的候选标题之一或 null。规范化时删除标题末尾括号限定、忽略大小写和标点，要求至少三个字符。按问题未直接提及、被引用次数多、字母序排序。监督来自 bridge 题的支持句对另一支持标题的唯一指向。比较题、多义、无链接、越界和候选缺失均归 null。题型和支持标注不参与本题选句。X 为各句是否属于标准证据的二元变量。这个目标估计核验支持状态的信息价值，无法直接测量阅读器是否理解了关系。

沿用 DAG 配对和共享逻辑回归，增添桥接状态、对应段落、跨段提及及首句特征。按题五折，训练折估计 M 和 T 排名的联合频率，加一平滑并限制到可用类别。P(M,T,X|Z) 分解为该先验和所有节点给定 M、T、Z 及可选父状态的条件概率乘积。用同一联合分布比较 Answer 与 Joint，前者边缘化 M 后计算答案互信息，后者保留 M。均搜索最多五句、含问题至多 256 token 的集合。predictions.json 的 bits 依次为 I(T;X_S)、I(M,T;X_S)、I(M;X_S)、I(M;X_S|T)，共同条件 Z 省略。

## 评价范围

summary.json 的 all 是全部 400 题，unique 是唯一指向的 233 题，available 是候选中存在对应指向的 223 题。link 指选中提及中间标题的标准句，chain 还要求选中该标题段落的至少一条标准句。链指标是结构代理，与生成弱标签的规则有关。一个样本标注句号越界，保留原召回分母。ci95 是 Joint 减 Answer 的逐题配对 bootstrap 区间，重采样 5000 次，不重新训练。此前已多次分析此开发集，结果仅作探索。report.py 对至多七节点问题枚举完整联合分布，核对两组所选集合共 576 次。
