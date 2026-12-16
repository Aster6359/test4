SetCE参考基线：本机规模、段落级检索实现

对应论文：https://arxiv.org/html/2607.05712v2
独立实现论文方法，不是作者官方代码，也不是论文整表数值复现。
当前范围：Bi、ParaSet、ListCE、SetCE、ParaSet->SetCE五条检索链路。
不加入信息增益、不加充分性分类损失、不加自定义图剪枝。

本次配置：官方train中2048题训练、另500题内部验证；400题官方dev已查看子集用于工程评价。
候选是每题10个完整段落，不是之前12个句子。保留了尚未使用的dev题目储备。
Contriever平均池化向量和点积检索；DeBERTa-v3-base；SetCE从本地ListCE检查点初始化。
集合构造包含加/删/换和in-batch样本；正例对全部与相邻质量级间隔损失；ParaSet缓存与束宽2搜索，保留所有深度。
原论文未公开的训练轮数、batch、长度及采样细节在config.json和protocol.json中明确记录。
训练一轮ListCE、一轮SetCE、五轮ParaSet。512-token输入采用均分段落长度的显式截断，不能声称每个选中段落的每条事实都被编码器看到。
这里的支持率按段落计算，不与以前的句子级Recall直接等同。
论文全量训练、全局候选池与Qwen3-8B答案生成均不是本次已完成范围。

环境：本目录.venv，复用系统torch与transformers，额外安装sentencepiece、pyarrow。
正式入口：.venv/Scripts/python.exe -u pipeline.py all
启动时stdout重定向run.log，stderr重定向stderr.log；status.json记录阶段和出错状态。
日志示例：TRAIN setce epoch=1/1 query=101/2048 ... eta_min=...
顺序：prepare -> embed -> paraset -> listce -> setce -> evaluate -> verify。
每阶段完成写stage_seconds.json。训练检查点：paraset.pt、listce.pt、setce.pt。
最终summary.csv、report.txt、per_question.json与predictions.json自动保存。
出现失败时status.json会标记failed，stderr.log包含异常；没有PIPELINE COMPLETE不能认为完成。

启动前：test_core.py的9项方法测试；benchmark.py显存测试；preflight.py实际单query梯度有限性测试。
启动前检查不保存正式模型；正式启动后由用户自行查看进度。

以后扩大规模应重新锁定配置与独立评价协议，不能把本次结果改称原论文数值复现。
