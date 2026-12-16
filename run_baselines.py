"""Reproducible sentence retrieval on the fixed HotpotQA subset.

Run: python run_baselines.py
Ranking uses only question, context titles and sentences. Gold facts are used
exclusively in evaluation. No answer model or external knowledge is used.
"""
import csv
import hashlib
import json
import math
import platform
import re
from collections import Counter
from pathlib import Path
from statistics import mean
from shannon_ig import select_shannon_ig

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'data/hotpotqa/hotpot_dev_distractor_sample500_seed42.json'
OUT = ROOT / 'results'
KS = [2, 5, 10, 20]
STOP = set('a an the and or of to in on at for from by with is are was were be been being this that these those it its as which who what when where how do does did have has had'.split())

def tokens(text):
    return [w for w in re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower()) if w not in STOP]

def retrieve(question, context):
    nodes = [{'title': title, 'sent_id': i, 'text': sent}
             for title, sentences in context for i, sent in enumerate(sentences)]
    docs = [Counter(tokens(n['title'] + ' ' + n['text'])) for n in nodes]
    n = len(docs)
    df = Counter(t for doc in docs for t in doc)
    lengths = [sum(d.values()) for d in docs]
    avgdl = mean(lengths) or 1
    query = Counter(tokens(question))
    idf = {t: math.log(1 + (n - f + .5) / (f + .5)) for t, f in df.items()}
    bm25 = [sum(idf[t] * d[t] * 2.5 / (d[t] + 1.5 * (.25 + .75 * length / avgdl))
                 for t in query if t in d) for d, length in zip(docs, lengths)]
    # Smooth TF-IDF, log TF and cosine normalization. Fit independently within
    # each question's candidate context; no cross-question vocabulary or labels.
    tidf = {t: math.log((1+n)/(1+f)) + 1 for t, f in df.items()}
    qv = {t: (1+math.log(f)) * tidf[t] for t, f in query.items() if t in tidf}
    qnorm = math.sqrt(sum(v*v for v in qv.values())) or 1
    tfidf = []
    for doc in docs:
        dv = {t: (1+math.log(f)) * tidf[t] for t, f in doc.items()}
        norm = math.sqrt(sum(v*v for v in dv.values())) or 1
        tfidf.append(sum(v * dv.get(t, 0) for t, v in qv.items()) / (qnorm*norm))
    rankings = {'BM25': sorted(range(n), key=lambda i: (-bm25[i], i)),
                'TF-IDF': sorted(range(n), key=lambda i: (-tfidf[i], i))}
    rankings['BM25+ShannonIG'], trace = select_shannon_ig(docs, bm25, max(KS))
    return nodes, rankings, trace

def evaluate(nodes, ranking, gold, k):
    selected = [nodes[i] for i in ranking[:k]]
    predicted = {(n['title'], n['sent_id']) for n in selected}
    hits = len(predicted & gold)
    word_tokens = sum(len(re.findall(r"\w+|[^\w\s]", n['title']+' '+n['text'])) for n in selected)
    termsets = [set(tokens(n['text'])) for n in selected]
    pairs = [len(a & b)/len(a | b) if a | b else 0
             for i, a in enumerate(termsets) for b in termsets[i+1:]]
    return {'recall': hits/len(gold), 'all_facts': int(gold <= predicted),
            'nodes': len(selected), 'tokens': word_tokens,
            'non_support_rate': 1-hits/len(selected) if selected else 0,
            'lexical_redundancy': mean(pairs) if pairs else 0, 'hits': hits,
            'gold_count': len(gold)}

def main():
    OUT.mkdir(exist_ok=True)
    data = json.loads(SOURCE.read_text(encoding='utf-8'))
    assert len(data) == 500 and len({d['_id'] for d in data}) == 500
    details, predictions, traces = [], [], []
    missing = []
    for item in data:
        nodes, rankings, trace = retrieve(item['question'], item['context'])
        traces.append({'id': item['_id'], 'steps': trace})
        gold = {tuple(f) for f in item['supporting_facts']}
        assert gold
        available = {(n['title'], n['sent_id']) for n in nodes}
        missing.extend([{'id': item['_id'], 'fact': list(f)} for f in sorted(gold-available)])
        for method, ranking in rankings.items():
            predictions.append({'id': item['_id'], 'method': method,
                                'selected_facts': [[nodes[i]['title'], nodes[i]['sent_id']] for i in ranking[:max(KS)]]})
            for k in KS:
                details.append({'id': item['_id'], 'type': item['type'], 'method': method, 'k': k,
                                **evaluate(nodes, ranking, gold, k)})
    summary = []
    for method in rankings:
        for k in KS:
            rows = [d for d in details if d['method'] == method and d['k'] == k]
            summary.append({'method': method, 'k': k, 'sample_count': len(rows),
                            **{key: mean(r[key] for r in rows) for key in
                               ['recall', 'all_facts', 'nodes', 'tokens', 'non_support_rate', 'lexical_redundancy']},
                            'micro_recall': sum(r['hits'] for r in rows)/sum(r['gold_count'] for r in rows)})
    for filename, rows in [('summary.csv', summary), ('per_question.csv', details)]:
        with (OUT/filename).open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (OUT/'predictions.json').write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding='utf-8')
    (OUT/'entropy_trace.json').write_text(json.dumps(traces, ensure_ascii=False, indent=2), encoding='utf-8')
    manifest = {'python': platform.python_version(), 'sample_count': len(data), 'seed': 42,
                'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'k_values': KS, 'bm25_k1': 1.5, 'bm25_b': .75,
                'ig_module_sha256': hashlib.sha256((ROOT/'shannon_ig.py').read_bytes()).hexdigest(),
                'relevance_weight': .7, 'shannon_ig_weight': .3,
                'prior': 'softmax(raw BM25), temperature=1',
                'latent_variable': 'Y = relevant candidate sentence identity (proxy)',
                'observation': 'X_i(Y)=shared content term with local df<=N/2',
                'gain': 'I(Y;X_i|X_selected)=H(Y|X_selected)-H(Y|X_selected,X_i), bits, expectation over all outcomes',
                'missing_gold_facts': missing,
                'candidate_nodes_mean': mean(sum(len(s) for _, s in d['context']) for d in data),
                'gold_facts_mean': mean(len(set(map(tuple, d['supporting_facts']))) for d in data),
                'reader': None}
    (OUT/'run_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    report(summary, manifest)
    plot(summary)
    print(json.dumps(summary, indent=2))

def report(rows, manifest):
    text = '''HotpotQA 检索基线实验报告

数据与字段
使用 data/hotpotqa/hotpot_dev_distractor_sample500_seed42.json，500题，固定随机种子42，所有方法使用相同样本。
完整开发集7405题；来源、许可、下载镜像和SHA256见 data/hotpotqa/metadata.json。
官方主页 https://hotpotqa.github.io/ ，官方仓库 https://github.com/hotpotqa/hotpot 。
官方服务器无法连接，使用第三方同名文件镜像，未与官方文件进行逐字节比对。
_id是问题标识；question是问题；answer是答案；type是题型；level是难度；
context为[标题,句子列表]；supporting_facts为[标题,从0开始的句子下标]。

实验设置
以原始句子作为节点，按原始段落和句序展平，不另行分句；检索文本为“标题+句子”。
所有候选都来自当前问题的context，IDF也仅由当前候选句子估计。
小写化、正则英文/数字分词，去除代码中固定的停用词，不做词干化。
BM25：k1=1.5，b=0.75；IDF=ln(1+(N-df+0.5)/(df+0.5))；查询词去重。
TF-IDF：idf=ln((1+N)/(1+df))+1，tf=1+ln(count)，采用余弦相似度。
BM25+ShannonIG为香农熵信息增益策略，概率模型定义如下：
Y为潜在相关候选句子的编号；P(Y=j)=exp(BM25_j)/sum_l exp(BM25_l)，温度固定为1。
这个先验是未经校准的词法模型假设，不是真实答案或真实相关性的概率。
X_i(Y)=1当且仅当候选Y与句子i共享至少一个局部df<=N/2的非停用词；否则为0。
已选句子的二元特征向量X_A将Y的取值划分成若干组，按先验质量对全部组加权。
H(Y|X_A)=sum_g P(g)*[-sum_j P(j|g)*log2(P(j|g))]。
IG_i=H(Y|X_A)-H(Y|X_A,X_i)=I(Y;X_i|X_A)，单位bit。
由于X_i是Y的确定函数，也可精确计算为sum_g P(g)*h2(P(X_i=1|g))。
每步score=0.7*BM25/maxBM25+0.3*IG_i；二元特征的增益至多1 bit。
这是对所有可能特征结果取期望的条件互信息，不是仅计算某个分支的熵差。
未使用“已观察到特征为1”之类的实际证据，也没有假装更新答案后验。
公式依据：https://www.teach.cs.toronto.edu/~csc311notes/decision_trees/dt_infogain.html
entropy_trace.json保存逐题逐步的选择及条件熵；程序断言IG等于前后条件熵之差。
参数预先固定，没有根据这500题的标签调参。所有方法同分时按候选原始顺序排序。
排序函数仅接收question和context，答案和支持事实不参与排序。

指标定义
Supporting Fact Recall@K（主指标）：每题命中的唯一[标题,句号]支持事实数/该题金标准支持事实数，再对500题取平均。
micro_recall：全体命中数/全体金标准数。all_facts：所有金标准都被召回的问题占比。
nodes：实际选择句子数，最多K；候选不足K时全部选择。
tokens：标题+句子按Unicode单词或标点统计，属于统一的词符数量代理，不是某个大模型的实际token数。
non_support_rate：1-命中支持事实数/所选节点数，即非金标准支持节点比例；它不等于语义重复率。
lexical_redundancy：所选句子去停用词后词集合的两两Jaccard相似度均值，作为词汇冗余代理。
未使用固定阅读器，因此不报告Answer EM/F1。

复现
python data/hotpotqa/sample_dataset.py
python -m pip install -r requirements-baseline.txt
python run_baselines.py
运行将更新results目录；summary.csv是汇总，per_question.csv是逐题指标，predictions.json是可审查排序结果。
run_manifest.json保存运行参数、样本与脚本SHA256和缺失支持事实检查。

结果（百分比列：Recall、AllFacts、非支持率、词汇冗余）
方法                 K   Recall  AllFacts  平均节点  平均词符  非支持率  词汇冗余
'''
    for r in rows:
        text += f"{r['method']:20s} {r['k']:2d}  {100*r['recall']:6.2f}  {100*r['all_facts']:7.2f}  {r['nodes']:8.2f}  {r['tokens']:8.2f}  {100*r['non_support_rate']:7.2f}  {100*r['lexical_redundancy']:7.2f}\n"
    bm = next(r for r in rows if r['method']=='BM25' and r['k']==5)
    tf = next(r for r in rows if r['method']=='TF-IDF' and r['k']==5)
    cov = next(r for r in rows if r['method']=='BM25+ShannonIG' and r['k']==5)
    text += f'''\n结果分析
平均候选节点{manifest['candidate_nodes_mean']:.2f}，平均支持事实{manifest['gold_facts_mean']:.2f}。
不存在于context中的金标准支持事实共{len(manifest['missing_gold_facts'])}条；这些事实仍保留在召回率分母中。
K=5时BM25 Recall={bm['recall']:.2%}；TF-IDF相对BM25差{100*(tf['recall']-bm['recall']):+.2f}个百分点。
BM25+ShannonIG相对BM25差{100*(cov['recall']-bm['recall']):+.2f}个百分点。
该差异是当前固定样本的描述性结果，未进行统计显著性检验，也不作为独立测试集泛化结论。
提高K通常扩大支持事实覆盖，同时增加上下文开销；请结合retrieval_metrics.png权衡。
词法方法无法直接识别问题中未出现的桥接实体，因此仅靠问题词匹配存在多跳召回限制。
支持事实标注不是所有相关句子的穷尽清单，非支持率不可直接解释为无用信息比例。
ShannonIG衡量词汇关联特征对潜在相关句子编号的区分能力，不等于答案信息增益，也不保证提高支持事实召回。
相关句子先验、词汇观测模型及0.7/0.3组合权重仍是建模选择；香农熵计算本身是精确的。
此前Coverage代码与结果保存在results_coverage目录。
'''
    (OUT/'report.txt').write_text(text, encoding='utf-8-sig')

def plot(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    for method in dict.fromkeys(r['method'] for r in rows):
        rs = [r for r in rows if r['method']==method]
        for ax, metric in zip(axes, ['recall', 'tokens', 'non_support_rate']):
            ax.plot([r['k'] for r in rs], [r[metric]*(1 if metric=='tokens' else 100) for r in rs], marker='o', label=method)
    for ax, title, ylabel in zip(axes, ['Supporting fact recall', 'Selected context size', 'Non-supporting node rate'], ['Macro recall (%)', 'Word/punctuation tokens (proxy)', 'Rate (%)']):
        ax.set(title=title, xlabel='K (sentence nodes)', ylabel=ylabel, xticks=KS)
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=8)
    fig.suptitle('HotpotQA dev distractor | fixed 500 questions | seed 42')
    fig.tight_layout()
    fig.savefig(OUT/'retrieval_metrics.png', dpi=180)
    fig.savefig(OUT/'retrieval_metrics.svg')
    plt.close(fig)

if __name__ == '__main__':
    main()
