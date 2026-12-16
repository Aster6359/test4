"""Rank nodes by empirical mutual information with query key information.

Probability space: uniformly sample one candidate sentence Z for each question.
K(Z): Z contains any of the five highest-local-IDF query terms.
X_i(Z): Z and node i share a content term (local df <= N/2).
MI(X_i; K) is exact for this empirical joint distribution, not semantic MI.
Gold support facts are accessed only AFTER all rankings and selections exist.
Run: python rank_key_evidence.py
"""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean
from run_baselines import tokens, evaluate

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'results_mi'
SOURCE = ROOT/'data/hotpotqa/hotpot_dev_distractor_sample500_seed42.json'


def mutual_information(counts):
    """2x2 joint counts indexed by X then K; return MI in bits."""
    total = sum(map(sum, counts))
    if total <= 0:
        raise ValueError('Empty joint distribution')
    px = [sum(row)/total for row in counts]
    pk = [sum(counts[x][k] for x in (0, 1))/total for k in (0, 1)]
    return sum((counts[x][k]/total)*math.log2((counts[x][k]/total)/(px[x]*pk[k]))
               for x in (0, 1) for k in (0, 1) if counts[x][k])


def rank_nodes(question, context):
    nodes = [{'title': title, 'sent_id': i, 'text': sent}
             for title, sentences in context for i, sent in enumerate(sentences)]
    docs = [set(tokens(node['title']+' '+node['text'])) for node in nodes]
    n = len(docs)
    df = Counter(t for doc in docs for t in doc)
    qterms = set(tokens(question)) & set(df)
    # IDF decreases monotonically with df; deterministic alphabetical tie break.
    key_terms = sorted(qterms, key=lambda t: (df[t], t))[:5]
    keyset = set(key_terms)
    key_feature = [int(bool(doc & keyset)) for doc in docs]
    content = [{t for t in doc if df[t] <= n/2} for doc in docs]
    scored = []
    for i, node in enumerate(nodes):
        feature = [int(bool(content[i] & other)) for other in content]
        counts = [[0, 0], [0, 0]]
        for x, key in zip(feature, key_feature):
            counts[x][key] += 1
        mi = mutual_information(counts)
        nx = sum(counts[1])
        nk = counts[0][1]+counts[1][1]
        # MI also detects negative association. A positive MI alone is not
        # sufficient for positive evidence. Test association direction separately.
        positive = counts[1][1]*n > nx*nk
        scored.append({'node_index': i, **node, 'mi_bits': mi,
                       'positive_association': positive,
                       'key_terms_in_node': sorted(docs[i] & keyset),
                       'joint_counts_x_k': counts,
                       'p_key_given_x1': counts[1][1]/nx if nx else None,
                       'p_key': nk/n})
    scored.sort(key=lambda r: (-r['mi_bits'], r['node_index']))
    for rank, row in enumerate(scored, 1):
        row['mi_rank'] = rank
    eligible = [r for r in scored if r['positive_association'] and r['mi_bits'] > 1e-12]
    for rank, row in enumerate(eligible, 1):
        row['evidence_rank'] = rank
    return nodes, key_terms, scored, eligible


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    data = json.loads(SOURCE.read_text(encoding='utf-8'))
    assert len(data) == 500
    questions, flat, metrics = [], [], []
    for item in data:
        nodes, keys, scored, eligible = rank_nodes(item['question'], item['context'])
        # From here on gold is used for offline evaluation only.
        gold = set(map(tuple, item['supporting_facts']))
        for row in scored:
            row['is_gold_support'] = (row['title'], row['sent_id']) in gold
            flat.append({'question_id': item['_id'], 'question': item['question'],
                         'key_terms': '|'.join(keys), 'mi_rank': row['mi_rank'],
                         'evidence_rank': row.get('evidence_rank', ''),
                         'title': row['title'], 'sent_id': row['sent_id'], 'text': row['text'],
                         'mi_bits': row['mi_bits'], 'positive_association': row['positive_association'],
                         'selected_top5': row.get('evidence_rank', 999999) <= 5,
                         'key_terms_in_node': '|'.join(row['key_terms_in_node']),
                         'joint_counts_x_k': json.dumps(row['joint_counts_x_k']),
                         'is_gold_support': row['is_gold_support']})
        ranking = [r['node_index'] for r in eligible]
        for k in [2, 5, 10, 20]:
            metrics.append({'id': item['_id'], 'method': 'MI-KeyInfo', 'k': k,
                            **evaluate(nodes, ranking, gold, k)})
        questions.append({'id': item['_id'], 'question': item['question'],
                          'key_terms': keys, 'candidate_count': len(nodes),
                          'eligible_count': len(eligible), 'candidate_ranking': scored,
                          'key_evidence_top5': eligible[:5],
                          'gold_facts_for_evaluation_only': sorted(gold)})
    write_csv(OUT/'node_ranking.csv', flat)
    write_csv(OUT/'per_question.csv', metrics)
    (OUT/'evidence.json').write_text(json.dumps(questions, ensure_ascii=False, indent=2), encoding='utf-8')
    summary = []
    for k in [2, 5, 10, 20]:
        rows = [r for r in metrics if r['k']==k]
        summary.append({'method': 'MI-KeyInfo', 'k': k, 'sample_count': len(rows),
                        **{m: mean(r[m] for r in rows) for m in
                           ['recall', 'all_facts', 'nodes', 'tokens', 'non_support_rate', 'lexical_redundancy']}})
    write_csv(OUT/'summary.csv', summary)
    manifest = {'sample_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'sample_count': len(data), 'key_term_count_max': 5,
                'zero_eligible_questions': sum(q['eligible_count']==0 for q in questions),
                'gold_used_for_ranking': False,
                'probability_space': 'Z uniform over current question candidate sentences',
                'K': 'contains any of top-5 local IDF query terms',
                'X_i': 'shares a content term with node i, local df<=N/2',
                'ranking': 'MI descending, original index for ties',
                'evidence_filter': 'MI>1e-12 and P(X_i=1,K=1)>P(X_i=1)P(K=1)',
                'formula_source': 'https://en.wikipedia.org/wiki/Mutual_information'}
    (OUT/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    report(questions, summary, manifest)
    print(json.dumps(summary, indent=2))
    for q in questions[:1]:
        print(json.dumps({k:v for k,v in q.items() if k!='candidate_ranking'}, ensure_ascii=True, indent=2))


def report(questions, summary, manifest):
    text = '''节点与关键信息的互信息排序：实验结果与关键证据

概率模型与排序
每题独立地从其候选句子中均匀抽取Z，每个候选概率为1/N。
关键信息：问题中出现在候选文本内、局部IDF最高的最多5个非停用词；同IDF时按字母顺序。
K(Z)=1表示Z的标题+正文包含至少一个关键信息词，否则为0。
X_i(Z)=1表示Z与节点i共享至少一个局部df<=N/2的非停用词，否则为0。
对四种(X_i,K)组合计数，除以N得到联合概率和边缘概率。
MI(X_i;K)=sum_x,k P(x,k)*log2(P(x,k)/(P(x)P(k)))，单位bit。
定义参考 https://en.wikipedia.org/wiki/Mutual_information 。
对全部候选按MI降序排列，同分按原始节点下标排序。
MI也可能表示负关联，因此只把MI>1e-12且P(1,1)>P(X=1)P(K=1)的节点列为可选证据。
在合格节点中按MI顺序取前5条作为关键证据候选；不足5条时保留实际数量，不以标签补齐。
这是明确词汇模型上的经验互信息，不是单个句子字符串天然具有的互信息，也不是与真实答案的互信息。
正关联并不保证该节点语义上支持答案；is_gold_support字段只用于离线核验，未参与关键词、互信息或排序。

哪些输出可作为实验关键证据
1. node_ranking.csv：每个候选的MI得分、正/负关联、完整排序、标题、0基句号、原句、是否入选、标准支持标注。
2. evidence.json：逐题关键词、完整候选排序及前5条关键证据候选；joint_counts_x_k可复算每个MI值。
3. summary.csv：Supporting Fact Recall@K、全部支持事实命中率、节点数、词符数量和冗余代理。
4. 本报告的逐题证据：可以检查选中句子如何关联问题、是否为标准支持事实以及漏掉了哪些标准事实。
互信息高或正关联只能证明该词汇模型中的统计关联；更直接的检索质量证据是与supporting_facts核对后的召回率。

复现：python rank_key_evidence.py
样本：固定500题，seed=42，与此前BM25实验完全相同。
依赖与分词规则沿用run_baselines.py。旧版结果保留在results和results_coverage。
'''
    text += f"没有合格证据候选的问题数：{manifest['zero_eligible_questions']}。\n\n汇总\n"
    for r in summary:
        text += f"K={r['k']}: Recall={r['recall']:.2%}, AllFacts={r['all_facts']:.2%}, 平均节点={r['nodes']:.2f}, 平均词符={r['tokens']:.2f}, 非支持率={r['non_support_rate']:.2%}, 词汇冗余={r['lexical_redundancy']:.2%}\n"
    old = list(csv.DictReader((ROOT/'results/summary.csv').open(encoding='utf-8-sig')))
    baseline = next(r for r in old if r['method']=='BM25' and r['k']=='5')
    current = next(r for r in summary if r['k']==5)
    text += f"\nK=5时，BM25 Recall={float(baseline['recall']):.2%}，本方法={current['recall']:.2%}，差{100*(current['recall']-float(baseline['recall'])):+.2f}个百分点。没有进行显著性检验。\n"
    text += '局限：关键词不含桥接实体时可能漏检；二元化和小样本经验概率会损失信息；互信息不区分因果与相关，也没有语义阅读器核验。\n\n逐题关键证据候选（英文原文）\n'
    for q in questions:
        text += f"\n问题ID：{q['id']}\n问题：{q['question']}\n关键词：{', '.join(q['key_terms'])}\n"
        for row in q['key_evidence_top5']:
            text += f"[{row['evidence_rank']}] {row['title']} | sent_id={row['sent_id']} | MI={row['mi_bits']:.6f} bit | 标准支持事实={'是' if row['is_gold_support'] else '否'}\n{row['text']}\n"
        selected = {(r['title'],r['sent_id']) for r in q['key_evidence_top5']}
        missed = [g for g in q['gold_facts_for_evaluation_only'] if tuple(g) not in selected]
        text += f"未选中的标准支持事实：{json.dumps(missed, ensure_ascii=False)}\n"
    (OUT/'evidence_report.txt').write_text(text, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
