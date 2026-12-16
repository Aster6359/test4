"""Exact empirical entropies for top-5 MI evidence feature vectors.
Run: python analyze_overlap.py. No new ranking or label-based selection.
"""
import csv
import hashlib
import itertools
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean
from run_baselines import tokens

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'results_overlap'


def joint_entropy(*variables):
    if not variables:
        return 0.0
    n = len(variables[0])
    if n == 0 or any(len(v) != n for v in variables):
        raise ValueError('Expected equally sized, nonempty observations')
    return -sum((c/n)*math.log2(c/n) for c in Counter(zip(*variables)).values())


def conditional_entropy(target, *conditions):
    return joint_entropy(target, *conditions)-joint_entropy(*conditions)


def cmi(x, y, *conditions):
    return (joint_entropy(x, *conditions)+joint_entropy(y, *conditions)
            -joint_entropy(*conditions)-joint_entropy(x, y, *conditions))


def write_csv(name, rows):
    with (OUT/name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    source = ROOT/'results_mi/evidence.json'
    questions = json.loads(source.read_text(encoding='utf-8'))
    data = json.loads((ROOT/'data/hotpotqa/hotpot_dev_distractor_sample500_seed42.json').read_text(encoding='utf-8'))
    byid = {d['_id']: d for d in data}
    pairs, steps, sets, audits = [], [], [], []
    for q in questions:
        item = byid[q['id']]
        docs = [set(tokens(t+' '+s)) for t, ss in item['context'] for s in ss]
        n = len(docs)
        df = Counter(t for d in docs for t in d)
        content = [{t for t in d if df[t] <= n/2} for d in docs]
        key = [int(bool(d & set(q['key_terms']))) for d in docs]
        chosen = q['key_evidence_top5']
        xs = [[int(bool(content[r['node_index']] & d)) for d in content] for r in chosen]
        hk = joint_entropy(key)
        for a, b in itertools.combinations(range(len(xs)), 2):
            x, y = xs[a], xs[b]
            hx, hy, hxy = joint_entropy(x), joint_entropy(y), joint_entropy(x, y)
            mi = cmi(x, y)
            conditioned = cmi(x, y, key)
            new_y = cmi(key, y, x)
            new_x = cmi(key, x, y)
            coinfo = mi-conditioned
            row = {'question_id': q['id'], 'rank_i': a+1, 'rank_j': b+1,
                   'title_i': chosen[a]['title'], 'sent_id_i': chosen[a]['sent_id'],
                   'title_j': chosen[b]['title'], 'sent_id_j': chosen[b]['sent_id'],
                   'H_Xi_bits': hx, 'H_Xj_bits': hy, 'H_Xi_Xj_bits': hxy,
                   'H_Xj_given_Xi_bits': conditional_entropy(y, x),
                   'H_Xi_given_Xj_bits': conditional_entropy(x, y),
                   'I_Xi_Xj_bits': mi,
                   'I_Xi_Xj_given_K_bits': conditioned,
                   'I_K_Xi_bits': cmi(key, x), 'I_K_Xj_bits': cmi(key, y),
                   'I_K_Xi_Xj_bits': hk-conditional_entropy(key, x, y),
                   'I_K_Xj_given_Xi_bits': new_y,
                   'I_K_Xi_given_Xj_bits': new_x,
                   'co_information_bits': coinfo,
                   'normalized_pair_overlap': mi/min(hx, hy) if min(hx, hy)>1e-12 else None}
            assert min(mi, conditioned, new_x, new_y) >= -1e-10
            assert math.isclose(hxy, hx+conditional_entropy(y, x), abs_tol=1e-10)
            assert math.isclose(cmi(key, x)+new_y, row['I_K_Xi_Xj_bits'], abs_tol=1e-10)
            pairs.append(row)
        prefix = []
        for rank, (r, x) in enumerate(zip(chosen, xs), 1):
            before = conditional_entropy(key, *prefix)
            gain = cmi(key, x, *prefix)
            after = conditional_entropy(key, *prefix, x)
            assert math.isclose(before-after, gain, abs_tol=1e-10)
            steps.append({'question_id': q['id'], 'rank': rank, 'title': r['title'],
                          'sent_id': r['sent_id'], 'text': r['text'],
                          'standalone_MI_with_K_bits': cmi(key, x),
                          'H_K_given_previous_bits': before,
                          'conditional_MI_gain_bits': gain,
                          'H_K_given_selected_bits': after,
                          'is_gold_support_evaluation_only': r['is_gold_support']})
            prefix.append(x)
        residual = conditional_entropy(key, *xs)
        sets.append({'question_id': q['id'], 'selected_nodes': len(xs), 'H_K_bits': hk,
                     'H_selected_joint_bits': joint_entropy(*xs),
                     'H_K_given_selected_bits': residual,
                     'I_K_selected_bits': hk-residual,
                     'total_correlation_bits': sum(joint_entropy(x) for x in xs)-joint_entropy(*xs),
                     'explained_K_entropy_ratio': (hk-residual)/hk if hk>1e-12 else None})
        # Small raw binary table makes every entropy independently recomputable.
        audits.append({'question_id': q['id'], 'key_terms': q['key_terms'],
                       'selected_nodes': [[r['title'], r['sent_id']] for r in chosen],
                       'joint_counts_K_Xselected': [
                           {'state': list(state), 'count': count}
                           for state, count in sorted(Counter(zip(key, *xs)).items())]})
    write_csv('pairwise_overlap.csv', pairs)
    write_csv('incremental_information.csv', steps)
    write_csv('question_summary.csv', sets)
    (OUT/'joint_counts.json').write_text(json.dumps(audits, ensure_ascii=False, indent=2), encoding='utf-8')
    summary = {'question_count': len(sets), 'pair_count': len(pairs), 'selected_node_count': len(steps),
               'questions_without_selection': sum(r['selected_nodes']==0 for r in sets),
               'mean_pair_MI_bits': mean(r['I_Xi_Xj_bits'] for r in pairs),
               'mean_pair_CMI_given_K_bits': mean(r['I_Xi_Xj_given_K_bits'] for r in pairs),
               'pairs_with_overlap_ratio_at_least_0_8': sum((r['normalized_pair_overlap'] or 0)>=.8 for r in pairs),
               'zero_increment_nodes_tol_1e_10': sum(r['conditional_MI_gain_bits']<=1e-10 for r in steps),
               'mean_initial_K_entropy_bits': mean(r['H_K_bits'] for r in sets),
               'mean_residual_K_entropy_bits': mean(r['H_K_given_selected_bits'] for r in sets),
               'mean_set_total_correlation_bits': mean(r['total_correlation_bits'] for r in sets),
               'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
               'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUT/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    report(summary, pairs, steps, sets)
    plot(pairs, steps, questions[0])
    print(json.dumps(summary, indent=2))
    print(json.dumps([r for r in pairs if r['question_id']==questions[0]['id']][:1], indent=2))


def report(summary, pairs, steps, sets):
    text = '''联合熵、条件熵与条件互信息：信息重叠分析

模型与范围
固定500题，对上一轮MI排序筛选出的前5个正关联节点进行分析，不重新排序。
沿用results_mi的概率空间：每题均匀抽取候选句子Z。
K(Z)：Z是否包含问题中局部IDF最高的最多5个关键词之一。
X_i(Z)：Z与节点i是否共享局部df<=N/2的非停用词（标题+正文）。
概率由所有候选句子的经验计数得到，不用答案和支持事实；bit为统一单位。
统计分析针对二元词汇特征，不是句子含义或答案的不确定性。

公式及解释
H(X,Y)=-sum_xy p(x,y)log2 p(x,y)：联合熵；与H(X)+H(Y)比较才可分析重叠。
H(Y|X)=H(X,Y)-H(X)：知道X后，Y仍有多少不确定性。零值可能表示Y被X确定，也可能是Y本来为常量。
I(X;Y)=H(X)+H(Y)-H(X,Y)：两个节点特征共享的统计信息。
I(X;Y|K)=H(X,K)+H(Y,K)-H(K)-H(X,Y,K)：控制关键信息K后仍存在的节点间依赖。
I(K;Y|X)=H(K|X)-H(K|X,Y)：已知节点X后，节点Y对关键信息K的新增贡献。
I(K;X,Y)=I(K;X)+I(K;Y|X)：链式法则。
CoInfo=I(X;Y)-I(X;Y|K)=I(K;X)+I(K;Y)-I(K;X,Y)。
CoInfo为正可视为净冗余倾向，为负可视为净协同倾向；它不是非负的纯冗余量，不能替代PID分解。
normalized_pair_overlap=I(X;Y)/min(H(X),H(Y))；仅在分母非零时定义。
该比率衡量较低熵特征中可由另一特征解释的份额，不是句子语义重复率。
total_correlation=sum_i H(X_i)-H(X_1,...,X_m)：整组特征的总体依赖；不能简单加总所有成对MI替代。
参考：https://mathworld.wolfram.com/ConditionalMutualInformation.html

输出
pairwise_overlap.csv：节点对的联合熵、双向条件熵、MI、给定K的CMI、双向新增关键词信息、CoInfo与归一化重叠。
incremental_information.csv：沿上一轮排序逐个加入节点，记录H(K|已选)下降量与条件互信息。
question_summary.csv：每题整组联合熵、总相关、K剩余熵与解释比例。
joint_counts.json：每题(K,X1,...,Xm)的完整非零联合计数，可独立复算所有指标。
summary.json：汇总与输入/脚本SHA256；overlap_example.png：第一题的重叠和新增信息图。
复现：python analyze_overlap.py

汇总（pair均值按节点对加权；question均值对全部500题等权，包括无入选节点的问题）
'''
    for k, v in summary.items():
        text += f'{k}: {v}\n'
    text += '\n前10条高重叠节点对（仅作模型分析；并列时保持原始题序，不作为整体质量示例）\n'
    for r in sorted(pairs, key=lambda r: -(r['normalized_pair_overlap'] or 0))[:10]:
        text += f"{r['question_id']} | {r['title_i']}[{r['sent_id_i']}] / {r['title_j']}[{r['sent_id_j']}] | MI={r['I_Xi_Xj_bits']:.6f} | I(Xi;Xj|K)={r['I_Xi_Xj_given_K_bits']:.6f} | I(K;Xj|Xi)={r['I_K_Xj_given_Xi_bits']:.6f} | overlap={r['normalized_pair_overlap']:.4f}\n"
    text += '\n解释边界\n二元K只表示是否出现任一关键词，信息容量最多1bit，无法区分各关键词或推理步骤。\n新增信息为零不能据此删除真实支持句：句子可能提供关键年份，但其词汇特征对K没有额外区分力。\n经验概率受候选数量和特征划分影响；这些是描述性结果，没有置信区间或显著性检验。\n'
    (OUT/'report.txt').write_text(text, encoding='utf-8-sig')


def plot(pairs, steps, question):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    qid = question['id']
    m = len(question['key_evidence_top5'])
    mat = np.full((m,m), float('nan'))
    for r in pairs:
        if r['question_id']==qid:
            a,b = r['rank_i']-1,r['rank_j']-1
            mat[a,b]=mat[b,a]=r['I_Xi_Xj_bits']
    fig, axes = plt.subplots(1,2,figsize=(10,4.4))
    im = axes[0].imshow(mat, cmap='YlOrRd', vmin=0, vmax=1)
    for a in range(m):
        for b in range(m):
            if a!=b: axes[0].text(b,a,f'{mat[a,b]:.3f}',ha='center',va='center',fontsize=9)
    labels = [f'X{i+1}' for i in range(m)]
    axes[0].set(xticks=range(m),yticks=range(m),xticklabels=labels,yticklabels=labels,title='Pairwise MI (bits)')
    fig.colorbar(im,ax=axes[0],shrink=.8)
    rs = [r for r in steps if r['question_id']==qid]
    axes[1].bar(labels,[r['standalone_MI_with_K_bits'] for r in rs],alpha=.4,label='Standalone I(K;Xi)')
    axes[1].bar(labels,[r['conditional_MI_gain_bits'] for r in rs],width=.4,label='Incremental I(K;Xi | previous)')
    axes[1].set(title='Information about key feature K',ylabel='bits')
    axes[1].legend(fontsize=8)
    fig.suptitle(f'First fixed-sample question | {qid}\nLexical binary features; not semantic overlap',fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT/'overlap_example.png',dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
