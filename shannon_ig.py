"""Exact conditional mutual information for an explicit lexical proxy model.

Y = latent relevant candidate ID, with prior softmax(BM25), temperature=1.
X_i(Y) = 1 iff candidate Y and sentence i share at least one content term
whose local document frequency is <= N/2. This is a deterministic feature
of Y, so I(Y; X_i | X_A) = H(X_i | X_A), computed over ALL feature outcomes.
No gold labels, answer distribution, or observed feature values are assumed.
The prior and lexical observation model are assumptions, not calibrated truth.
"""
import math
from collections import Counter


def entropy(probabilities):
    """Shannon entropy in bits; probabilities must sum to 1."""
    return -sum(p * math.log2(p) for p in probabilities if p > 0)


def conditional_entropy(probabilities, groups):
    """H(Y | selected feature vector), averaging over all group outcomes."""
    masses = Counter()
    for p, group in zip(probabilities, groups):
        masses[group] += p
    return -sum(p * math.log2(p / masses[g])
                for p, g in zip(probabilities, groups) if p > 0)


def conditional_information_gain(probabilities, groups, feature):
    """I(Y; X | selected features) = H(X | selected features), deterministic X.

    Groups represent partitions induced by previously selected binary features.
    The returned value is a weighted sum of binary entropies, not the entropy
    of a single observed branch and not a before/after bag-of-words entropy.
    """
    branches = {}
    for p, g, x in zip(probabilities, groups, feature):
        branches.setdefault(g, [0.0, 0.0])[int(x)] += p
    return sum((a+b) * entropy([a/(a+b), b/(a+b)])
               for a, b in branches.values() if a+b > 0)


def select_shannon_ig(docs, bm25_scores, k=20, relevance_weight=.7):
    n = len(docs)
    if not n:
        return [], []
    peak = max(bm25_scores)
    weights = [math.exp(v-peak) for v in bm25_scores]
    total = sum(weights)
    probabilities = [w/total for w in weights]
    df = Counter(t for d in docs for t in d)
    content = [{t for t in doc if df[t] <= n/2} for doc in docs]
    # Feature values for each possible Y; can be precomputed without gold labels.
    features = [[bool(a & b) for b in content] for a in content]
    groups = [0] * n
    selected, trace = [], []
    remaining = set(range(n))
    scale = peak or 1
    while remaining and len(selected) < k:
        gains = {i: conditional_information_gain(probabilities, groups, features[i])
                 for i in remaining}
        def score(i):
            # A binary feature supplies at most 1 bit: no per-step rescaling.
            return relevance_weight * bm25_scores[i]/scale + (1-relevance_weight) * gains[i]
        best = max(remaining, key=lambda i: (score(i), -i))
        before = conditional_entropy(probabilities, groups)
        new_groups = [2*g + int(x) for g, x in zip(groups, features[best])]
        after = conditional_entropy(probabilities, new_groups)
        assert math.isclose(before-after, gains[best], abs_tol=1e-10)
        assert -.0000000001 <= gains[best] <= 1.0000000001
        trace.append({'step': len(selected)+1, 'node_index': best,
                      'entropy_before_bits': before, 'entropy_after_bits': after,
                      'information_gain_bits': gains[best], 'combined_score': score(best)})
        selected.append(best)
        remaining.remove(best)
        groups = new_groups
    return selected, trace
