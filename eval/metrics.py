import math


def ndcg(ranked, relevant, k=10):
    dcg = sum(1 / math.log2(i + 2) for i, m in enumerate(ranked[:k]) if m in relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return dcg / ideal if ideal else 0.0


def recall(ranked, relevant, k=10):
    return len(set(ranked[:k]) & relevant) / len(relevant) if relevant else 0.0
