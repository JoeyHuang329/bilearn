---
id: scaled-dot-product-attention
name_en: Scaled Dot-Product Attention
name_zh: 縮放點積注意力
aliases: []
branches:
- CS/Artificial Intelligence/Natural Language Processing
- Math/Algebra
related:
- Multi-Head Attention
- Self-Attention
sources:
- type: pdf
  slug: attention
  title: Attention Is All You Need
  anchor: p.4
  url: https://arxiv.org/pdf/1706.03762#page=4
---

## 定義

We compute the dot products of the query with all keys, divide each by sqrt(dk), and apply a softmax function to obtain the weights on the values.

## 各來源的說法

### Attention Is All You Need（p.4）

We compute the dot products of the query with all keys, divide each by sqrt(dk), and apply a softmax function to obtain the weights on the values.

[前往來源](https://arxiv.org/pdf/1706.03762#page=4)

## 我的筆記

