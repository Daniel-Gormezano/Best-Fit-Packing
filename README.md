# Fewer Truncations Improve Language Modeling

**Daniel Gormezano and Israel Lwamba**  
DS 5690 | Paper Presentation

Based on [Fewer Truncations Improve Language Modeling](https://proceedings.mlr.press/v235/ding24f.html) by Hantian Ding et al. (AWS AI Labs, ICML 2024).

The paper investigates whether language models can learn more effectively by changing how their training data is organized. The authors introduce **Best-Fit Packing**, a method that reduces unnecessary document splits while maintaining comparable training efficiency. The transformer architecture itself does not change.

## Contents

- [Preparing the training data](#1-preparing-the-training-data)
- [Why splitting documents matters](#2-why-splitting-documents-matters)
- [Best-Fit Packing](#3-best-fit-packing)
- [The packing algorithm](#4-the-packing-algorithm)
- [Attention masking](#5-attention-masking)
- [Experimental results](#6-experimental-results)
- [Applications and limitations](#7-applications-and-limitations)
- [Interactive activity and discussion](#8-interactive-activity-and-discussion)
- [References](#references)

## 1. Preparing the Training Data

During LLM pretraining, documents of different lengths are grouped into training sequences. Let $L$ denote the maximum sequence length in tokens.

Two common approaches are padding and concatenation. Padding keeps documents separate but leaves unused token positions. Concatenation joins the documents together and cuts the resulting token stream into sequences of length $L$, which may split documents unnecessarily.

Consider four documents containing 5, 6, 3 and 2 tokens, with $L = 8$. Each character below represents one token; `·` represents unused space.

```text
Padding                 Concatenation

[A A A A A · · ·]       [A A A A A B B B]
[B B B B B B · ·]       [B B B C C C D D]
[C C C · · · · ·]
[D D · · · · · ·]
```

| Metric | Padding | Concatenation |
|---|---:|---:|
| Training sequences | 4 | 2 |
| Document splits | 0 | 1 |
| Token utilization | 50% | 100% |

Concatenation uses all available positions in this example, but Document B is divided between two independent training sequences. The examples in this README omit document-boundary tokens for simplicity. [1, 2, 4]

## 2. Why Splitting Documents Matters

During autoregressive training, a model predicts the next token using preceding tokens in the same sequence. It cannot attend to tokens in another training sequence.

For example, suppose the following sentence is split during preprocessing:

| Training sequence | Text |
|---|---|
| Sequence 1 | Harrison, Michael, Jackson, Nathan, and James dressed up as |
| Sequence 2 | characters from Shrek for Halloween. |

When processing Sequence 2, the model does not have the names or the preceding phrase available as context. All the original tokens may still exist in the training dataset, but the relationship between them is no longer visible within this training example.

The same problem occurs in code when a variable definition and its subsequent use appear in different sequences. The authors argue that repeatedly learning from fragmented documents can weaken a model's ability to use context and generate supported statements. [1, 2]

## 3. Best-Fit Packing

Best-Fit Packing changes how documents are assigned to training sequences. Rather than concatenating documents in their original order, it groups them according to their lengths.

Suppose $L = 1{,}000$ and documents A, B and C contain 700, 500 and 300 tokens, respectively. Each character in the diagram represents 100 tokens.

```text
Concatenation                 Best-Fit Packing

[A A A A A A A B B B]         [A A A A A A A C C C]
[B B C C C · · · · ·]         [B B B B B · · · · ·]

1 split                       0 splits
2 sequences                   2 sequences
75% utilization               75% utilization
```

Both methods process the same 1,500 tokens. Best-Fit Packing keeps all three documents intact without requiring any additional training sequences in this example.

The objective is to minimize the number of sequences while avoiding cuts that are not required by the sequence limit. This is a form of the bin-packing problem: document chunks are items, token counts are item sizes, and training sequences are bins of capacity $L$. [1, 2, 5]

## 4. The Packing Algorithm

Finding an optimal packing is NP-hard. The authors instead use Best-Fit Decreasing (BFD), an approximation algorithm.

First, documents longer than $L$ are split into chunks of at most $L$ tokens. All other documents remain intact. Next, the chunks are sorted from longest to shortest. Each chunk is placed into the existing sequence with the least remaining space that can still fit it. If none can fit the chunk, a new sequence is created.

```text
BEST_FIT_PACKING(documents, L):
    chunks = split documents into consecutive chunks of at most L tokens
    sort chunks by length in descending order
    sequences = []

    for chunk in chunks:
        candidates = sequences with remaining capacity >= length(chunk)

        if candidates is empty:
            chosen = new empty sequence with capacity L
            append chosen to sequences
        else:
            chosen = candidate with the smallest remaining capacity

        append chunk to chosen
        decrease chosen's remaining capacity by length(chunk)

    return sequences
```

For example, if three existing sequences have 2, 4 and 5 free positions, an incoming chunk of length 3 is placed into the sequence with 4 free positions. One position remains available afterward.

### Computational efficiency

Let $N$ be the number of document chunks.

| Implementation | Time complexity |
|---|---|
| BFD with efficient sorting and capacity lookup | $O(N\log N)$ |
| Amazon's optimized BFD | $O(N\log L)$ for fixed sequence capacity (plus capacity initialization) |

The paper uses integer-length buckets for sorting and a segment tree to find the smallest suitable remaining capacity efficiently. Since $L$ is much smaller than the number of documents in a large training corpus, this makes packing practical at scale. The pseudocode above illustrates the placement rule; a literal scan of every existing sequence would be slower than either optimized implementation. [1, §3.1 and Appendix B; 5]

## 5. Attention Masking

Packing multiple documents into one training sequence raises another issue: should tokens from unrelated documents be able to attend to each other?

In the paper's Best-Fit Packing setup, the authors retain causal masking and also block attention across document boundaries. The standard scaled dot-product attention calculation remains unchanged, except for the choice of mask $M$:

$$
\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}+M\right)V
$$

Here, $Q$, $K$ and $V$ are the query, key and value matrices, and $d_k$ is the key dimension. The mask is zero at allowed positions and negative infinity at blocked positions, so blocked positions receive zero attention weight after softmax.

For two documents, A and B, with three tokens each, the mask has the following pattern:

| Query / key | A1 | A2 | A3 | B1 | B2 | B3 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| A1 | 1 | 0 | 0 | 0 | 0 | 0 |
| A2 | 1 | 1 | 0 | 0 | 0 | 0 |
| A3 | 1 | 1 | 1 | 0 | 0 | 0 |
| B1 | 0 | 0 | 0 | 1 | 0 | 0 |
| B2 | 0 | 0 | 0 | 1 | 1 | 0 |
| B3 | 0 | 0 | 0 | 1 | 1 | 1 |

*1 = attention allowed; 0 = attention blocked. These are permissions, not the learned attention weights or numerical values of $M$.*

For instance, B2 can attend to B1 and itself, but not to B3 or any token from Document A. Documents can therefore share sequence capacity without being treated as one continuous passage. [1, Appendix C.1; 3, 4]

## 6. Experimental Results

The authors compare LLaMA-style models pretrained using concatenation and Best-Fit Packing. Their natural-language models have 13 billion parameters and were trained on 500 billion tokens; their programming-language models have 7 billion parameters and were trained on 300 billion tokens. The paper evaluates sequence lengths of 2,048 and 8,192 for text, and 2,048 for code. [1, Table 3]

### Downstream performance

The results below use a sequence length of 2,048 tokens.

| Evaluation | Concatenation | Best-Fit Packing | Relative change |
|---|---:|---:|---:|
| Reading comprehension (average score) ↑ | 46.71% | 48.92% | +4.7% |
| MemoTrap (context-following accuracy) ↑ | 35.58% | 41.56% | +16.8% |
| HumanEval (Pass@1) ↑ | 17.54% | 18.32% | +4.4% |
| MBPP (undefined-name error rate) ↓ | 9.52% | 3.97% | −58.3% |

*Source: [1], Tables 4, 5 and 9. Relative changes are calculated against the concatenation baseline; they are not percentage-point differences.*

Reading comprehension measures performance on questions about supplied passages. MemoTrap tests whether a model follows instructions that conflict with memorized patterns. HumanEval Pass@1 measures the probability that a single generated code solution passes the tests. The MBPP error rate measures the proportion of generated programs containing at least one undefined-name error.

The largest relative change shown is the reduction in undefined-name errors. This is evidence about a particular kind of code hallucination, not a 58.3% reduction in hallucinations across all tasks.

### Packing efficiency

The paper also measures the additional sequences produced by packing relative to concatenation:

| Dataset | Sequence length | Additional sequences |
|---|---:|---:|
| RefinedWeb | 2,048 | 0.0024% |
| RefinedWeb | 8,192 | 0.00063% |
| The Stack | 2,048 | 0.0028% |

*Source: [1], Table 2.*

The extra padding was negligible on these datasets. This is not a guarantee for every possible distribution of document lengths, nor a direct measurement of end-to-end GPU cost.

## 7. Applications and Limitations

Best-Fit Packing is particularly relevant when later information depends on earlier context, as in reading comprehension, question answering and code generation. It can be incorporated into an existing pretraining pipeline without redesigning the transformer.

The method has several limitations:

- Documents longer than the sequence limit still require splitting.
- Some combinations of document lengths require additional sequences and padding.
- BFD does not guarantee the optimal number of sequences.
- The gains are not uniform across tasks. For example, average commonsense and closed-book QA performance at 2,048 tokens improved from 64.38% to 64.84%, much less than the improvement on MemoTrap. [1, Table 7]

### Isolating the effect of packing

One concern with the main comparison is that the authors changed both the packing strategy and the attention mask. Their ablation study separates these two changes:

| Training method | Reading comprehension |
|---|---:|
| Concatenation | 46.71% |
| Concatenation + document masking | 47.92% |
| Best-Fit Packing + document masking | 48.92% |

*Source: [1], Table 10.*

Masking alone improves the average reading score by 1.21 percentage points. Switching to Best-Fit Packing with the same masking policy adds another 1.00 percentage point. This supports the argument that preserving document boundaries contributes to the improvement independently of masking in this experiment.

Our main takeaway is that the method is most compelling when a dataset contains many documents that fit together efficiently and the target tasks require contextual understanding. A useful follow-up would be to compare packing strategies under a fixed compute budget on corpora with substantially different document-length distributions.

## 8. Interactive Activity and Discussion

The interactive visualization will compare concatenation with Best-Fit Packing using identical document lengths and sequence limits. The planned HTML entry point is `index.html` in the repository root. Once added, it can be opened directly in a browser or published through GitHub Pages. The live URL is not yet supplied here.

### Using the visualization

1. Set the maximum sequence length and choose the document lengths.
2. Predict which method will use fewer sequences and which will preserve more context.
3. Run both methods and compare the resulting layouts, unnecessary splits, utilization and sequence counts.
4. Change the input lengths to find a case where preserving documents costs additional space.

Token utilization is the number of real tokens divided by the total available token positions:

$$
\mathrm{Utilization} = \frac{\text{document tokens}}{L\times\text{number of sequences}}\times100\%.
$$

An unnecessary split is a cut beyond the minimum required by the length limit. For a document of positive length $d$, that minimum is $\lceil d/L\rceil-1$. This distinction matters when comparing methods on documents longer than $L$.

### Discussion question

> If preserving complete documents requires more training sequences, would you prioritize document integrity or computational efficiency? Why?

Try three documents of length 5 with a sequence capacity of 8. The following example also serves as a fallback if the live activity is unavailable.

```text
Concatenation               Best-Fit Packing

[A A A A A B B B]           [A A A A A · · ·]
[B B C C C C C ·]           [B B B B B · · ·]
                            [C C C C C · · ·]
```

| Metric | Concatenation | Best-Fit Packing |
|---|---:|---:|
| Unnecessary splits | 1 | 0 |
| Training sequences | 2 | 3 |
| Utilization | 93.75% | 62.5% |

Unlike the example in Section 3, preserving documents here requires more training sequences. Consider whether the additional computation would be worthwhile for a corpus of code or long factual passages compared with a corpus of short, independent statements.

The visualization illustrates packing and context availability. It does not train an LLM or reproduce the paper's downstream accuracy measurements.

## References

**[1]** Ding, H., Wang, Z., Paolini, G., Kumar, V., Deoras, A., Roth, D., & Soatto, S. (2024). [Fewer Truncations Improve Language Modeling](https://proceedings.mlr.press/v235/ding24f.html). *Proceedings of the 41st International Conference on Machine Learning, Proceedings of Machine Learning Research, 235*, 11030–11048. ([Full text](https://arxiv.org/html/2404.10830))  
The primary paper introduces Best-Fit Packing and provides the theoretical analysis, algorithm and experimental results.

**[2]** Wang, Z., & Ding, H. (2024, July 22). [Improving LLM pretraining with better data organization](https://www.amazon.science/blog/improving-llm-pretraining-with-better-data-organization). *Amazon Science*.  
An accessible explanation of the truncation problem and the data structures used in the packing algorithm.

**[3]** Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). [Attention Is All You Need](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html). *Advances in Neural Information Processing Systems, 30*.  
Provides the transformer and scaled dot-product attention foundations needed to understand document masking.

**[4]** Krell, M. M., Kosec, M., Perez, S. P., & Fitzgibbon, A. (2021; revised 2022). [Efficient Sequence Packing without Cross-contamination: Accelerating Large Language Models without Impacting Performance](https://arxiv.org/abs/2107.02027). *arXiv:2107.02027*.  
Describes earlier sequence-packing methods for reducing padding while preventing attention between independent samples.

**[5]** Eilon, S., & Christofides, N. (1971). [The Loading Problem](https://doi.org/10.1287/mnsc.17.5.259). *Management Science, 17*(5), 259–268.  
Provides the bin-packing optimization background for the heuristic adapted by Amazon.
