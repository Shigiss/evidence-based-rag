# Evidence-based RAG

**Can a search result support the whole question?** This small extractive system ranks seven fictional policies, checks the evidence and returns an exact quote with a line citation. It asks for review when a detail is missing or several policies fit.

[Explore the XFiction search demo](https://xfiction-lab.shigis.chatgpt.site/#search) · [Read the policies](policies.jsonl) · [Inspect the tests](tests/test_evidence.py)

The website is a separate simulation with precomputed similarities. This repository computes its own rankings locally.

![Flow · Rank policy text, check coverage, quote or request review](media/flow.svg)

## Run locally

From the repository root with Python 3.11 or newer, run the following commands. The default path uses only the standard library and runs offline.

```sh
python demo.py
python demo.py --explain "Who can authorize a damaged equipment return?"
python -m unittest discover -s tests -v
```

```text
Who can authorize a damaged equipment return?
  OPS-02 5.367  OPS-01 3.627  QUO-01 0.000
  [OPS-02 | policies.jsonl#L5] "Only the shift lead may approve a damaged equipment return."
```

## A failure you can reproduce

Ask about repair photos, then add a jurisdiction absent from the source. BM25 ignores the unseen word and returns exactly the same scores for both questions. A system that always quoted the top result would imply a country-specific rule.

| Question | Top BM25 hit | Decision |
| --- | --- | --- |
| How long do we keep repair photos? | RET-01 · 3.106 | Quote the [30-day policy](policies.jsonl#L1) |
| How long do we keep repair photos in Germany? | RET-01 · 3.106 | Request review because Germany is absent |
| How long do we keep photos? | RET-01 · 1.960 | Request review because delivery and repair policies both match |

The [regression test](tests/test_evidence.py) checks that the first two rankings agree and that the second response withholds the duration.

**A line break changed the answer.** Splitting “how long” across lines used to bypass the duration check. The check now tolerates whitespace both in the question and between a number and its unit. The quoted passage still preserves the original line breaks. Run both cases with `python -m unittest discover -s tests -k wrapped -v`.

See [XFiction Agent Lab](https://github.com/Shigiss/xfiction-agent-lab) for a related example where a policy citation accompanies each rental decision.

## How an answer earns its citation

```mermaid
flowchart LR
    P[Policy rows with IDs and line numbers] --> R[BM25 or local MiniLM]
    Q[Question] --> R
    Q --> C[Check term coverage across every row]
    P --> C
    R --> D{Unique match agrees with top hit?}
    C --> D
    D -->|Yes| E{Asked-for role or duration present?}
    D -->|No| X[Request review]
    E -->|No| X
    E -->|Yes| A[Quote original row and cite source]
```

1. The loader rejects empty records and duplicate IDs, retaining the line number of every policy.
2. The ranker scores each row. A separate check expands a small set of aliases such as *authorize* and *approve* and requires all remaining question terms in one passage.
3. Every row participates in the ambiguity check, even those outside the three displayed results. A tie, nonpositive score or disagreement between ranking and coverage triggers review.
4. For “who” and “how long” questions, the system also checks for a known role or a duration in days or years. The renderer copies the source sentence verbatim.

## Optional MiniLM retrieval

Install the extra dependency in a virtual environment and supply a trusted local snapshot of `sentence-transformers/all-MiniLM-L6-v2`. Installing dependencies can require internet access. This CLI does not download model weights.

```sh
python -m pip install -r requirements-minilm.txt
python demo.py --model-dir "/path/to/all-MiniLM-L6-v2" --explain
```

MiniLM encodes the passages once on CPU and ranks them by cosine similarity to the question. The evidence checks stay the same. In a local run, the ambiguous photo question ranked delivery first (0.662) and repair second (0.508). The system still requested clarification. BM25 scores and cosine similarities use different scales.

## Boundaries

The output is an extractive answer. There is no generative language model or live policy service. Term coverage cannot resolve negation, effective dates or regional precedence, and unfamiliar paraphrases can trigger unnecessary reviews. The full scan favors inspectability on a tiny corpus. Accuracy on real policies remains unmeasured.

[Share image](media/social-preview.png) · [XFiction Agent Lab](https://shigiss.github.io/xfiction-agent-lab/) · [Sigitas Pečiukaitis](https://github.com/Shigiss)
