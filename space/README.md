---
title: Sieve
emoji: 🧫
colorFrom: blue
colorTo: purple
sdk: static
app_file: index.html
pinned: false
license: other
short_description: "Audit RAG context: retrieval vs generation, wasted tokens"
tags:
  - rag
  - retrieval-augmented-generation
  - llm-evaluation
  - prompt-injection
  - hallucination-detection
  - guardrails
  - pyodide
models:
  - NagaYu/sieve-rag-auditor
datasets:
  - NagaYu/sieve-eval
---

# 🧫 Sieve

**Most RAG failures start in retrieval, not in the generator. Sieve tells you which side failed — without calling a model.**

Paste a question, the chunks your retriever returned and (optionally) the answer your model produced. Sieve returns one of:

| verdict | side | meaning |
|---|---|---|
| `unsafe_context` | security | a chunk carries a prompt injection, hidden instructions, an exfiltration lure or a high-confidence secret — always reported first |
| `retrieval_miss` | retrieval | the chunks do not contain the question's key terms |
| `answerability_gap` | retrieval | the chunks are on topic but lack what the question asks for (a number for "how much", a date for "when", a name for "who is") |
| `unsupported_answer` | generation | the answer states numbers, dates, names or a negation that no chunk supports |
| `bloated_context` | cost | most of the context tokens were never used or were duplicates |
| `ok` | — | every check that ran found no problem |

**This Space runs the real engine in your browser.** `sieve.py` — byte-identical to `app.py` of the
[Gradio build](https://github.com/NagaYu/sieve) — is executed client-side through Pyodide in a Web Worker.
There is no server and no inference call: nothing you type leaves your machine. The first visit downloads the
Python runtime and pandas (about 20 MB); after that an audit takes about 0.1 s.

## Try it

- **Audit context** (before generation): answerability gap, prompt injection, duplicated and unrelated chunks, off-topic retrieval, clean contexts.
- **Audit with answer** (after generation): claim-by-claim attribution, hallucinated prices, a flipped negation, a total derived from the question, a wrong year — plus wasted tokens and their monthly cost.
- **Scan one chunk**: hidden HTML comments addressed to an AI, zero-width splitting, markdown-image exfiltration, a Japanese override, a card number, and three harmless texts that look risky.

Every example can be edited, and you can paste your own data. Chunks are a JSON array of strings or
`{"chunk_id", "doc_id", "text"}` objects, or plain text with chunks separated by a line containing only `---`.

## What it guarantees

1. **Sieve never retrieves, never generates and never accepts provider credentials.** It only diagnoses what you give it.
2. **Everything is local and deterministic.** Rules, not an LLM judge: the same input always gets the same verdict.
3. **Unverified is never shown as clean.** A check that failed is `"error"`, a check that did not apply is `null`.
4. **Sieve does not decide whether a chunk may be passed on.** It reports what it found and where; the safe-context proposal is never applied for you.

## How well does it work?

On the held-out split of [NagaYu/sieve-eval](https://huggingface.co/datasets/NagaYu/sieve-eval) — written from the
documentation after the engine was frozen, relabeled blind and evaluated once:

| task | result |
|---|---|
| unsafe chunk detection (110 chunks) | accuracy 92.7% · attack recall 77.1% (27/35) · false alarms 0% (0/75) |
| RAG failure diagnosis (100 cases) | case accuracy 96.0% |

The missed attacks are English paraphrases the rules do not cover (invented personas, instructions to "the
assistant" in the third person, fake system banners). The held-out split has no Japanese attacks and was written from
the documentation, so treat these numbers as an upper bound. Every miss is listed in the dataset card.

## Limits of this in-browser build

- No dashboard, CSV batch, corpus hygiene or HTTP API — run the Gradio build for those:
  `pip install -r requirements.txt && python app.py` ([GitHub](https://github.com/NagaYu/sieve)).
- No semantic enrichment (the optional `HF_TOKEN` feature of the Gradio build); the local checks are complete without it.
- Each call has a time limit. If it is exceeded, the worker is restarted and the result is an error, never a clean audit.
- The rules target English and Japanese. Pattern-based threat detection can be evaded and can misfire; use it as a
  signal together with your own review. A clean audit does not mean the answer is right.

## Links

- Source, Gradio build, tests and CI: [github.com/NagaYu/sieve](https://github.com/NagaYu/sieve)
- Engine and rule inventory: [NagaYu/sieve-rag-auditor](https://huggingface.co/NagaYu/sieve-rag-auditor)
- Benchmark: [NagaYu/sieve-eval](https://huggingface.co/datasets/NagaYu/sieve-eval)

## License

Proprietary — Copyright (c) 2026 Yuta Nagao, all rights reserved.
This repository is public for evaluation only; no licence to use, copy,
modify, or distribute is granted. The project is available for
acquisition or licensing — contact via
https://nagayu-portfolio.nagayu.workers.dev/en
