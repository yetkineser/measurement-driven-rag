# Measurement-Driven RAG

Companion code, tests, and lightweight reproducible benchmarks for the **Measurement-Driven RAG** (*Ölçerek RAG Kurmak*) engineering series.

- **Part 1:** *Building a Local RAG Retrieval Layer: What I Measured, Kept, and Dropped* — [EN](https://yetkineser.com/en/writing/measurement-driven-rag-part-1/) · [TR](https://yetkineser.com/tr/writing/olcerek-rag-kurmak-bolum-1/) · Git tag: `part1-v1.0`
- **Next in the series (Part 2):** Two-layer confidence gating (language-calibrated abstention + false-premise verification).

---

## Quick Reproduction Map (No 5 GB Model Downloads Required)

Install once inside a virtual environment (`numpy` only, Python 3.10+; RSS benchmark uses Linux `VmHWM` / macOS `ru_maxrss`):

```bash
python3 -m pip install -e .
./scripts/check.sh
```

| Part 1 Claim | Data Type | Command | What It Verifies Locally |
|---|---|---|---|
| **RRF breaks out-of-scope AUROC (`0.976 → 0.797`)** | **Logged dev scores** (`n=81`) | `python3 benchmarks/part1/reproduce_rrf_auroc.py` | Recomputes exact tie-aware AUROC (`1494/1530 = 0.9765`, 3dp `0.976` dense vs. `0.7974` RRF, `0.7471` BM25; strict `n_ood=29` / `80` total queries: `0.9784 → 0.7911`), concept-clustered bootstrap 95% CIs (`B=10,000` over `38` answerable + `30` OOD clusters), and `1/61 + 1/62 = 0.03252`. |
| **Blocked `float16` mmap scan (`block=32768 → 4096`) cuts peak RAM with identical top-10** | **Synthetic vectors** (`32,209 × 1,024`) + **logged summary** | `python3 benchmarks/part1/bench_mmap_blocks.py` | Builds a temporary synthetic L2-normalized `float16` memmap (`62.91 MiB`) matching corpus shape, runs `block=32768` vs. `block=4096` in isolated subprocesses, and asserts identical top-10 outputs across all 40/40 queries plus lower peak RSS at full scale (exhaustive inner product over stored `float16` rows, not ANN). Logged Part 1 corpus run (`219.45 → 109.59 MiB`, `5.58 → 3.74 ms`) is in `results/part1/part1_retrieval_summary.json`. |
| **Structure-aware chunking preserves pipe tables & headers** | **Synthetic report** (`256/32` demo) | `python3 benchmarks/part1/demo_chunking_tables.py` | Runs `FixedWindowChunker` vs. simplified `StructureAwareChunker` (pipe-delimited `\| col \|` Markdown tables + fenced code) on a compact synthetic report to illustrate the mechanism; does not re-run the 658-doc `23.8% → 3.4%` corpus measurement. |
| **4 vCPU `int8 ONNX` reranker latency, RAM & licenses** | **Logged benchmark** (`20 chunks × 256 tokens`) | `cat results/part1/hetzner_4vcpu_rerankers.json` | Full `p50`/`p95`, peak RSS, ONNX model size, workload spec (`20` candidates × `256` tokens, `int8`), and license table for `bge-reranker-v2-m3`, `gte-multilingual-reranker-base`, and `jina-reranker-v2-base-multilingual`. |

---

## Core Finding: Ranking Quality vs. Out-of-Scope Separation

![RRF can score an out-of-scope query higher than an answerable one](assets/fig3_rrf_paradox_EN.png)

> **Design rule:** Keep the ranking job and the confidence decision separate. Hybrid RRF improved known `Recall@10` (`0.741 → 0.807`), but discarding raw similarity magnitudes dropped out-of-scope `AUROC` from `0.976` (`1494/1530 = 0.9765`) to `0.797` (`0.7974`).

![Lean Local RAG Architecture](assets/fig1_architecture_EN.png)

---

## Repository Layout

```text
src/measurement_driven_rag/
  chunker.py      # FixedWindowChunker vs. simplified StructureAwareChunker + header-loss proxy
  mmap_scan.py    # Blocked float16 memmap exhaustive inner-product scan (block=4096)
  rrf_auroc.py    # Tie-aware AUROC, concept-clustered & stratified bootstrap CI, RRF (k=60)
benchmarks/part1/
  reproduce_rrf_auroc.py
  bench_mmap_blocks.py
  demo_chunking_tables.py
results/part1/
  dev_81_scores.json              # De-identified dev-set top-1 scores (q001..q081, 68 clusters)
  hetzner_4vcpu_rerankers.json    # Logged 4 vCPU x86 int8 ONNX reranker benchmark (20 x 256 tok)
  part1_retrieval_summary.json    # 6-arm retrieval + logged mmap block benchmark summary
tests/
  test_chunker.py
  test_mmap_scan.py
  test_rrf_auroc.py               # CI asserts 0.9765 (0.976) / 0.7974 / 0.7471 parity
scripts/check.sh                  # Tests + benchmarks + fail-closed tracked-file hygiene scan
```

---

## Transparency & Scope Note

- `results/part1/dev_81_scores.json` exports de-identified development-set top-1 scores (`label`, `strict_ood`, `lang`, `concept_group`, `bm25_top1`, `dense_top1`, `rrf_top1`; query texts, document IDs, internal identifiers, and concept names are stripped; rows and anonymous cluster labels are randomly shuffled). Raw top-1 scores are preserved unchanged so point AUROC reproduces exact (`1494/1530 = 0.9765`, 3dp `0.976`), and concept-clustered bootstrap CIs (`B=10,000`) reproduce with the same methodology within expected Monte Carlo resampling variance (original report CIs: dense `[0.9283, 1.0000]`, RRF `[0.6827, 0.8961]`). This verifies the statistical calculations without re-running embedding or index construction over the 658-document corpus.
- No copyrighted books, private files, query texts, or sealed test-set records are included in this repository.
- Licensed under the [MIT License](LICENSE).
