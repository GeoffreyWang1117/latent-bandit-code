# Supplementary Code and Data — ProbML 2026 Submission #18

**Paper**: Bayesian Belief Compression for Sequential Model Selection

This anonymous repository accompanies the ProbML 2026 submission. It contains
the LaTeX source of the paper, all experiment scripts referenced in the main
text and appendix, processed benchmark subsets used for evaluation, and the raw
result logs behind the reported tables and figures.

## Contents

```
.
├── ProbML_submission/        # Paper source
│   ├── main.tex              # Main text (main.pdf is the compiled version)
│   ├── references.bib
│   ├── math_commands.tex
│   ├── probml.sty
│   └── figures/              # All figures as rendered in main.pdf
├── experiments/              # All experiment scripts
│   ├── synthetic_hmm_env.py          # §6.1 synthetic HMM environment
│   ├── run_theory_verification.py    # App. D.1 theory validation (d=256)
│   ├── real_llm_experiments.py       # §6.2 real-LLM routing (MT-Bench etc.)
│   ├── run_real_dataset_batch.py     # Batch driver for §6.2
│   ├── run_full_real_experiments.py  # Full-scale runs (App. E)
│   ├── ollama_cloud_experiments.py   # Ollama-hosted model backend
│   ├── opensource_llm_experiments.py # Open-source LLM backend
│   ├── plot_theory_results.py        # Generates Fig. 3 and theory-ablation plots
│   └── results/                      # Raw JSON/CSV logs per experiment
└── data/                     # Processed benchmark subsets
    ├── mt_bench/questions.jsonl
    └── hh_rlhf/helpful-base_test.jsonl
```

## Reproducing the main results

### Environment

```bash
conda create -n probml-anon python=3.11 -y
conda activate probml-anon
pip install numpy scipy scikit-learn matplotlib pandas hmmlearn tqdm
# Optional (for real-LLM routing):
pip install openai anthropic requests
```

### Synthetic experiments (Fig. 3, Table 1 — §6.1)

```bash
python experiments/synthetic_hmm_env.py --seeds 20 --T 2000
python experiments/plot_theory_results.py
```

### Theory validation (App. D.1, d=256)

```bash
python experiments/run_theory_verification.py --d 256 --T 5000 --seeds 10
```

### Real-LLM routing (§6.2, Table 2)

Requires API keys for the model providers. Set `OPENAI_API_KEY` and
`ANTHROPIC_API_KEY` in the environment, then:

```bash
python experiments/run_full_real_experiments.py \
    --dataset mt_bench \
    --budget_ratio 0.5 \
    --seeds 5
```

Pre-computed result logs for the exact runs reported in the paper are in
`experiments/results/` (regret trajectories, calibration error, per-query
model selections).

## Notes on datasets

* **MT-Bench**: a 80-question subset released under Apache 2.0 by LMSYS is
  included in `data/mt_bench/questions.jsonl`.
* **HH-RLHF**: the Helpful-Base test split released under MIT by Anthropic is
  included in `data/hh_rlhf/helpful-base_test.jsonl`.
* **HumanEval** (Table 2): loaded directly from the `openai/human-eval` package
  at run time; not redistributed here.

No proprietary datasets are included. All benchmarks are publicly available.

## Correspondence with paper sections

| Paper section          | Script / file                                   |
|------------------------|-------------------------------------------------|
| §3 EM for the HMM      | `experiments/synthetic_hmm_env.py` (class `HMMRouter`) |
| §4 Thompson Sampling   | `experiments/synthetic_hmm_env.py` (class `TSAgent`)   |
| §5 Theory              | `experiments/run_theory_verification.py`        |
| §6.1 Synthetic         | `experiments/synthetic_hmm_env.py`              |
| §6.2 Real LLM          | `experiments/real_llm_experiments.py`           |
| App. C.2 Calibration   | `experiments/run_full_real_experiments.py`      |
| App. D.1 Ablations     | `experiments/run_theory_verification.py`        |
| App. E Scaled real-API | `experiments/run_full_real_experiments.py`      |

## License

Code is released for review purposes under the MIT License. Datasets retain
their original licenses (see above).
