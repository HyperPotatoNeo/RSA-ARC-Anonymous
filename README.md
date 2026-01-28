# RSA with ARC-AGI

Run ARC-AGI tasks against multiple model adapters (OpenAI, Anthropic, Gemini, Fireworks, Grok, OpenRouter, X.AI, custom etc.) with built-in rate limiting, retries, and scoring. We currently recommend `gemini-3-flash-preview` which achieves strong performance at low cost, and was used for our evals.

## Quickstart
1) Install (installs all adapters + SDKs):
```bash
pip install .
```

2) Download the ARC-AGI dataset:
* ARC-AGI-1 (2019): `git clone https://github.com/fchollet/ARC-AGI.git data/arc-agi`
* ARC-AGI-2 (2025): `git clone https://github.com/arcprize/ARC-AGI-2.git data/arc-agi`

3) RSA run on ARC-AGI-2 with `gemini-3-flash-preview`, aggregation size `K=4`, population size `N=16`, sequential steps `T=10`:
```bash
python cli/rsa_eval.py \
  --config "gemini-3-flash-preview-thinking-high" \
  --data_dir data/arc-agi/data/evaluation \
  --save_submission_dir submissions/arc_rsa \
  --k 4 \
  --population 16 \
  --loops 10
```

4) Score the outputs generated from the final RSA step from submission_dir:
```bash
python src/arc_agi_benchmarking/scoring/scoring.py \
  --task_dir data/arc-agi/data/evaluation \
  --submission_dir submissions/arc_rsa/loop_9 \
  --results_dir results/arc_results
```
