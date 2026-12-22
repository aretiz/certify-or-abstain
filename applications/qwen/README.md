# Qwen2.5-32B-Instruct / GSM8K study

This directory contains the generation and scoring scripts plus the compact
failure-count histogram needed to verify every aggregate statement reported in
the paper. Model weights are not included; use the public
`Qwen/Qwen2.5-32B-Instruct` checkpoint. The GSM8K dataset is likewise public
and is downloaded by `prepare_gsm8k_prompts.py`.

The original 9,000-row generation file is not duplicated in the anonymous
artifact because it contains full model outputs. Its SHA-256 digest is recorded
in `summary.json`. The released histogram is sufficient to recover the number
of prompts, total generations, failures, failure rate, within-prompt pairwise
correlation, design effect, and all count-level audit decisions. It is not a
substitute for the raw generations when studying answer text.

Typical regeneration sequence:

```bash
python prepare_gsm8k_prompts.py --split test --start 20 --prompts 180 \
  --seed 20260920 --out prompts.csv
python generate_responses.py --prompts prompts.csv --out generations.csv \
  --backend hf --model Qwen/Qwen2.5-32B-Instruct --replicates 50 \
  --temperature 0.7 --seed 20260920 --scorer numeric
python prepare_prompt_counts.py --generations generations.csv --m 50 \
  --out cluster_counts.csv

python ../validate_count_cases.py --cases count_case.csv --orders 2 4 \
  --p-lower 0.025 --p-upper 0.075 --alpha 0.01 \
  --output-dir count_order_audit
```

The 180 locked prompts are shuffled-subset positions 20--199; positions 0--19
were used in the pilot and are excluded. The exact checkpoint repository commit
was not pinned in the original run. Accordingly, the paper treats this study as
an empirical design audit, not as an exactly replayable model benchmark.
