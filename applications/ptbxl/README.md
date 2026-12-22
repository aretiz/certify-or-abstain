# PTB-XL referral audit

`run_referral_audit.py` downloads no private data and expects the public PTB-XL
1.0.3 files. It fits on folds 1--8, fixes the referral threshold on fold 9,
and evaluates one ECG per patient on fold 10. Run it as follows:

```bash
python run_referral_audit.py \
  --data-root /path/to/ptb-xl/1.0.3 \
  --output-dir results --windows 10 --jobs 4 --seed 20260922

python ../validate_count_cases.py \
  --cases results/window_position_cases.csv --orders 2 4 \
  --p-lower 0.025 --p-upper 0.075 --alpha 0.01 \
  --output-dir results/window_position_order_audit
```

The compact `position_results.csv` records all paper-facing counts and robust
bounds. Public ECG waveforms and fitted-model binaries are intentionally not
embedded in the supplementary archive.
