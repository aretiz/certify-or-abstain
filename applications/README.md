# Application artifacts

The three subdirectories correspond to the application tables in the paper.
They contain compact released results and the scripts needed to regenerate them
from public data or public model checkpoints. Large model weights, public raw
datasets, fitted-model caches, and full language-model transcripts are not
embedded in the supplementary ZIP.

Run `python verify_application_summaries.py` from this directory to check that
all compact tables reproduce the reported totals and decisions. Use
`validate_count_cases.py` with `moment_order_upper_bound.py` for additional
count-level bounded-independence audits.
