# Sidekick Evaluation Report

- Episodes traced: **4**
- Human-labeled: **4**
- Human success rate: **0.5**
- Judge success rate (labeled): **0.75**
- Judge success rate (all): **0.75**
- Cohen's κ (judge vs human): **-0.5**
- Confusion matrix: `{'tp': 1, 'tn': 0, 'fp': 2, 'fn': 1}`
- Median worker steps: **2**
- Median tool calls: **1**
- Recovery rate (tool_error → human pass): **0.0** (n=1)
- Tool-selection correctness (labeled): **0.75**
- Termination correctness (labeled): **0.5**
- Termination breakdown: `{'success': 3, 'needs_user': 1}`
- Temp=0.7 run-mean stdev: **0.7071067811865476** (run means=[1.0, 0.0])

## Limitations

- Web flakiness affects browsing tasks; recovery is scored, not discarded as noise.
- κ requires human labels; until `results/human_labels.csv` is filled, κ is null.
- Tool-selection correctness is human-labeled on a subset (automated precision cut from scope).
