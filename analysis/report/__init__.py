"""The report's tables and figures.

analysis/make_report.py is the one command. The modules here format numbers that other code
computes; they do not recompute a registered quantity:
- b1: scripts/prior_summary.py's output JSON (H2, H3, H4's slot, Holm, the named contrasts, the
  rule 1.4 sensitivity analysis, the primary outcomes per pair, the family term, O2, the
  single-twin sign reading, registered_complete) and the --seed-rule and --power outputs;
- b2: scripts/b2_summary.py's output JSON (H4's per-pair split, deadline record, the costs
  c_stat, c_gate and c_comp);
- b2b4: B3's P10 check and B4's learning-rate pick;
- b0: analysis/fig_b0.py's figures and readings (stage a status, P23 to P25);
- collapse: the collapse figures and tables across blocks;
- s2: Study 2's tables, written as s2_*;
- tables: the CSV and LaTeX (booktabs) writer, the figure style, and the output record.
"""
