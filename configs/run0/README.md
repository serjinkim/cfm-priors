# configs/run0: the K = 1 reference cell

`k1_strong_L8.json` is the K = 1 reference cell. Every later block takes its model and training
settings:

- the strong-confounding family alone (α = 1);
- GPT-2 with 8 layers, width 128, 4 heads;
- constant Adam learning rate 1e-3, batch 64, online tasks;
- the curriculum: 10 points, +2 every 2,000 steps, reaching 101 points (100 context pairs
  plus the readout's query position) at step 92,000.

It ran three seeds (0, 1, 2) for 200,000 steps and is scored at step 110,000; the step budget
S = 109,375 of the later blocks was chosen on `conf_s00.5_strong`. At step 110,000 its risk on
`conf_s00.1_strong` is 1.0484 times the Bayes risk. The diagnosis file used by the paper is in
`results/run0/run0_k1_strong_L8/`. To rerun it:

    python scripts/train.py --config configs/run0/k1_strong_L8.json --seed 0
