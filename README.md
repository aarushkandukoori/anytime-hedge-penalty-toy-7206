# Anytime penalty of Hedge learners under a tie then reveal adversary

A standard library toy that computes how far one deterministic adversary pushes the regret of horizon free Hedge learners above sqrt(t ln n / 2), for any number of experts.

Inspired by Cai et al., Prediction with Expert Advice: Anytime Regret with Many Experts Matches the Fixed-Time Constant (arXiv:2609.27206). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/anytime-hedge-penalty-toy-7206/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Fixed rate: worst regret ratio at t = H/20 | 2.3022 |
| Fixed rate: worst regret ratio at t = H | 0.9889 |
| Fixed rate: worst regret ratio at t = 20H | 2.3415 |
| Decreasing rate (c = 2): lowest ratio over t | 1.2261 |
| Decreasing rate (c = 2): highest ratio over t | 1.4034 |
| Best c on the grid for n = 10^6 | 2.0 |
| Worst ratio at best c, n = 10^2 | 1.3971 |
| Worst ratio at best c, n = 10^6 | 1.3908 |
| Worst ratio at best c, n = 10^18 | 1.3775 |
| Standard bound sqrt(2)(1/c + c/4), smallest on c grid | 1.4142 |
| All toy regrets below standard Hedge bounds (yes/no) | yes |
| Max gap, grouped vs brute force run (64 experts) | 1.07e-14 |

- In this toy run, a Hedge learner with a fixed rate tuned to H=5000 and n=10^6 had a worst regret ratio of 0.989 at t=H, but the ratio rose to 2.302 at t=H/20 and 2.341 at t=20H.
- The decreasing rate with c=2 at n=10^6 stayed in a narrower band, with ratios from 1.226 to 1.403 over t in [250, 100000].
- When c was swept, the best c on the grid was 2.00 for n=10^2, 10^6 and 10^18, with worst ratios of 1.397, 1.391 and 1.378, all below the standard bound's smallest grid value of 1.414.
- All toy regrets stayed below the standard Hedge bounds, and the grouped simulation matched a brute force run on 64 explicitly labelled experts with a max gap of 1.07e-14.

## Limits

- This is a toy illustration on synthetic data from one deterministic adversary. It does not use the paper's data and does not test the paper's method.
- The values are lower bounds on the worst case for two learner families only (a fixed rate and a decreasing rate), and c was checked only on a finite grid.
- A stronger adversary could push the regret higher, so these numbers do not show how large the true worst case is.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
