"""Toy illustration on synthetic data: Hedge learners against a tie then
reveal adversary.

Inspired by Cai et al., Prediction with Expert Advice: Anytime Regret with
Many Experts Matches the Fixed-Time Constant (arXiv:2609.27206). The
adversary, the learning rate schedules and every number here are this toy's
own choices. Python standard library only.

Setting. There are n experts and losses are 0 or 1. Hedge plays
p_s(i) proportional to exp(-eta_s * L_{s-1}(i)), where L is cumulative loss.
The adversary is deterministic and knows the evaluation time t (the learner
does not).

  Phase A, rounds 1..m (m even). The experts are split into two equal
  halves. Odd rounds put loss 1 on half A, even rounds on half B. After every
  even round all n experts are tied. On each even round the adversary hits
  the half that Hedge currently favours, which costs the learner about eta/8
  per round compared with the best expert.

  Phase B, rounds m+1..t (k = t - m rounds). One expert gets loss 0 and all
  others get loss 1. Hedge needs about ln(n)/eta rounds to move its weight,
  and it pays for every one of them.

Experts inside a group stay tied, so the code tracks groups only. That makes
n = 10**18 as cheap as n = 100. run_demo.py checks this shortcut against a
brute force simulation with explicit experts.
"""
import math

CUT = 25.0  # phase B terms below exp(-25) are dropped (they are negligible)


def sigmoid(z):
    """Numerically stable logistic function 1 / (1 + exp(-z))."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def fixed_rate(eta):
    """Learning rate schedule that uses the same eta at every round."""
    return lambda s: eta


def decreasing_rate(c, log_n):
    """Learning rate schedule c * sqrt(ln n / s) at round s."""
    return lambda s: c * math.sqrt(log_n / s)


def phase_a_regret(rate, t_max):
    """out[m] is the learner's regret after m rounds of phase A (m even).

    Odd round: the halves are tied, the learner pays 1/2.
    Even round: half B leads by one unit of loss, Hedge puts weight
    sigmoid(eta_s) on it and the adversary hits it.
    Over each pair of rounds every expert pays 1 and the learner pays
    1/2 + sigmoid(eta_s), so the regret grows by sigmoid(eta_s) - 1/2.
    """
    out = [0.0] * (t_max + 1)
    acc = 0.0
    for s in range(1, t_max + 1):
        if s % 2 == 0:
            acc += sigmoid(rate(s)) - 0.5
        out[s] = acc
    return out


def phase_b_regret(rate, log_n1, m, k):
    """Learner loss during k reveal rounds that start after round m.

    The revealed expert pays 0 in phase B, so this is also the regret added.
    At reveal round j the other n - 1 experts trail it by j - 1 units, so
    Hedge keeps weight sigmoid(ln(n - 1) - eta * (j - 1)) on them.
    log_n1 is ln(n - 1). The terms only shrink as j grows, so the loop stops
    once they are below exp(-CUT).
    """
    total = 0.0
    for j in range(1, k + 1):
        z = log_n1 - rate(m + j) * (j - 1)
        if z < -CUT:
            break
        total += sigmoid(z)
    return total


def reveal_lengths(t, k_max):
    """Even reveal lengths the adversary tries: 0 plus a fine geometric grid."""
    ks = {0}
    k = 2.0
    while k <= k_max:
        ks.add(2 * int(k // 2))
        k *= 2 ** 0.25
    ks.add(2 * (int(k_max) // 2))
    return sorted(x for x in ks if x <= t)


def worst_ratio(rate, n, t, phase_a):
    """Largest regret at time t over the adversary's reveal lengths, divided
    by the fixed-time scale sqrt(t ln n / 2).

    t must be even and phase_a must come from phase_a_regret with t_max >= t.
    Reveal lengths beyond k_max only add terms below exp(-CUT) while giving up
    phase A gains, so the search stops there.
    """
    log_n, log_n1 = math.log(n), math.log(n - 1)
    k_max = min(t, int((log_n1 + CUT) / rate(t)) + 2)
    best = 0.0
    for k in reveal_lengths(t, k_max):
        regret = phase_a[t - k] + phase_b_regret(rate, log_n1, t - k, k)
        best = max(best, regret)
    return best / math.sqrt(t * log_n / 2.0)


def fixed_bound_ratio(t, horizon):
    """Standard Hedge bound ln n / eta + eta t / 8, with eta tuned to the
    horizon (eta = sqrt(8 ln n / horizon)), divided by sqrt(t ln n / 2).
    It works out to (sqrt(horizon / t) + sqrt(t / horizon)) / 2."""
    return 0.5 * (math.sqrt(horizon / t) + math.sqrt(t / horizon))


def decreasing_bound_ratio(c):
    """Standard bound ln n / eta_t + (1/8) sum_s eta_s for nonincreasing
    rates. With eta_s = c sqrt(ln n / s) it is at most sqrt(t ln n) times
    (1/c + c/4). Divided by sqrt(t ln n / 2) this gives sqrt(2)(1/c + c/4)."""
    return math.sqrt(2.0) * (1.0 / c + c / 4.0)
