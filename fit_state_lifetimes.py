#!/usr/bin/env python3
"""
fit_state_lifetimes.py

Open/closed state lifetime analysis for nanopore wetting-dewetting
trajectories.

Workflow:
  1. Classify each frame as open/closed with a Schmitt trigger
     (upper/lower thresholds on normalized pore water density).
  2. Extract state lifetimes, flagging left-censored (first) and
     right-censored (last, unfinished) events.
  3. Fit lifetime distributions by maximum likelihood with right
     censoring: single-exponential, lognormal, biexponential.
  4. Compare models by AIC/AICc/BIC; optionally assess selection
     stability by nonparametric bootstrap.
  5. Output event tables, fit tables, Kaplan-Meier curves and figures.

"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from scipy.stats import lognorm

MODELS = ["exponential", "lognormal", "biexponential"]


# ----------------------------------------------------------------------
# State extraction (Schmitt trigger)
# ----------------------------------------------------------------------

def extract_events(density, dt, open_th, close_th):
    """Return list of state events and per-frame state labels.

    density > open_th  -> open
    density < close_th -> closed
    otherwise          -> previous state retained (hysteresis)
    """
    if open_th <= close_th:
        raise ValueError("open_th must be greater than close_th")

    n = len(density)
    frame_state = np.array(["intermediate"] * n, dtype=object)
    events = []
    state, start, first = None, None, True

    for i, v in enumerate(density):
        if state is None:
            if v > open_th:
                state, start, first = "open", i, True
            elif v < close_th:
                state, start, first = "closed", i, True
            else:
                continue

        if state == "open":
            frame_state[i] = "open"
            if v < close_th:
                events.append(dict(
                    state="open", start_frame=start, end_frame=i,
                    duration_ps=(i - start) * dt, event_observed=True,
                    left_censored=(first and start == 0), right_censored=False))
                state, start, first = "closed", i, False
                frame_state[i] = "closed"
        elif state == "closed":
            frame_state[i] = "closed"
            if v > open_th:
                events.append(dict(
                    state="closed", start_frame=start, end_frame=i,
                    duration_ps=(i - start) * dt, event_observed=True,
                    left_censored=(first and start == 0), right_censored=False))
                state, start, first = "open", i, False
                frame_state[i] = "open"

    if state is not None:  # unfinished final interval -> right-censored
        events.append(dict(
            state=state, start_frame=start, end_frame=n,
            duration_ps=(n - start) * dt, event_observed=False,
            left_censored=(first and start == 0), right_censored=True))

    return events, frame_state


def select_lifetimes(events, state, drop_left_censored=True):
    """Return (durations, observed) for one state.

    observed = 1 for complete events, 0 for right-censored.
    Left-censored first events are excluded by default because their
    true start time precedes the simulation.
    """
    sel = [e for e in events if e["state"] == state
           and not (drop_left_censored and e["left_censored"])]
    dur = np.array([e["duration_ps"] for e in sel], float)
    obs = np.array([int(e["event_observed"]) for e in sel], int)
    return dur, obs


# ----------------------------------------------------------------------
# Kaplan-Meier estimator
# ----------------------------------------------------------------------

def kaplan_meier(dur, obs):
    order = np.argsort(dur)
    dur, obs = dur[order], obs[order]
    t_out, s_out, surv, at_risk = [0.0], [1.0], 1.0, len(dur)
    for t in np.unique(dur):
        m = dur == t
        d, c = np.sum(obs[m] == 1), np.sum(obs[m] == 0)
        if d > 0:
            surv *= 1.0 - d / at_risk
            t_out.append(t)
            s_out.append(surv)
        at_risk -= d + c
    return np.array(t_out), np.array(s_out)


# ----------------------------------------------------------------------
# Censored maximum-likelihood fitting
# ----------------------------------------------------------------------

def _nll_lognorm(theta, dur, obs):
    s, scale = np.exp(theta[0]), np.exp(theta[1])
    ll = np.sum(obs * lognorm.logpdf(dur, s=s, loc=0, scale=scale)
                + (1 - obs) * lognorm.logsf(dur, s=s, loc=0, scale=scale))
    return -ll


def _biexp_logpdf(t, t1, t2, f1):
    a = np.log(f1) - np.log(t1) - t / t1
    b = np.log(1 - f1) - np.log(t2) - t / t2
    return logsumexp(np.vstack([a, b]), axis=0)


def _biexp_logsf(t, t1, t2, f1):
    a = np.log(f1) - t / t1
    b = np.log(1 - f1) - t / t2
    return logsumexp(np.vstack([a, b]), axis=0)


def _nll_biexp(theta, dur, obs):
    t1, t2, f1 = np.exp(theta[0]), np.exp(theta[1]), expit(theta[2])
    ll = np.sum(obs * _biexp_logpdf(dur, t1, t2, f1)
                + (1 - obs) * _biexp_logsf(dur, t1, t2, f1))
    return -ll


def fit_model(model, dur, obs):
    """Censored MLE fit; returns dict with params and information criteria."""
    n = len(dur)
    if n == 0:
        return None
    mean = np.mean(dur)

    if model == "exponential":
        # Closed-form censored MLE: tau = total exposure / n_events
        n_ev = np.sum(obs)
        if n_ev == 0:
            return None
        tau = np.sum(dur) / n_ev
        nll = -np.sum(obs * (-np.log(tau) - dur / tau) + (1 - obs) * (-dur / tau))
        params, k = dict(tau=tau), 1

    elif model == "lognormal":
        x0 = [np.log(1.0), np.log(max(np.median(dur), 1e-6))]
        res = minimize(_nll_lognorm, x0, args=(dur, obs),
                       method="Nelder-Mead", options={"maxiter": 5000})
        if not np.isfinite(res.fun):
            return None
        s, scale = np.exp(res.x[0]), np.exp(res.x[1])
        nll = res.fun
        params = dict(sigma=s, scale=scale, mean=scale * np.exp(s ** 2 / 2))
        k = 2

    elif model == "biexponential":
        q25, q50, q75 = np.percentile(dur, [25, 50, 75])
        starts = [(max(q25, 1e-3), max(q75, 2 * q25, 1e-3)),
                  (max(mean / 4, 1e-3), max(2 * mean, 1e-3)),
                  (max(mean / 2, 1e-3), max(3 * mean, 1e-3)),
                  (max(q50 / 2, 1e-3), max(3 * q50, 1e-3))]
        best = None
        for t1, t2 in starts:  # multiple starts to avoid local minima
            res = minimize(_nll_biexp, [np.log(t1), np.log(t2), 0.0],
                           args=(dur, obs), method="Nelder-Mead",
                           options={"maxiter": 10000})
            if np.isfinite(res.fun) and (best is None or res.fun < best.fun):
                best = res
        if best is None:
            return None
        t1, t2, f1 = np.exp(best.x[0]), np.exp(best.x[1]), expit(best.x[2])
        if t1 > t2:  # enforce tau1 = fast component
            t1, t2, f1 = t2, t1, 1 - f1
        nll = best.fun
        params = dict(tau1=t1, tau2=t2, f1=f1, f2=1 - f1,
                      mean=f1 * t1 + (1 - f1) * t2)
        k = 3
    else:
        raise ValueError(f"unknown model: {model}")

    ll = -nll
    aic = 2 * k - 2 * ll
    aicc = aic + 2 * k * (k + 1) / (n - k - 1) if n > k + 1 else np.inf
    bic = k * np.log(n) - 2 * ll
    return dict(model=model, params=params, loglik=ll, k=k, n=n,
                aic=aic, aicc=aicc, bic=bic)


def fit_all(dur, obs, models=MODELS):
    results = [r for m in models if (r := fit_model(m, dur, obs))]
    if not results:
        return None
    best = min(r["aic"] for r in results)
    for r in results:
        r["delta_aic"] = r["aic"] - best
    return sorted(results, key=lambda r: r["aic"])


def model_sf(r, x):
    p = r["params"]
    if r["model"] == "exponential":
        return np.exp(-x / p["tau"])
    if r["model"] == "lognormal":
        return lognorm.sf(x, s=p["sigma"], loc=0, scale=p["scale"])
    return p["f1"] * np.exp(-x / p["tau1"]) + p["f2"] * np.exp(-x / p["tau2"])


def model_pdf(r, x):
    p = r["params"]
    if r["model"] == "exponential":
        return np.exp(-x / p["tau"]) / p["tau"]
    if r["model"] == "lognormal":
        return lognorm.pdf(x, s=p["sigma"], loc=0, scale=p["scale"])
    return (p["f1"] * np.exp(-x / p["tau1"]) / p["tau1"]
            + p["f2"] * np.exp(-x / p["tau2"]) / p["tau2"])


# ----------------------------------------------------------------------
# Bootstrap model-selection stability
# ----------------------------------------------------------------------

def bootstrap_selection(dur, obs, n_boot, rng):
    """Resample event records (keeping censoring flags) and count how
    often each model wins by AIC."""
    n, counts = len(dur), {}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        res = fit_all(dur[idx], obs[idx])
        if res:
            counts[res[0]["model"]] = counts.get(res[0]["model"], 0) + 1
    return counts


# ----------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------

COLORS = {"exponential": "#e74c3c",
          "lognormal": "#3498db",
          "biexponential": "#f39c12"}


def plot_state(dur, obs, fits, label, base, dpi):
    km_t, km_s = kaplan_meier(dur, obs)
    x = np.linspace(0, np.max(dur) * 1.05, 1000)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    ax = axes[0]
    ax.step(km_t, km_s, where="post", color="k", lw=2, label="Kaplan-Meier")
    for t in dur[obs == 0]:  # censoring marks
        i = max(0, min(np.searchsorted(km_t, t, side="right") - 1, len(km_s) - 1))
        ax.plot(t, km_s[i], "+", color="red", ms=7, mew=1.2)
    for r in fits:
        ax.plot(x, model_sf(r, x), lw=1.5, alpha=0.8, color=COLORS[r["model"]],
                label=f"{r['model']}, dAIC={r['delta_aic']:.2f}")
    ax.set(xlabel="Lifetime (ps)", ylabel="Survival probability S(t)",
           title=f"{label}: survival", yscale="log", ylim=(1e-3, 1.05))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    bins = max(8, min(25, int(2 * np.sqrt(len(dur)))))
    ax.hist(dur, bins=bins, density=True, alpha=0.45, color="gray",
            edgecolor="k", label="observed")
    for r in fits:
        ax.plot(x, model_pdf(r, x), lw=1.5, color=COLORS[r["model"]],
                label=f"{r['model']}, dAIC={r['delta_aic']:.2f}")
    ax.set(xlabel="Lifetime (ps)", ylabel="Probability density",
           title=f"{label}: distribution", yscale="log")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout()
    fig_file = f"{base}_{label.lower()}_survival.png"
    plt.savefig(fig_file, dpi=dpi, bbox_inches="tight")
    plt.close()

    pd.DataFrame({"time_ps": km_t, "survival": km_s}).to_csv(
        f"{base}_{label.lower()}_kaplan_meier.csv", index=False)
    return fig_file


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Open/closed lifetime analysis with censored MLE fitting")
    ap.add_argument("input", help="density trajectory file")
    ap.add_argument("--dt", type=float, default=0.5, help="ps per frame")
    ap.add_argument("--open-th", type=float, default=0.65)
    ap.add_argument("--close-th", type=float, default=0.25)
    ap.add_argument("--bootstrap", type=int, default=500,
                    help="bootstrap replicates (0 to disable)")
    ap.add_argument("--seed", type=int, default=202405)
    ap.add_argument("--keep-left-censored", action="store_true",
                    help="include the left-censored first event")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    base = os.path.splitext(args.input)[0]

    data = np.loadtxt(args.input)
    density = (data if data.ndim == 1 else data[:, 1]).astype(float)
    density = density[np.isfinite(density)]
    print(f"frames: {len(density)}, total time: {len(density) * args.dt:.1f} ps")

    events, frame_state = extract_events(density, args.dt,
                                         args.open_th, args.close_th)
    ev_df = pd.DataFrame(events)
    ev_df["start_time_ps"] = ev_df["start_frame"] * args.dt
    ev_df.to_csv(f"{base}_state_events.csv", index=False)

    n = len(frame_state)
    for s in ("open", "closed", "intermediate"):
        frac = np.sum(frame_state == s) / n
        print(f"{s:>13s} fraction: {frac:.4f}")

    for state, label in [("open", "Open"), ("closed", "Closed")]:
        dur, obs = select_lifetimes(events, state,
                                    drop_left_censored=not args.keep_left_censored)
        if len(dur) == 0:
            print(f"\n[{label}] no events")
            continue

        print(f"\n=== {label} lifetimes ===")
        print(f"events: {len(dur)} (complete {np.sum(obs)}, "
              f"right-censored {np.sum(obs == 0)})")
        print(f"mean {np.mean(dur):.2f} ps, median {np.median(dur):.2f} ps")
        if len(dur) < 30:
            print("WARNING: n < 30, distribution discrimination unreliable")

        pd.DataFrame({"lifetime_ps": dur, "event_observed": obs}).to_csv(
            f"{base}_{state}_lifetimes.csv", index=False)

        fits = fit_all(dur, obs)
        if fits is None:
            continue
        rows = [{**{k: r[k] for k in
                    ("model", "loglik", "k", "aic", "delta_aic", "aicc", "bic")},
                 **r["params"]} for r in fits]
        pd.DataFrame(rows).to_csv(f"{base}_{state}_fits.csv", index=False)

        print(f"{'model':<15s}{'AIC':>10s}{'dAIC':>8s}{'BIC':>10s}")
        for r in fits:
            print(f"{r['model']:<15s}{r['aic']:>10.2f}"
                  f"{r['delta_aic']:>8.2f}{r['bic']:>10.2f}")
        print(f"best (AIC): {fits[0]['model']}  params: "
              + ", ".join(f"{k}={v:.3g}" for k, v in fits[0]["params"].items()))

        fig = plot_state(dur, obs, fits, label, base, args.dpi)
        print(f"saved figure: {fig}")

        if args.bootstrap > 0 and len(dur) >= 30:
            counts = bootstrap_selection(dur, obs, args.bootstrap, rng)
            total = sum(counts.values())
            print(f"bootstrap selection ({args.bootstrap} replicates):")
            for m in MODELS:
                c = counts.get(m, 0)
                print(f"  {m:<15s}{100 * c / total:6.1f}%  ({c}/{total})")


if __name__ == "__main__":
    main()