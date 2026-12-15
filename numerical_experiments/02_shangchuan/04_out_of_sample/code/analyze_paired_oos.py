"""Analyze the Shangchuan chronological holdout without running any optimizers."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


RUN = Path(__file__).resolve().parents[1] / "results/paper_sp_ro_dro_k8"
MODELS = ("P1-DRO", "SP", "RO")
COSTS = ("truck", "drone", "early", "late", "unassigned", "cancellation")
METRICS = ("mean_cost", "cvar90", "tud_pct")
TAIL_MASS = 0.1
BLOCK_DAYS = 7
DRAWS = 4999
SEED = 20261215


def tail_mean(values):
    """Mean of the upper 10% of the equally weighted observations."""
    ranked = np.sort(values, axis=-1)[..., ::-1]
    mass = TAIL_MASS * ranked.shape[-1]
    weights = np.clip(mass - np.arange(ranked.shape[-1]), 0, 1)
    return (ranked * weights).sum(axis=-1) / mass


def holm(pvalues):
    pvalues = np.asarray(pvalues)
    order = np.argsort(pvalues)
    adjusted = np.empty_like(pvalues)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(
        pvalues[order] * np.arange(len(order), 0, -1)
    ))
    return adjusted


def read_holdout():
    reference = pd.read_csv(RUN / "instance_results.csv")
    reference = reference.loc[reference.stratum.eq("all")].set_index(["model", "instance"])
    cases = sorted(reference.index.get_level_values("instance").unique())
    timestamps = pd.read_csv(RUN / "test_strata.csv")
    timestamps = pd.to_datetime(timestamps.loc[timestamps.stratum.eq("all"), "timestamp_utc"])
    timestamps = pd.DatetimeIndex(timestamps).sort_values()
    if (len(cases) != 50 or len(timestamps) != 820 or not timestamps.is_unique
            or not reference.index.is_unique
            or set(reference.index.get_level_values("model")) != set(MODELS)):
        raise ValueError("Unexpected instances, models, or holdout timestamps.")
    losses = np.empty((len(MODELS), len(cases), len(timestamps)))
    unserved = np.empty_like(losses)
    for m, model in enumerate(MODELS):
        for i, case in enumerate(cases):
            detail = pd.read_csv(RUN / "test_detail" / f"{case}_{model}.csv")
            detail.index = pd.to_datetime(detail.timestamp_utc)
            detail = detail.sort_index()
            if (not detail.index.equals(timestamps) or not detail.instance.eq(case).all()
                    or not detail.model.eq(model).all() or not detail.weight.eq(1).all()
                    or not detail.optimal.eq(True).all() or not detail.train_status.eq(2).all()
                    or (detail.cancellation < -1e-8).any()):
                raise ValueError(f"Invalid paired holdout records for {case}, {model}.")
            detail["cancellation"] = detail.cancellation.clip(lower=0)
            losses[m, i] = detail[list(COSTS)].sum(axis=1, skipna=False)
            unserved[m, i] = 100 * detail.unserved_rate
            actual = [losses[m, i].mean(), tail_mean(losses[m, i]), unserved[m, i].mean()]
            expected = reference.loc[(model, case), list(METRICS)].to_numpy(dtype=float)
            if not np.allclose(actual, expected, rtol=0, atol=1e-7):
                raise ValueError(f"Recomputed metrics differ from the paper run for {case}, {model}.")
    return cases, timestamps, losses, unserved


def instance_tests(cases, metrics):
    tests, pairs = [], []
    for j, baseline in enumerate(MODELS[1:], start=1):
        for k, metric in enumerate(METRICS):
            difference = metrics[0, :, k] - metrics[j, :, k]
            result = stats.ttest_1samp(difference, popmean=0)
            center = difference.mean()
            half_width = stats.t.ppf(0.975, len(cases) - 1) * stats.sem(difference)
            lower = np.count_nonzero(difference < -1e-8)
            higher = np.count_nonzero(difference > 1e-8)
            tests.append({
                "baseline": baseline, "metric": metric, "pairs": len(cases),
                "p1_mean": metrics[0, :, k].mean(), "baseline_mean": metrics[j, :, k].mean(),
                "mean_difference": center, "median_difference": np.median(difference),
                "ci95_low": center - half_width, "ci95_high": center + half_width,
                "p1_lower": lower, "tie": len(cases) - lower - higher, "p1_higher": higher,
                "paired_t_p": result.pvalue,
                "sign_p": stats.binomtest(lower, lower + higher).pvalue if lower + higher else 1.,
            })
            pairs.extend({
                "instance": case, "baseline": baseline, "metric": metric,
                "p1_dro": x, "baseline_value": y, "difference": delta,
            } for case, x, y, delta in zip(cases, metrics[0, :, k], metrics[j, :, k], difference))
    tests = pd.DataFrame(tests)
    tests["paired_t_holm_p"] = holm(tests.paired_t_p)
    tests["sign_holm_p"] = holm(tests.sign_p)
    return tests, pd.DataFrame(pairs)


def weather_bootstrap(timestamps, losses, unserved, metrics):
    """Resample the same consecutive calendar-day blocks for every policy and case."""
    dates = timestamps.to_numpy(dtype="datetime64[D]")
    days, day_id = np.unique(dates, return_inverse=True)
    valid_starts = np.flatnonzero(
        days[BLOCK_DAYS - 1:] - days[:len(days) - BLOCK_DAYS + 1]
        == np.timedelta64(BLOCK_DAYS - 1, "D")
    )
    if not len(valid_starts):
        raise ValueError("No contiguous weather blocks found.")
    rng = np.random.default_rng(SEED)
    starts = rng.choice(valid_starts, size=(DRAWS, -(-len(days) // BLOCK_DAYS)))
    sampled = (starts[..., None] + np.arange(BLOCK_DAYS)).reshape(DRAWS, -1)[:, :len(days)]
    counts = np.array([np.bincount(draw, minlength=len(days)) for draw in sampled])
    weights = counts[:, day_id]
    weights_fraction = weights / weights.sum(axis=1, keepdims=True)
    draw_metrics = np.empty((DRAWS, len(MODELS), len(METRICS)))
    draw_metrics[:, :, 0] = weights_fraction @ losses.mean(axis=1).T
    draw_metrics[:, :, 2] = weights_fraction @ unserved.mean(axis=1).T
    for m, policy in enumerate(losses):
        tail_sum = np.zeros(DRAWS)
        for case_losses in policy:
            order = np.argsort(case_losses)[::-1]
            sorted_losses = case_losses[order]
            sorted_days = day_id[order]
            for start in range(0, DRAWS, 128):
                batch = slice(start, start + 128)
                resample = counts[batch][:, sorted_days]
                mass = resample.sum(axis=1, keepdims=True) * TAIL_MASS
                before = resample.cumsum(axis=1) - resample
                tail_weights = np.minimum(resample, np.maximum(0, mass - before))
                tail_sum[batch] += (tail_weights * sorted_losses).sum(axis=1) / mass[:, 0]
        draw_metrics[:, m, 1] = tail_sum / len(policy)
    records = []
    for j, baseline in enumerate(MODELS[1:], start=1):
        for k, metric in enumerate(METRICS):
            delta = draw_metrics[:, 0, k] - draw_metrics[:, j, k]
            point = (metrics[0, :, k] - metrics[j, :, k]).mean()
            low, high = np.quantile(delta, [0.025, 0.975])
            records.append({
                "baseline": baseline, "metric": metric, "mean_difference": point,
                "block_days": BLOCK_DAYS, "days": len(days), "draws": DRAWS, "seed": SEED,
                "ci95_low": low, "ci95_high": high,
            })
    return pd.DataFrame(records)


def main():
    cases, timestamps, losses, unserved = read_holdout()
    metrics = np.stack((losses.mean(axis=-1), tail_mean(losses), unserved.mean(axis=-1)), axis=-1)
    tests, pairs = instance_tests(cases, metrics)
    blocks = weather_bootstrap(timestamps, losses, unserved, metrics)
    pooled = pd.DataFrame([
        {"model": name, "instances": len(cases), "timestamps": len(timestamps),
         "instance_timestamp_rows": losses[m].size, "pooled_mean_cost": losses[m].mean(),
         "pooled_cvar90": tail_mean(losses[m].ravel()), "mean_instance_cvar90": metrics[m, :, 1].mean(),
         "pooled_mean_unserved_rate_pct": unserved[m].mean()}
        for m, name in enumerate(MODELS)
    ])
    output = RUN / "paired_analysis"
    output.mkdir(exist_ok=True)
    for name, result in (("paired_tests", tests), ("instance_differences", pairs),
                         ("weather_block_intervals", blocks), ("pooled_metrics", pooled)):
        result.to_csv(output / f"{name}.csv", index=False)
    print(tests.to_string(index=False))
    print(blocks.to_string(index=False))
    print(pooled.to_string(index=False))


if __name__ == "__main__":
    main()
