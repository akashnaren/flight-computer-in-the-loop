"""Walk-forward search for IQR fences and error thresholds.

Quantiles are fit on rows before the block. The same hyperparameters are
used on every block. The winner is the highest mean combined F0.5, then
the smaller post-processing, then the spec label. Test labels are not
read here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from models.iqr import IQRSpec, alarms_from_quartiles, alarms_from_rolling, fences, fit_quartiles, mask_from_fences
from models.postprocess import apply_postprocess
from models.rolling import rolling_quartiles
from pipeline.stage2_score import BlockView, combined_f05
from pipeline.walkforward import mean_defined


GLOBAL_ALPHAS = (1.5, 3.5, 6.0, 10.0, 15.0)
TRAILING_WINDOWS = (2880, 20160, 140000)
TRAILING_ALPHAS = (1.5, 3.0, 3.5, 6.0)
TRAILING_SCOPES = ("per_channel", "sum", "per_or_sum")
# Wider than the first revision's 3.5 cap. Declared before this revision's test scores.
ERROR_WINDOWS = (2880, 20160, 140000)
ERROR_PAIRS = (
    (1.5, 1.5),
    (3.0, 3.0),
    (3.0, 4.0),
    (3.5, 3.5),
    (6.0, 6.0),
    (10.0, 10.0),
    (15.0, 15.0),
)
ERROR_QUANTILES = (0.99, 0.995, 0.999, 0.9995, 0.9999)
POST_KS = (1, 3, 5)
POST_EXTENDS = (0, 2, 10)
TC_HOLDS = (0, 1, 5, 20)


@dataclass
class FrozenError:
    kind: str
    quantile: float | None
    thresholds: list[float] | None
    window: int | None
    alpha: float | None
    beta: float | None
    post_k: int
    post_extend: int
    val_f05: float


def spec_label(spec: IQRSpec) -> str:
    column = "" if spec.column is None else f":{spec.column}"
    window = "global" if spec.window is None else str(spec.window)
    return (
        f"{spec.scope}{column} a={spec.alpha} b={spec.beta} w={window} "
        f"k={spec.post_k} ext={spec.post_extend}"
    )


def choice_detail(choice: FrozenError) -> str:
    return (
        f"{choice.kind} q={choice.quantile} w={choice.window} a={choice.alpha} b={choice.beta} "
        f"k={choice.post_k} ext={choice.post_extend}"
    )


def _global_specs(n_channels: int) -> list[IQRSpec]:
    specs = []
    for alpha in reversed(GLOBAL_ALPHAS):
        for scope in ("per_channel", "sum", "per_or_sum"):
            specs.append(IQRSpec(scope=scope, alpha=alpha, beta=alpha))
        for column in range(n_channels):
            specs.append(IQRSpec(scope="column", alpha=alpha, beta=alpha, column=column))
            specs.append(IQRSpec(scope="column_or_sum", alpha=alpha, beta=alpha, column=column))
    return specs


def _posts(spec: IQRSpec) -> list[IQRSpec]:
    # Stricter persistence first, so a real score exists before loose fences.
    return [replace(spec, post_k=k, post_extend=steps) for k in reversed(POST_KS) for steps in POST_EXTENDS]


def _mean_over_blocks(views: list[BlockView], alarms_for, log_path, best: float | None) -> float | None:
    """Exact mean, or None when an upper bound is already below ``best``.

    None means this spec cannot win. It is not recorded as 0. Specs that
    could still win are scored with the event-wise metric, whose F0.5
    matches unmodified ESAScores.
    """
    alarms = [(view, alarms_for(view)) for view in views]
    if best is not None:
        upper = mean_defined([view.combined_upper_f05(frame) for view, frame in alarms])
        if upper < best:
            return None
    scores = [combined_f05(view, frame, log_path, full=False) for view, frame in alarms]
    return mean_defined(scores)


def _better(challenger: tuple[float, IQRSpec], current: tuple[float, IQRSpec] | None) -> bool:
    """Higher F0.5, then smaller post-processing, then the earlier spec label."""
    if current is None:
        return True
    left = (challenger[0], -challenger[1].post_k, -challenger[1].post_extend)
    right = (current[0], -current[1].post_k, -current[1].post_extend)
    if left != right:
        return left > right
    return spec_label(challenger[1]) < spec_label(current[1])


def search_iqr(values: np.ndarray, labels: np.ndarray, views: list[BlockView], log_path):
    """Return the global spec, the trailing spec, and their walk-forward means."""
    n_channels = values.shape[1]
    fitted = [
        fit_quartiles(values[:view.start], labels[:view.start], np.ones(view.start, dtype=bool))
        for view in views
    ]
    best_global: tuple[float, IQRSpec] | None = None
    for spec in _global_specs(n_channels):
        for posted in _posts(spec):
            def alarms_for(view, posted=posted, fitted=fitted):
                block_index = views.index(view)
                return alarms_from_quartiles(values[view.start:view.end], fitted[block_index], posted)

            # alarms_from_quartiles already applies post_k. Do not post twice.
            current = None if best_global is None else best_global[0]
            score = _mean_over_blocks(views, alarms_for, log_path, current)
            if score is None:
                print(f"global {spec_label(posted)} below the best exact score", flush=True)
                continue
            if _better((score, posted), best_global):
                best_global = (score, posted)
            print(f"global {spec_label(posted)} mean_f05={score:.6g}", flush=True)
    if best_global is None:
        raise ValueError("global IQR search produced no spec")

    rolling_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = {}
    best_trailing: tuple[float, IQRSpec] | None = None
    for window in TRAILING_WINDOWS:
        for view in views:
            segment_start = max(0, view.start - (window - 1))
            segment = values[segment_start:view.end]
            per_q1, per_q3 = rolling_quartiles(segment, window)
            sum_q1, sum_q3 = rolling_quartiles(segment.sum(axis=1), window)
            rolling_cache[(window, view.start)] = (
                segment, per_q1, per_q3, sum_q1, sum_q3, view.start - segment_start
            )
        for alpha in reversed(TRAILING_ALPHAS):
            for scope in TRAILING_SCOPES:
                spec = IQRSpec(scope=scope, alpha=alpha, beta=alpha, window=window)
                for posted in _posts(spec):
                    def alarms_for(view, posted=posted, window=window):
                        segment, per_q1, per_q3, sum_q1, sum_q3, prefix = rolling_cache[(window, view.start)]
                        return mask_from_fences(segment, per_q1, per_q3, sum_q1, sum_q3, posted)[prefix:]

                    current = None if best_trailing is None else best_trailing[0]
                    score = _mean_over_blocks(views, alarms_for, log_path, current)
                    if score is None:
                        print(f"trailing {spec_label(posted)} below the best exact score", flush=True)
                        continue
                    if _better((score, posted), best_trailing):
                        best_trailing = (score, posted)
                    print(f"trailing {spec_label(posted)} mean_f05={score:.6g}", flush=True)
    if best_trailing is None:
        raise ValueError("trailing IQR search produced no spec")
    return best_global[1], best_global[0], best_trailing[1], best_trailing[0]


def block_iqr_alarms(values: np.ndarray, labels: np.ndarray, view: BlockView, spec: IQRSpec) -> np.ndarray:
    if spec.window is None:
        fitted = fit_quartiles(values[:view.start], labels[:view.start], np.ones(view.start, dtype=bool))
        return alarms_from_quartiles(values[view.start:view.end], fitted, spec)
    segment_start = max(0, view.start - (spec.window - 1))
    segment = values[segment_start:view.end]
    return alarms_from_rolling(segment, spec)[view.start - segment_start:]


def test_iqr_alarms(train_values, train_labels, test_values, spec: IQRSpec) -> np.ndarray:
    """Final fit uses every training row. The test split is not in that fit."""
    if spec.window is None:
        fitted = fit_quartiles(train_values, train_labels, np.ones(len(train_values), dtype=bool))
        return alarms_from_quartiles(test_values, fitted, spec)
    prefix = min(spec.window - 1, len(train_values))
    segment = np.vstack([train_values[-prefix:], test_values])
    return alarms_from_rolling(segment, spec)[prefix:]


def _indicator(values: np.ndarray) -> np.ndarray:
    if values.size == 0 or values.shape[1] == 0:
        return np.zeros(len(values), dtype=bool)
    return np.any(values != 0, axis=1)


def suppress(alarms: np.ndarray, indicator: np.ndarray, hold: int) -> np.ndarray:
    """Zero alarms on a sample that has a command now or in the previous ``hold`` steps."""
    indicator = np.asarray(indicator, dtype=bool)
    active = indicator.copy()
    for lag in range(1, hold + 1):
        active[lag:] = np.logical_or(active[lag:], indicator[:-lag])
    cleaned = np.array(alarms, copy=True)
    cleaned[active] = 0
    return cleaned


def search_suppression(base_alarms: list[np.ndarray], indicators: list[np.ndarray], views, base_score: float, log_path):
    """Hold 0 is the unsuppressed detector. A tie keeps the smaller hold."""
    best_hold = 0
    best_score = base_score
    for hold in TC_HOLDS:
        def alarms_for(view, hold=hold):
            position = views.index(view)
            return suppress(base_alarms[position], indicators[position], hold)

        score = _mean_over_blocks(views, alarms_for, log_path, None)
        print(f"suppress hold={hold} mean_f05={score:.6g}", flush=True)
        if score > best_score or (score == best_score and hold < best_hold):
            best_score = score
            best_hold = hold
    return best_hold, best_score


def search_error_thresholds(
    block_errors: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    views: list[BlockView],
    log_path,
) -> FrozenError:
    """Pick one error rule from walk-forward means.

    ``block_errors`` entries are ``(errors, valid, nominal_before)`` aligned
    to a prefix plus the block. ``nominal_before`` is true only on rows
    before the block, and only where every channel is nominal and the
    forecaster had a window.
    """
    best: tuple[float, FrozenError] | None = None

    def consider(score: float, choice: FrozenError) -> None:
        nonlocal best
        identity = (choice.kind, choice.quantile or -1, choice.window or -1, choice.alpha or -1, choice.beta or -1)
        rank = (score, -choice.post_k, -choice.post_extend)
        if best is None:
            best = (score, choice)
            return
        current = best[1]
        current_rank = (best[0], -current.post_k, -current.post_extend)
        current_identity = (current.kind, current.quantile or -1, current.window or -1, current.alpha or -1, current.beta or -1)
        if rank > current_rank or (rank == current_rank and identity < current_identity):
            best = (score, choice)

    for quantile in reversed(ERROR_QUANTILES):
        thresholds = []
        raws = []
        for (errors, valid, nominal_before), view in zip(block_errors, views):
            block_len = view.end - view.start
            fit = nominal_before & valid
            if not np.any(fit):
                raise ValueError("no nominal pre-block errors for a static threshold")
            level = np.quantile(errors[fit], quantile, axis=0)
            thresholds.append(level)
            block_err = errors[-block_len:]
            block_valid = valid[-block_len:]
            raws.append(((block_err > level) & block_valid[:, None]).astype(np.uint8))
        for k in reversed(POST_KS):
            for steps in POST_EXTENDS:
                def alarms_for(view, raws=raws, k=k, steps=steps):
                    return apply_postprocess(raws[views.index(view)], k, steps)

                current = None if best is None else best[0]
                score = _mean_over_blocks(views, alarms_for, log_path, current)
                if score is None:
                    print(f"error static q={quantile} k={k} ext={steps} below the best exact score", flush=True)
                    continue
                print(f"error static q={quantile} k={k} ext={steps} mean_f05={score:.6g}", flush=True)
                consider(
                    score,
                    FrozenError("static", quantile, None, None, None, None, k, steps, score),
                )
    for window in ERROR_WINDOWS:
        cached = []
        for (errors, valid, _nominal), view in zip(block_errors, views):
            block_len = view.end - view.start
            start = max(0, len(errors) - block_len - window)
            window_errors = errors[start:]
            q1, q3 = rolling_quartiles(window_errors, window)
            cached.append((window_errors, valid[start:], q1, q3, len(errors) - block_len - start))
        for alpha, beta in reversed(ERROR_PAIRS):
            raws = []
            for window_errors, window_valid, q1, q3, offset in cached:
                lower, upper = fences(q1, q3, alpha, beta)
                raw = ((window_errors < lower) | (window_errors > upper)).astype(np.uint8)
                raw = (raw & window_valid[:, None]).astype(np.uint8)[offset:]
                raws.append(raw)
            for k in reversed(POST_KS):
                for steps in POST_EXTENDS:
                    def alarms_for(view, raws=raws, k=k, steps=steps):
                        return apply_postprocess(raws[views.index(view)], k, steps)

                    current = None if best is None else best[0]
                    score = _mean_over_blocks(views, alarms_for, log_path, current)
                    if score is None:
                        print(
                            f"error trailing w={window} a={alpha} b={beta} k={k} ext={steps} below the best exact score",
                            flush=True,
                        )
                        continue
                    print(
                        f"error trailing w={window} a={alpha} b={beta} k={k} ext={steps} mean_f05={score:.6g}",
                        flush=True,
                    )
                    consider(
                        score,
                        FrozenError("trailing", None, None, window, alpha, beta, k, steps, score),
                    )
    if best is None:
        raise ValueError("error threshold search produced no candidate")
    return best[1]


def apply_error_choice(
    errors: np.ndarray,
    valid: np.ndarray,
    scored_from: int,
    choice: FrozenError,
    fit_nominal: np.ndarray | None = None,
) -> np.ndarray:
    """Apply a frozen rule. Static levels are refit on ``fit_nominal`` when given.

    ``fit_nominal`` must be false on the scored rows. Passing the test
    errors with a pre-test mask refits the number without reading the test
    labels. The quantile level itself is the walk-forward choice.
    """
    scored_valid = valid[scored_from:]
    if choice.kind == "static":
        if fit_nominal is None:
            if choice.thresholds is None:
                raise ValueError("static threshold needs levels or a fit mask")
            levels = np.asarray(choice.thresholds, dtype=np.float64)
        else:
            mask = np.asarray(fit_nominal, dtype=bool) & valid
            if not np.any(mask):
                raise ValueError("static threshold fit mask is empty")
            levels = np.quantile(errors[mask], float(choice.quantile), axis=0)
        raw = ((errors[scored_from:] > levels) & scored_valid[:, None]).astype(np.uint8)
    elif choice.kind == "trailing":
        window = int(choice.window)
        start = max(0, scored_from - window)
        window_errors = errors[start:]
        offset = scored_from - start
        q1, q3 = rolling_quartiles(window_errors, window)
        lower, upper = fences(q1, q3, float(choice.alpha), float(choice.beta))
        raw_full = ((window_errors < lower) | (window_errors > upper)).astype(np.uint8)
        raw_full = (raw_full & valid[start:, None]).astype(np.uint8)
        raw = raw_full[offset:]
    else:
        raise ValueError(f"unknown error threshold {choice.kind!r}")
    return apply_postprocess(raw, choice.post_k, choice.post_extend)
