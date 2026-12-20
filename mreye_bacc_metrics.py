"""Selective direction prediction for MREye."""

import numpy as np
import pandas as pd
from scipy.optimize import direct
from scipy.signal import savgol_filter
from scipy.special import logsumexp

from mdn_utils import validate_prediction
from mreye_dataload import TEST_DATASETS
from mreye_inference import predict_split


MIN_N_EVAL = 30
TEMPERATURE_BOUNDS = (1e-6, 10.0)
MAX_EVALUATIONS = 50
INFEASIBLE_PENALTY = 1.0
COVERAGES = tuple(range(10, 101, 10))


class _ErrorDirections:
    """Validate the fixed errors once and reuse their signs across temperatures."""

    def __init__(self, delta):
        self.delta = np.asarray(delta, dtype=np.float64)
        if self.delta.ndim != 1 or not self.delta.size or not np.isfinite(self.delta).all():
            raise ValueError("Expected a nonempty vector of finite prediction errors")
        self.positive = self.delta > 0
        self.negative = self.delta < 0


class _DirectionInputs:
    """Temperature-independent arrays from a validated MDN prediction."""

    def __init__(self, prediction):
        self.logits = np.asarray(prediction["raw_logits"], dtype=np.float64)
        if self.logits.shape[1] < 2:
            raise ValueError("Direction scoring requires at least two mixture components")
        self.means = np.asarray(prediction["pred_all"], dtype=np.float64)
        self.sigma = np.asarray(prediction["sigma_all"], dtype=np.float64)
        self.labels = np.asarray(prediction["labels"], dtype=np.float64)
        self.hard = np.asarray(prediction["pred_hard"], dtype=np.float64)
        self.offsets = self.means - self.hard[:, None]
        self.errors = _ErrorDirections(self.labels - self.hard)

    def features(self, temperature):
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("Temperature must be positive and finite")
        signal, _ = _direction_and_nll(self.logits / temperature, self.offsets)
        return dict(D_RMiC=signal, target_delta=self.errors.delta, labels=self.labels, pred_hard=self.hard)


def predict_direction_split(model, dataset, split, **loader):
    """Prepare the MDN predictions already validated by predict_split."""
    return _DirectionInputs(predict_split(model, dataset, split, **loader))


def _direction_inputs(prediction):
    if isinstance(prediction, _DirectionInputs):
        return prediction
    validate_prediction(prediction)
    return _DirectionInputs(prediction)


def _direction_and_nll(scaled_logits, offsets, log_density=None):
    """Share the softmax normalizer between displacement and optional mixture NLL."""
    shifted = scaled_logits - np.max(scaled_logits, axis=1, keepdims=True)
    weights = np.exp(shifted)
    normalizer = weights.sum(axis=1, keepdims=True)
    weights /= normalizer
    signal = np.sum(weights * offsets, axis=1)
    if log_density is None:
        return signal, None

    # At low temperatures a weight can underflow while its log is still finite.
    log_weights = shifted - np.log(normalizer)
    return signal, -np.mean(logsumexp(log_weights + log_density, axis=1))


def direction_features(prediction, temperature):
    """Return signed displacement and prediction error in original label units."""
    return _direction_inputs(prediction).features(temperature)


class DirectionStats:
    """One sort per domain and temperature. All cutoffs query the same suffix counts."""

    def __init__(self, D_RMiC, target_delta):
        signal = np.asarray(D_RMiC, dtype=np.float64)
        errors = target_delta if isinstance(target_delta, _ErrorDirections) else _ErrorDirections(target_delta)
        if signal.shape != errors.delta.shape:
            raise ValueError("Expected matching, nonempty one-dimensional arrays")
        if not np.isfinite(signal).all():
            raise ValueError("Direction signals must be finite")

        magnitude = np.abs(signal)
        order = np.argsort(magnitude)
        self._values = magnitude[order]
        signal = signal[order]
        positive, negative = errors.positive[order], errors.negative[order]

        # Include zero and every distinct positive magnitude, even when both
        # zero and the first positive cutoff accept the entire sample.
        starts = np.flatnonzero(np.diff(self._values, prepend=0.) > 0)
        self.thresholds = np.r_[0., self._values[starts]]
        self._starts = np.r_[0, starts]

        def suffix(mask):
            return np.r_[np.cumsum(mask[::-1])[::-1], 0]

        self._pos = suffix(positive & (signal != 0))
        self._neg = suffix(negative & (signal != 0))
        self._pos_hits = suffix(positive & (signal > 0))
        self._neg_hits = suffix(negative & (signal < 0))

    def coverage_thresholds(self):
        """Closest achievable acceptance counts using only signal magnitudes."""
        n = len(self._values)
        taus = np.r_[self.thresholds, np.nextafter(self._values[-1], np.inf)]
        counts = np.r_[n - self._starts, 0]
        # Compare in hundredths of a sample. Exact ties favor the larger (earlier) count.
        distance = np.abs(100 * counts - n * np.asarray(COVERAGES)[:, None])
        return taus[distance.argmin(axis=1)]

    def metrics(self, thresholds=None):
        """Evaluate all candidate cutoffs by default, or supplied cutoffs in query order."""
        if thresholds is None:
            taus, ix = self.thresholds, self._starts
        else:
            taus = np.atleast_1d(np.asarray(thresholds, dtype=np.float64))
            if taus.ndim != 1 or not len(taus) or not np.isfinite(taus).all() or (taus < 0).any():
                raise ValueError("Expected a nonempty vector of finite, nonnegative thresholds")
            ix = np.searchsorted(self._values, taus, side="left")
        n = len(self._values)
        accepted = n - ix
        pos, neg = self._pos[ix], self._neg[ix]
        tp, tn = self._pos_hits[ix], self._neg_hits[ix]

        def ratio(hits, total):
            return np.divide(hits, total, out=np.full(taus.shape, np.nan), where=total > 0)

        rp, rn = ratio(tp, pos), ratio(tn, neg)
        return pd.DataFrame(dict(
            tau_abs=taus, n_samples=n, n_accepted=accepted, n_eval=pos + neg,
            n_eval_positive=pos, n_eval_negative=neg, accept_rate=accepted / n,
            acc=ratio(tp + tn, pos + neg), bacc=(rp + rn) / 2,
            recall_negative=rn, recall_positive=rp, both_classes_present=(pos > 0) & (neg > 0),
        ))


def search_temperature(prediction, *, target_bacc=.70, min_n_eval=MIN_N_EVAL):
    """Search log(1 + T) with DIRECT using only source validation predictions.

    Return the evaluation history and the best feasible policy, or None if
    no evaluated temperature meets the validation requirements.
    """
    if not 0 <= target_bacc <= 1:
        raise ValueError("target_bacc must lie in [0, 1]")
    if not np.isfinite(min_n_eval) or int(min_n_eval) != min_n_eval or min_n_eval < 1:
        raise ValueError("min_n_eval must be a positive integer")
    data = _direction_inputs(prediction)
    label_range = np.ptp(data.labels)
    # The density includes every validation sample, even those below the cutoff.
    log_density = (
        -0.5 * ((data.labels[:, None] - data.means) / data.sigma) ** 2
        - np.log(data.sigma) - 0.5 * np.log(2 * np.pi)
    )
    rows = []

    def objective(x):
        # SciPy may finish a subdivision past maxfun. Cap actual scoring here.
        if len(rows) >= MAX_EVALUATIONS:
            return INFEASIBLE_PENALTY

        t = float(np.clip(np.expm1(x[0]), *TEMPERATURE_BOUNDS))
        signal, nll = _direction_and_nll(data.logits / t, data.offsets, log_density)
        scan = DirectionStats(signal, data.errors).metrics()
        bacc_full = scan.bacc.iloc[0]  # The first cutoff is always zero.
        density_score = label_range * np.exp(-nll)
        eligible = scan.both_classes_present & (scan.n_eval >= min_n_eval)
        feasible = eligible & (scan.bacc >= target_bacc)
        row = dict(temperature=t, bacc_full=bacc_full, nll=nll, label_range=label_range,
                   density_score=density_score, score=np.nan,
                   target_bacc=target_bacc, min_n_eval=int(min_n_eval),
                   feasible=bool(feasible.any()), maximum_source_bacc=scan.bacc[eligible].max())
        if row["feasible"]:
            # Ascending thresholds maximize acceptance and break ties toward smaller tau.
            best = scan.iloc[feasible.argmax()]
            row.update(best.to_dict(), score=bacc_full + density_score)
        rows.append(row)
        return -row["score"] if row["feasible"] else INFEASIBLE_PENALTY

    result = direct(
        objective, bounds=[tuple(np.log1p(TEMPERATURE_BOUNDS))],
        maxfun=MAX_EVALUATIONS, locally_biased=False,
    )
    if result.status < 0:
        raise RuntimeError(f"DIRECT failed: {result.message}")

    # Resolve exact ties from scored candidates without another evaluation.
    selected = max(
        (row for row in rows if row["feasible"]),
        key=lambda row: (row["score"], row["n_accepted"], -row["temperature"]),
        default=None,
    )
    return pd.DataFrame(rows), selected


def _smooth_bacc(values):
    """Smooth each finite interval independently, keeping the measured endpoints."""
    y = np.asarray(values, dtype=float)
    smoothed = y.copy()
    edges = np.flatnonzero(np.diff(np.r_[False, np.isfinite(y), False]))
    for start, stop in edges.reshape(-1, 2):
        size = stop - start
        window = min(21, size if size % 2 else size - 1)
        if window >= 3:
            smoothed[start:stop] = savgol_filter(y[start:stop], window, polyorder=2)
    smoothed[[0, -1]] = y[[0, -1]]
    return smoothed


def _gain_curve(stats, domain, tau):
    q = np.linspace(0., 1., 300)
    table = stats.metrics(q * tau)
    baseline = table.bacc.iloc[0]
    smoothed = _smooth_bacc(table.bacc)
    return table.assign(domain_id=domain, grid_value=q, global_bacc=baseline,
                        bacc_smoothed=smoothed, gain_raw=table.bacc - baseline,
                        gain_display=smoothed - baseline)


def _domain_metrics(stats, domain, tau):
    thresholds = np.r_[tau, stats.coverage_thresholds()]
    table = stats.metrics(thresholds)
    table.insert(0, "policy", ["source_tau", *(f"accept{pct}" for pct in COVERAGES)])
    table["domain_id"] = domain
    return table


def _summary(details):
    scores = details.pivot(index="domain_id", columns="policy", values="bacc")
    fixed = details.loc[details.policy == "source_tau"].set_index("domain_id")
    summary = pd.DataFrame({
        "BAcc at source threshold": fixed.bacc,
        "Acceptance": fixed.accept_rate,
        **{f"BAcc@{pct}%": scores[f"accept{pct}"] for pct in COVERAGES},
    }).reindex(TEST_DATASETS)
    summary.index.name = "domain"
    summary.loc["Mean"] = summary.mean(skipna=False)
    return summary * 100


def evaluate_domains(source, read_test, policy):
    """Evaluate a frozen validation policy, reading each pursuit dataset just once.

    Return no test results if the validation search found no feasible policy.
    Summary BAcc and acceptance use percentages. Detailed metrics use fractions.
    """
    if policy is None:
        return {}

    temperature, tau = policy["temperature"], policy["tau_abs"]
    features, metrics, curves = {}, [], []
    for domain in ("search", *TEST_DATASETS):
        prediction = source if domain == "search" else read_test(domain)
        data = _direction_inputs(prediction)
        values = data.features(temperature)
        features[domain] = values
        stats = DirectionStats(values["D_RMiC"], data.errors)
        if domain in TEST_DATASETS:
            metrics.append(_domain_metrics(stats, domain, tau))
        if tau > 0:
            curves.append(_gain_curve(stats, domain, tau))

    details = pd.concat(metrics, ignore_index=True)
    return {
        "policy": policy,
        "features": features,
        "details": details,
        "summary": _summary(details),
        "curves": pd.concat(curves, ignore_index=True) if curves else None,
    }
