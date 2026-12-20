"""Rank and magnitude calibration for MREye evaluation."""

import warnings

import numpy as np
import torch
from scipy.integrate import trapezoid
from scipy.optimize import minimize
from scipy.special import softmax


def _squared_error(prediction):
    labels = np.asarray(prediction["labels"], dtype=float).reshape(-1)
    hard = np.asarray(prediction["pred_hard"], dtype=float).reshape(-1)
    return (hard - labels) ** 2


def _base_uncertainty(prediction, params):
    logits = np.asarray(prediction["raw_logits"], dtype=float)
    hard = prediction["pred_hard"].reshape(-1, 1)
    sigma_weights = softmax(logits / params["temperature_sigma"], axis=1)
    disagreement_weights = softmax(logits / params["temperature_disagreement"], axis=1)
    sigma = (sigma_weights * prediction["sigma_all"] ** 2).sum(axis=1)
    disagreement = (disagreement_weights * (prediction["pred_all"] - hard) ** 2).sum(axis=1)
    weight = params["fusion_weight"]
    return np.sqrt(np.maximum(weight * sigma + (1 - weight) * disagreement, 0.0))


def _bin_metrics(variance, error_sq, n_bins):
    # Ties go in the lower quantile bin. Empty bins do not contribute.
    boundaries = np.quantile(variance, np.linspace(0, 1, n_bins + 1))
    bins = np.searchsorted(boundaries[1:-1], variance, side="left")
    occupied = np.unique(bins)
    rmv, rmse = [], []
    ence = 0.0
    for index in occupied:
        mask = bins == index
        scale = np.sqrt(variance[mask].mean())
        error = np.sqrt(error_sq[mask].mean())
        rmv.append(scale)
        rmse.append(error)
        ence += abs(scale - error) / max(scale, 1e-12)
    return float(ence / len(occupied)), np.asarray(rmv), np.asarray(rmse)


def _fit_affine(uncertainty, error_sq, n_bins, method, tol):
    variance = uncertainty ** 2
    design = np.column_stack([variance, np.ones_like(variance)])
    slope, offset = np.linalg.lstsq(design, error_sq, rcond=None)[0]

    def objective(raw):
        calibrated = np.maximum(np.exp(raw[0]) * variance + raw[1], 1e-12)
        return _bin_metrics(calibrated, error_sq, n_bins)[0]

    initial = [np.log(max(slope, 1e-8)), offset]
    result = minimize(objective, initial, method=method, tol=tol)
    if not result.success:
        warnings.warn(f"Affine optimizer: {result.message}", RuntimeWarning, stacklevel=2)
    return {"A": float(np.exp(result.x[0])), "B": float(result.x[1])}


def fit_calibration(
    prediction,
    *,
    device,
    seed=42,
    steps=2000,
    pair_batch_size=65536,
    eval_pair_size=262144,
    eval_every=50,
    lr=0.03,
    initial_temperature=1.0,
    temperature_bounds=(0.1, 10.0),
    alpha_bounds=(0.0, 1.0),
    max_pair_weight=5.0,
    n_bins=15,
    method="Nelder-Mead",
    tol=1e-7,
    return_diagnostics=False,
):
    """Fit two temperatures, a fusion weight and an affine map on validation data.

    The default result contains the five parameters and the best rank loss.
    Diagnostics add the selected optimization step and the squared-error scale.
    """
    error_sq = _squared_error(prediction)
    n = error_sq.size
    if n < 2 or min(steps, pair_batch_size, eval_pair_size, eval_every) < 1:
        raise ValueError("Calibration requires at least two samples and positive step and pair counts.")
    t_min, t_max = temperature_bounds
    a_min, a_max = alpha_bounds
    if not (0 < t_min < initial_temperature < t_max and 0 <= a_min < a_max <= 1):
        raise ValueError("Invalid temperature or fusion weight bounds.")
    if n_bins < 1 or min(lr, max_pair_weight, tol) <= 0:
        raise ValueError("Bin count, learning rate, pair weight cap and tolerance must be positive.")

    def tensor(array):
        return torch.as_tensor(array, dtype=torch.float32, device=device)

    logits = tensor(prediction["raw_logits"])
    sigma_sq = tensor(prediction["sigma_all"]).square()
    hard = tensor(prediction["pred_hard"]).view(-1, 1)
    disagreement_sq = (tensor(prediction["pred_all"]) - hard).square()
    errors = tensor(error_sq)
    gap_scale = errors.std(unbiased=False).clamp_min(1e-12)
    rng = torch.Generator(device=device).manual_seed(seed)

    def pairs(size):
        return tuple(torch.randint(n, (size,), generator=rng, device=device) for _ in range(2))

    # Compare optimization steps on the same pairs.
    eval_pairs = pairs(eval_pair_size)
    ratio = np.clip((initial_temperature - t_min) / (t_max - t_min), 1e-6, 1 - 1e-6)
    initial = np.log(ratio / (1 - ratio))
    raw = torch.nn.Parameter(tensor([initial, initial, 0.0]))
    optimizer = torch.optim.Adam([raw], lr=lr)

    def parameters():
        first, second, weight = raw.sigmoid().unbind()
        return (
            t_min + (t_max - t_min) * first,
            t_min + (t_max - t_min) * second,
            a_min + (a_max - a_min) * weight,
        )

    def rank_loss(i, j):
        t_sigma, t_disagreement, weight = parameters()
        sigma = (torch.softmax(logits / t_sigma, dim=1) * sigma_sq).sum(dim=1)
        disagreement = (torch.softmax(logits / t_disagreement, dim=1) * disagreement_sq).sum(dim=1)
        uncertainty = (weight * sigma + (1 - weight) * disagreement).clamp_min(1e-12).sqrt()
        std = uncertainty.std(unbiased=False).clamp_min(1e-6)
        scores = (uncertainty - uncertainty.mean()) / std
        gap = errors[i] - errors[j]
        margin = gap.sign() * (scores[i] - scores[j])
        weights = (gap.abs() / gap_scale).clamp_max(max_pair_weight)
        loss = torch.nn.functional.softplus(-margin)
        return (weights * loss).sum() / weights.sum().clamp_min(1e-12)

    best_loss = float("inf")
    best = None
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        rank_loss(*pairs(pair_batch_size)).backward()
        optimizer.step()
        if step not in (1, steps) and step % eval_every:
            continue

        with torch.no_grad():
            loss = float(rank_loss(*eval_pairs))
            if loss < best_loss - 1e-12:
                best_loss = loss
                best_step = step
                t_sigma, t_disagreement, weight = map(float, parameters())
                best = {
                    "temperature_sigma": t_sigma,
                    "temperature_disagreement": t_disagreement,
                    "fusion_weight": weight,
                    "rank_loss": loss,
                }
    if best is None:
        raise RuntimeError("No finite rank loss during calibration.")
    uncertainty = _base_uncertainty(prediction, best)
    best.update(_fit_affine(uncertainty, error_sq, n_bins, method, tol))
    if return_diagnostics:
        best.update(best_step=best_step, error_std=float(gap_scale))
    return best


def _sparsification(absolute_error, uncertainty, n_points):
    fractions = np.linspace(0, 1, n_points, endpoint=False)
    base = max(absolute_error.mean(), 1e-12)

    def curve(scores):
        ordered = absolute_error[np.argsort(-scores)]
        return np.array([ordered[int(len(ordered) * f):].mean() for f in fractions]) / base

    oracle = curve(absolute_error)
    estimated = curve(uncertainty)
    area = trapezoid(estimated - oracle, fractions)
    nause = float(area / (trapezoid(1.0 - oracle, fractions) + 1e-12))
    return nause, fractions, estimated, oracle


def calibration_metrics(prediction, params, *, return_curves=False, n_bins=15, n_ause_points=20):
    """Evaluate frozen parameters and optionally include the curves behind ENCE and nAUSE."""
    error_sq = _squared_error(prediction)
    if not error_sq.size or n_bins < 1 or n_ause_points < 2:
        raise ValueError("Metrics require samples, at least one bin and at least two removal fractions.")
    uncertainty = _base_uncertainty(prediction, params)
    variance = np.maximum(params["A"] * uncertainty ** 2 + params["B"], 1e-12)
    ence, rmv, rmse = _bin_metrics(variance, error_sq, n_bins)
    nause, fractions, estimated, oracle = _sparsification(np.sqrt(error_sq), np.sqrt(variance), n_ause_points)
    metrics = {"ence": ence, "nause": nause}
    if return_curves:
        metrics.update(
            bin_mvar=rmv,
            bin_rmse=rmse,
            removal_fractions=fractions,
            sparsification_est=estimated,
            sparsification_oracle=oracle,
        )
    return metrics
