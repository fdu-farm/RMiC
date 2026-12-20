import numpy as np
from torch.distributions import Categorical, MixtureSameFamily, Normal
from torch.nn import functional as F


class LabelScaler:
    def fit(self, labels):
        self.mean_ = float(np.mean(labels))
        self.std_ = float(np.std(labels))
        if not np.isfinite(self.std_) or self.std_ == 0:
            raise ValueError("Training labels need a finite, nonzero standard deviation.")
        return self

    def transform(self, y):
        return (y - self.mean_) / self.std_

    def inverse_transform(self, y):
        return y * self.std_ + self.mean_

    def state_dict(self):
        return {"mean_": self.mean_, "std_": self.std_}

    def load_state_dict(self, state):
        mean, std = float(state["mean_"]), float(state["std_"])
        if not np.isfinite([mean, std]).all() or std <= 0:
            raise ValueError("Label scaler needs a finite mean and positive finite standard deviation.")
        self.mean_, self.std_ = mean, std


def component_scales(raw_scales):
    return F.softplus(raw_scales.clamp(-15, 15))


def decode_mdn(logits, means, raw_scales, scaler, *, components=True):
    """Decode a batch in label units. Only the means receive the label offset."""
    means = scaler.inverse_transform(means)
    index = logits.argmax(dim=1, keepdim=True)
    outputs = {"pred_hard": means.gather(1, index).squeeze(1)}
    if components:
        outputs.update(
            raw_logits=logits,
            pred_all=means,
            sigma_all=component_scales(raw_scales) * scaler.std_,
        )
    return outputs


def validate_prediction(prediction):
    """Check aligned NumPy predictions with one hard estimate per sample."""
    logits, means, scales, labels, hard = (
        np.asarray(prediction[key])
        for key in ("raw_logits", "pred_all", "sigma_all", "labels", "pred_hard")
    )
    if logits.ndim != 2 or not logits.size or means.shape != logits.shape or scales.shape != logits.shape:
        raise ValueError("Expected nonempty logits, means and scales of shape [N, K].")
    if labels.shape != (len(logits),) or hard.shape != labels.shape:
        raise ValueError("Expected labels and hard predictions of shape [N].")
    if not all(np.isfinite(x).all() for x in (logits, means, scales, labels, hard)) or (scales <= 0).any():
        raise ValueError("Predictions and labels must be finite with positive component scales.")
    selected = means[np.arange(len(logits)), logits.argmax(axis=1)]
    if not np.allclose(hard, selected, rtol=0, atol=1e-6):
        raise ValueError("pred_hard must equal the mean of the highest-logit component.")


def mdn_nll(logits, means, raw_scales, targets):
    weights = Categorical(logits=logits.clamp(-15, 15))
    components = Normal(means, component_scales(raw_scales))
    mixture = MixtureSameFamily(weights, components)
    nll = -mixture.log_prob(targets)
    return nll.clamp_min(-20).mean()
