"""Anomaly decisions from the observed-relative forecast error in the supplied notes."""
import numpy as np
from sklearn.metrics import average_precision_score


def percentage_error(observed, predicted):
    observed, predicted = np.asarray(observed, float), np.asarray(predicted, float)
    if observed.shape != predicted.shape or observed.ndim != 1 or not len(observed):
        raise ValueError('Expected nonempty matching vectors')
    if not np.isfinite(observed).all() or not np.isfinite(predicted).all() or (observed < 0).any() or (predicted < 0).any():
        raise ValueError('Counts must be finite and nonnegative')
    error = np.zeros_like(observed)
    positive = observed > 0
    error[positive] = 100 * abs(predicted[positive]-observed[positive]) / observed[positive]
    error[~positive & (predicted != 0)] = np.inf
    return error


def confusion_metrics(labels, flagged):
    labels, flagged = np.asarray(labels), np.asarray(flagged, bool)
    if labels.shape != flagged.shape or labels.ndim != 1 or not len(labels) or not np.isin(labels, [0, 1]).all():
        raise ValueError('Expected matching nonempty binary label/decision vectors')
    truth = labels.astype(bool)
    tp, fp = int((truth & flagged).sum()), int((~truth & flagged).sum())
    fn, tn = int((truth & ~flagged).sum()), int((~truth & ~flagged).sum())
    return dict(n=len(labels), tp=tp, fp=fp, fn=fn, tn=tn,
                precision=tp/(tp+fp) if tp+fp else 0., recall=tp/(tp+fn) if tp+fn else 0.,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                accuracy=(tp+tn)/len(labels), false_positive_rate=fp/(fp+tn) if fp+tn else 0.,
                false_alert_intervals_per_equivalent_day=fp/(len(labels)/96))


def threshold_sweep(scores, labels):
    scores = np.asarray(scores, float)
    if np.isnan(scores).any() or (scores < 0).any():
        raise ValueError('Scores must be nonnegative and not NaN')
    return [dict(threshold_pct=x, **confusion_metrics(labels, scores >= x)) for x in range(1, 101)]


def select_threshold(scores, labels):
    """Maximise validation F1; tied F1 prefers fewer FP, then larger X.

    A single fixed objective operationalises the notes' trade-off between correct
    anomaly detections, false positives and missed anomalies. Inspector 1 alone
    calibrates; neither inspector's test labels enter this function during fit.
    """
    rows = threshold_sweep(scores, labels)
    best = max(rows, key=lambda r: (r['f1'], -r['fp'], r['threshold_pct']))
    return best['threshold_pct'], rows


def evaluate_scores(scores, labels, threshold_pct):
    scores = np.asarray(scores, float)
    result = confusion_metrics(labels, scores >= threshold_pct)
    # AP depends on order, so replace +inf with the next finite representable
    # rank above all finite scores. This keeps all zero-count positive-error
    # observations tied at the highest rank without changing threshold flags.
    ranking = scores.copy()
    finite = ranking[np.isfinite(ranking)]
    ranking[np.isinf(ranking)] = np.nextafter(max(1., float(finite.max()) if len(finite) else 1.), np.inf)
    result['average_precision'] = float(average_precision_score(labels, ranking)) if np.any(labels) else 0.
    return result
