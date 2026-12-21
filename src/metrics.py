import numpy as np
import pandas as pd

from .data import CATEGORIES, LANGUAGES, TECHNIQUES

THRESHOLD = 0.5


def _ratio(a, b):
    # as in the official scorer, 0/0 counts as 1
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.where(b > 0, a / np.where(b > 0, b, 1), 1.0)


def f1_scores(y_true, y_pred):
    """Micro-F1, macro-F1 and the F1 of each technique, computed from counts."""
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    tp = (y_true * y_pred).sum(0)
    fp = ((1 - y_true) * y_pred).sum(0)
    fn = (y_true * (1 - y_pred)).sum(0)
    per_technique = _ratio(2 * tp, 2 * tp + fp + fn)
    micro = float(_ratio(2 * tp.sum(), 2 * tp.sum() + fp.sum() + fn.sum()))
    return micro, float(per_technique.mean()), per_technique


def scores_by_language(y_true, probs, languages):
    """Micro-F1 and macro-F1 over all texts, for each language, and averaged over the languages."""
    y_pred = (np.asarray(probs) > THRESHOLD).astype(int)
    languages = np.asarray(languages)
    scopes = {"all": np.ones(len(languages), bool)}
    scopes.update({lang: languages == lang for lang in LANGUAGES if (languages == lang).any()})
    rows = {}
    for scope, mask in scopes.items():
        micro, macro, _ = f1_scores(np.asarray(y_true)[mask], y_pred[mask])
        rows[scope] = {"micro_f1": micro, "macro_f1": macro}
    scores = pd.DataFrame(rows).T
    scores.loc["language_average"] = scores.drop(index="all").mean()
    return scores


def category_f1(per_technique):
    """Average F1 of the techniques of each category."""
    f1 = dict(zip(TECHNIQUES, per_technique))
    return {category: float(np.mean([f1[t] for t in techniques])) for category, techniques in CATEGORIES.items()}
