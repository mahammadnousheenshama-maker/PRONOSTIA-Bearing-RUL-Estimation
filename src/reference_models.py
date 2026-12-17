"""Reference model definitions; fitting is invoked only by explicit experiments."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class R0:
    """Predict the mean life-fraction label from the current training fold."""
    mean_: float | None = None

    def fit(self, _features: Any, labels: Any) -> "R0":
        values = [float(value) for value in labels]
        if not values:
            raise ValueError("R0 needs non-empty training labels")
        self.mean_ = sum(values) / len(values)
        return self

    def predict(self, features: Any) -> list[float]:
        if self.mean_ is None:
            raise RuntimeError("fit R0 on the training fold before prediction")
        return [self.mean_] * len(features)


def make_r1(alpha: float = 1.0):
    """Create elapsed-time Ridge with fold-local standardization."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def make_r2(alpha: float = 1.0, selected_features: int = 10):
    """Create selected-feature Ridge; selector and scaler fit inside each fold."""
    from sklearn.feature_selection import SelectKBest, f_regression
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(SelectKBest(score_func=f_regression, k=selected_features),
                         StandardScaler(), Ridge(alpha=alpha))
