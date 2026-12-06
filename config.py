from dataclasses import dataclass
from typing import Optional, List


@dataclass
class Config:
    target: str
    actionable: Optional[List[str]] = None
    exogenous: Optional[List[str]] = None
    time_col: Optional[str] = None
    failure_threshold: Optional[float] = None
    failure_quantile: float = 0.90
    failure_direction: str = "high"
    max_lag: int = 3
    backend: str = "lasso"
    alpha: float = 0.01
    n_boot: int = 15
    window_frac: float = 0.7
    min_coef: float = 0.08
    contemporaneous: Optional[bool] = None
    stab_threshold: float = 0.8
    deltas: tuple = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0)
    rollouts: int = 300
    steps: int = 60
    burn: int = 20
    horizon: int = 24
    objective: str = "steady"
    min_reduction: float = 0.05
    seed: int = 0

    def exogenous_list(self):
        return list(self.exogenous or [])

    def actionable_list(self, columns):
        exo = set(self.exogenous_list())
        cols = [c for c in columns if c != self.target]
        if self.actionable is None:
            return [c for c in cols if c not in exo]
        return [c for c in self.actionable if c in cols]