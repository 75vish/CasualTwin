from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class Config:
    target: str                                  
    actionable: Optional[List[str]] = None       
    time_col: Optional[str] = None
    failure_threshold: Optional[float] = None    
    failure_quantile: float = 0.90               
    max_lag: int = 3
    backend: str = "lasso"                       
    alpha: float = 0.01                         
    n_boot: int = 15                             
    window_frac: float = 0.7                     
    stab_threshold: float = 0.6                  
    deltas: tuple = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0)   
    rollouts: int = 300
    steps: int = 60
    burn: int = 20
    min_reduction: float = 0.05                  
    seed: int = 0

    def actionable_list(self, columns):
        cols = [c for c in columns if c != self.target]
        return cols if self.actionable is None else [c for c in self.actionable if c in cols]