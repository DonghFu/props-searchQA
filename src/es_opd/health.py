"""Validation guard for the 8B recovery run; independent of Ray and CUDA."""

import math
from dataclasses import asdict, dataclass


@dataclass
class ValidationHealth:
    best: float = 0.0
    best_step: int = 0
    consecutive_low: int = 0

    def observe(self, step: int, score: float, cfg: dict) -> dict:
        score = float(score)
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Invalid validation success rate: {score}")
        if score > self.best:
            self.best, self.best_step = score, int(step)
        if (self.best >= float(cfg.get("collapse_min_best", .5)) and
                score <= float(cfg.get("collapse_max_current", .1)) and
                step > self.best_step):
            self.consecutive_low += 1
        else:
            self.consecutive_low = 0
        metrics = {"es_opd/best_val_success": self.best,
                   "es_opd/best_val_step": self.best_step,
                   "es_opd/consecutive_low_validations": self.consecutive_low}
        if cfg.get("abort_on_collapse", False) and self.consecutive_low >= int(cfg.get("collapse_patience", 2)):
            raise RuntimeError(
                f"ES-OPD validation collapse: {self.consecutive_low} consecutive low checks "
                f"after {self.best:.2%} at step {self.best_step}; last {score:.2%} at step {step}. "
                "Stopped before publishing another checkpoint; inspect the earlier good checkpoint."
            )
        return metrics

    def state_dict(self) -> dict:
        return asdict(self)
