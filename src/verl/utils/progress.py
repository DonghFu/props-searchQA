"""Optional newline progress for piped/Ray training logs; no model imports."""


class ProgressPrinter:
    def __init__(self, trainer):
        self.total = int(trainer["total_training_steps"])
        self.name = trainer.get("experiment_name", "training")
        self.last_step = 0
        self.initial_reported = False
        phase = "initial validation pending" if trainer.get("val_before_train", True) else "waiting for first update"
        print(f"[progress] {self.name} 0/{self.total}: {phase}", flush=True)

    def log(self, data, step):
        if step == 0 and any(key.startswith("val/") for key in data) and not self.initial_reported:
            print(f"[progress] {self.name} 0/{self.total}: initial validation completed", flush=True)
            self.initial_reported = True
        # Validation logs must not be counted as optimizer updates.
        if "training/global_step" in data:
            completed = int(data["training/global_step"])
            if completed > self.last_step:
                print(f"[progress] {self.name} {completed}/{self.total}: update completed", flush=True)
                self.last_step = completed
