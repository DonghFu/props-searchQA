"""Stdlib HTTP boundary; no AppWorld/Torch/Pydantic dependency in GPU workers.

A timed-out mutation is never retried: its sandbox side effects may exist.
"""

import json
from pathlib import Path
import urllib.request
import urllib.error


class AppWorldHTTPError(RuntimeError):
    """Simulator transport/server failure, never a task reward or retry signal."""


class AppWorldClient:
    def __init__(self, url, experiment_name, max_steps=50, seed=100, timeout=150):
        if not url.startswith("http://127.0.0.1:"):
            raise ValueError("AppWorld pool must be local to the training container")
        self.url = url.rstrip("/")
        self.experiment = experiment_name
        self.max_steps = max_steps
        self.seed = seed
        self.timeout = timeout
        self.task_id = None
        self.done = False
        self.steps = 0
        self.last = ("", 0.0, False, {})
        self.episode_index = 0
        self.current_experiment = None

    def request(self, path, payload=None):
        request = urllib.request.Request(
            self.url + path,
            data=None if payload is None else json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
                request, timeout=self.timeout
            ) as response:
                value = json.load(response)
        except urllib.error.HTTPError as exc:
            body = exc.read(1500).decode(errors="replace")
            error = AppWorldHTTPError(
                f"AppWorld {path} HTTP {exc.code}: {body}; "
                f"server={self.url} task_id={self.task_id} "
                f"experiment={self.current_experiment} step={self.steps}. "
                "Inspect the matching servers/pool.json and server_N.log; "
                "request was not retried."
            )
            error.endpoint = path
            error.status = exc.code
            error.server = self.url
            error.task_id = self.task_id
            raise error from exc
        if path == "/":
            return value
        if "output" not in value:
            raise ValueError(f"Unexpected AppWorld response at {path}")
        return value["output"]

    def reset(self, task_id):
        self.close()
        self.episode_index += 1
        self.current_experiment = f"{self.experiment}/episode_{self.episode_index:06d}"
        value = self.request(
            "/initialize",
            dict(
                task_id=task_id,
                experiment_name=self.current_experiment,
                max_interactions=self.max_steps,
                random_seed=self.seed,
                raise_on_failure=False,
                # v0.1.3.post1's request model has a malformed Literal annotation;
                # omit this argument to retain its actual default, "minimal".
                timeout_seconds=60,
            ),
        )
        if value["task_id"] != task_id:
            raise ValueError("AppWorld server returned another task")
        self.task_id = task_id
        self.done = False
        self.steps = 0
        info = dict(
            task_id=task_id,
            supervisor=value["supervisor"],
            won=False,
            step_count=0,
            appworld_experiment=self.current_experiment,
        )
        self.last = (value["instruction"], 0.0, False, info)
        return value["instruction"], info

    def step(self, code, valid=True):
        if self.task_id is None:
            raise RuntimeError("Reset AppWorld before step")
        if self.done:
            obs, _, done, info = self.last
            return obs, 0.0, done, dict(info)
        self.steps += 1
        obs = (
            self.request("/execute", dict(task_id=self.task_id, code=code))
            if valid
            else "Invalid response: return one nonempty <code>...</code> block."
        )
        completed = self.request("/task_completed", dict(task_id=self.task_id))
        if not isinstance(completed, bool):
            raise ValueError("Malformed task_completed response")
        done = completed or self.steps >= self.max_steps
        success = False
        if done:
            # Official evaluator uses assertion failures for unsatisfied goals;
            # suppress_errors=True converts those into a failed TestTracker.
            result = self.request(
                "/evaluate",
                dict(task_id=self.task_id, suppress_errors=True, report=False),
            )
            if not isinstance(result.get("success"), bool):
                raise ValueError("Malformed evaluator success")
            if not isinstance(result.get("num_tests"), int) or result["num_tests"] < 1:
                raise ValueError("Evaluator ran no tests")
            success = result["success"]
        info = dict(
            task_id=self.task_id,
            won=success,
            step_count=self.steps,
            appworld_experiment=self.current_experiment,
            termination_reason=(
                ("complete_task" if completed else "horizon") if done else None
            ),
        )
        self.done = done
        self.last = (str(obs), 10.0 if success else 0.0, done, info)
        return self.last

    def close(self):
        if self.task_id is not None:
            self.request("/close", dict(task_id=self.task_id))
            self.task_id = None


def read_pool(path):
    record = json.loads(Path(path).read_text())
    urls = record["urls"]
    if len(urls) != len(set(urls)) or not urls:
        raise ValueError("Empty/duplicate AppWorld URLs")
    return urls
