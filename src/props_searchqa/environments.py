"""Dispatch independent SearchQA episode slots across CPU Ray actors."""
import os


class EnvironmentShard:
    def __init__(self, pool):
        self.pool = pool
        self.managers = {}

    def ready(self):
        return os.getpid()

    def open(self, indexed_specs, history):
        self.close()
        result = []
        for index, spec in indexed_specs:
            manager, obs, _ = self.pool.start_spec(spec)
            self.managers[index] = manager
            result.append((index, {'obs': obs, 'task': manager.tasks[0],
                'commands': list(manager.envs.get_admissible_commands[0]), 'pid': os.getpid()}))
        return result

    def prepare_searches(self, indexed_actions):
        queries = []
        for index, raw in indexed_actions:
            manager = self.managers[index]
            worker = manager.envs.worker
            actions, _ = manager.projection_f([raw])
            action = actions[0]
            if worker.done or worker.turns + 1 >= worker.max_turns:
                continue
            if "<answer>" in action and "</answer>" in action:
                continue
            query = worker._parse_action(action)[0]
            if query is not None:
                queries.append((index, query.strip()))
        return queries

    def step(self, indexed_actions, prepared=False):
        result = []
        for index, raw in indexed_actions:
            manager = self.managers[index]
            lookup = None
            if prepared:
                raw, lookup = raw
            actions, valid = manager.projection_f([raw])
            if lookup is not None:
                manager.envs.worker.tool_group.prefetched_search = lookup
            try:
                obs, reward, done, infos = manager.step([raw])
            finally:
                if lookup is not None:
                    manager.envs.worker.tool_group.prefetched_search = None
            result.append((index, {'obs': obs, 'action': actions[0],
                'valid': bool(valid[0]), 'reward': float(reward[0]),
                'done': bool(done[0]), 'won': bool(infos[0]['won']),
                'tool_calling': bool(infos[0].get('tool_calling', False)),
                'commands': list(manager.envs.get_admissible_commands[0])}))
        return result

    def close(self):
        managers, self.managers = self.managers, {}
        for manager in managers.values():
            self.pool.close(manager)


class ParallelEnvironments:
    def __init__(self, pool, workers=32):
        import ray
        if workers < 1:
            raise ValueError('Environment worker count must be positive')
        actor = ray.remote(num_cpus=1, num_gpus=0, max_restarts=0,
                           max_task_retries=0)(EnvironmentShard)
        self.actors = [actor.remote(pool) for _ in range(workers)]
        self.timeout = 1200
        self.last_replay_steps = self.last_snapshot_count = 0
        self.bulk_url = getattr(pool, "bulk_retrieval_url", None)
        self.bulk_metrics = {}
        self.bulk_window = getattr(pool, 'bulk_retrieval_window', 16)
        self.bulk_session = None
        if self.bulk_url:
            import requests
            self.bulk_session = requests.Session()
            self.bulk_session.trust_env = False
            self.reset_bulk_metrics()

    def reset_bulk_metrics(self):
        self.bulk_metrics = dict.fromkeys(
            ("submitted", "unique", "cache_hits", "searched", "seconds", "client_seconds", "prepare_seconds"), 0)


    def ready(self):
        import ray
        return ray.get([actor.ready.remote() for actor in self.actors], timeout=self.timeout)

    def _dispatch(self, method, indexed, *args):
        import ray
        shards = [[] for _ in self.actors]
        for index, value in indexed:
            shards[index % len(shards)].append((index, value))
        refs = [getattr(actor, method).remote(shard, *args)
                for actor, shard in zip(self.actors, shards) if shard]
        results = ray.get(refs, timeout=self.timeout)
        return {index: state for shard in results for index, state in shard}

    def open(self, specs, history):
        states = self._dispatch('open', list(enumerate(specs)), history)
        return [states[i] for i in range(len(specs))]

    def step(self, indexed_actions):
        if self.bulk_url is None:
            return self._dispatch('step', indexed_actions)
        import requests
        import time

        begin = time.perf_counter()
        queries = self._dispatch('prepare_searches', indexed_actions)
        self.bulk_metrics["prepare_seconds"] += time.perf_counter() - begin
        prefetched = {}
        if queries:
            indexed = sorted(queries.items())
            payload = {"queries": [query for _, query in indexed], "window": self.bulk_window}
            begin = time.perf_counter()
            for i in range(3):
                try:
                    with self.bulk_session.post(self.bulk_url, json=payload, timeout=(5, 300)) as response:
                        response.raise_for_status()
                        body = response.json()
                    break
                except (requests.RequestException, ValueError):
                    if i == 2:
                        raise
                    time.sleep(2 ** i)
            self.bulk_metrics["client_seconds"] += time.perf_counter() - begin
            for key, value in body["stats"].items():
                self.bulk_metrics[key] += value
            prefetched = {index: (query, passages)
                          for (index,query), passages in zip(indexed, body["result"], strict=True)}
        return self._dispatch("step", [(index,(raw,prefetched.get(index))) for index,raw in indexed_actions], True)

    def close_batch(self):
        import ray
        ray.get([actor.close.remote() for actor in self.actors], timeout=self.timeout)

    def shutdown(self):
        import ray
        for actor in self.actors:
            ray.kill(actor, no_restart=True)
        self.actors = []
