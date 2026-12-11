"""Collect full Base and Guided trajectories on the existing verl workers."""
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
from agent_system.multi_turn_rollout.utils import to_list_of_dict
from .environments import ParallelEnvironments


def fingerprint(observation, commands):
    return hashlib.sha256(json.dumps([observation, commands]).encode()).hexdigest()


class OnlineCollector(TrajectoryCollector):
    def __init__(self, trainer):
        super().__init__(trainer.config, trainer.tokenizer, trainer.processor)
        self.trainer = trainer
        self.settings = trainer.config.algorithm.props
        self.task_rng = np.random.RandomState(trainer.config.env.seed)
        self.pool = None
        self.cursor = 0

    def save(self,path,value):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        temporary=path.with_suffix(path.suffix+'.tmp')
        temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2))
        temporary.replace(path)

    def save_progress(self, path, progress):
        import errno

        delays = (2, 5, 15, 30, 60)
        for attempt in range(len(delays) + 1):
            try:
                self.save(path, progress)
                return
            except OSError as error:
                if error.errno != errno.EIO or attempt == len(delays):
                    raise
                delay = delays[attempt]
                print(f"Sampling progress write returned EIO; retrying in {delay}s", flush=True)
                time.sleep(delay)

    def run_batch(self,gen,specs,wg):
        observations=[];episodes=[]
        progress_path=Path(self.config.trainer.default_local_dir)/'sampling_progress.json'
        progress={'global_step':self.trainer.global_steps,'batch':specs[0]['branch'],
                  'episodes':len(specs),'environment_workers':int(self.settings.env_workers),
                  'phase':'environment_init','turns_completed':0}
        self.save_progress(progress_path, progress)
        try:
            started=time.perf_counter()
            states=self.parallel.open(specs,self.config.env.history_length)
            self.sampling_times['environment_init_s']+=time.perf_counter()-started
            if self.parallel.last_snapshot_count:
                progress.update(replay_env_steps=self.parallel.last_replay_steps,
                                replay_snapshots=self.parallel.last_snapshot_count)
            progress['worker_pids']=sorted({s['pid'] for s in states})
            for s,env_state in zip(specs,states):
                obs=env_state['obs'];observations.append(obs)
                state=fingerprint(obs['anchor'][0],env_state['commands'])
                episodes.append(dict(id=s['id'], fork_id=s['fork_id'], branch=s['branch'],
                                     gamefile=s['game'], task=env_state['task'], turns=[], rows=[],
                                     success=False, stop_reason='horizon', initial_observation=obs['anchor'][0],
                                     start_fingerprint=state))
            for step in range(self.config.env.max_steps):
                active=[i for i,e in enumerate(episodes) if e['stop_reason']=='horizon' and
                        len(e['turns'])<self.config.env.max_steps]
                if not active:break
                texts=[]
                for i in active:
                    text=observations[i]['text'][0]
                    hint = specs[i]['hint']
                    if hint:
                        text = '[Training-only privileged information]\n' + hint + '\n\n' + text
                    texts.append(text)
                obs={'text':texts,'image':None,'anchor':[observations[i]['anchor'][0] for i in active],
                     'gamefile':np.array([specs[i]['game'] for i in active],dtype=object)}
                batch=self.preprocess_batch(gen[active],obs)
                keys=['input_ids','attention_mask','position_ids']
                nonkeys=[k for k in ['raw_prompt_ids','raw_prompt','tools_kwargs'] if k in batch.non_tensor_batch]
                inputs=batch.pop(batch_keys=keys,non_tensor_batch_keys=nonkeys)
                inputs.meta_info=copy.deepcopy(gen.meta_info)
                padded,pad=pad_dataproto_to_divisor(inputs,wg.world_size)
                progress.update(phase='model_generation',active_episodes=len(active),round=step+1,
                                timings=dict(self.sampling_times),updated_unix=time.time())
                self.save_progress(progress_path, progress)
                started=time.perf_counter()
                output=unpad_dataproto(wg.generate_sequences(padded),pad_size=pad)
                self.sampling_times['model_generation_s']+=time.perf_counter()-started
                batch=batch.union(output)
                rows=to_list_of_dict(batch)
                raw=self.tokenizer.batch_decode(batch.batch['responses'],skip_special_tokens=True)
                progress.update(phase='environment_step',timings=dict(self.sampling_times),updated_unix=time.time())
                self.save_progress(progress_path, progress)
                started=time.perf_counter()
                results=self.parallel.step([(i,raw[j]) for j,i in enumerate(active)])
                self.sampling_times['environment_step_s']+=time.perf_counter()-started
                for j,i in enumerate(active):
                    old=observations[i]
                    commands=states[i]['commands']
                    # Exact baseline generation and parser: no action prefill or repaired output.
                    result=results[i];new=result['obs']
                    turn={'turn':len(episodes[i]['turns'])+1,
                        'branch':specs[i]['branch'],'prompt':texts[j],'raw_output':raw[j],
                        'harness_text':raw[j],'action':result['action'],'format_valid':result['valid'],
                        'state_before':old['anchor'][0],'admissible_before':commands,
                        'state_fingerprint':fingerprint(old['anchor'][0],commands),
                        'feedback':new['anchor'][0],'reward':result['reward'],'done':result['done'],
                        'tool_calling':int(result['tool_calling'])}
                    pids=rows[j]['prompts'];rids=rows[j]['responses'];attention=rows[j]['attention_mask']
                    turn['prompt_ids']=pids[attention[:len(pids)].bool()].tolist()
                    turn['response_ids']=rids[attention[-len(rids):].bool()].tolist()
                    turn['admissible_action'] = result['action'] in commands
                    episodes[i]['turns'].append(turn)
                    episodes[i]['rows'].append(rows[j])
                    episodes[i]['success']=result['won']
                    if result['done']:episodes[i]['stop_reason']='success' if result['won'] else 'environment_done'
                    observations[i]=new
                    states[i]=result
                progress['turns_completed']+=len(active)
            progress.update(phase='sampling_complete',timings=dict(self.sampling_times),updated_unix=time.time())
            self.save_progress(progress_path, progress)
            return episodes
        finally:
            self.parallel.close_batch()

    def multi_turn_loop(self, gen_batch, actor_rollout_wg, envs, is_train=True):
        if not is_train:
            return super().multi_turn_loop(gen_batch, actor_rollout_wg, envs, is_train=False)
        if self.pool is None:
            self.search_rows = self.trainer.train_dataset.dataframe.select_columns(["env_kwargs"])
            games = range(len(self.search_rows))
            excluded = set(self.settings.get("excluded_task_ids", ()))
            if not excluded.issubset(games):
                raise RuntimeError("Excluded task IDs are absent from the original training pool")
            for index, expected in enumerate(self.settings.get("resume_task_draws", ()), 1):
                replay = self.task_rng.choice(games, size=len(expected), replace=False).tolist()
                if replay != list(expected):
                    raise RuntimeError(f"Sampling RNG does not match archived training step {index}")
            from .sampler_state import resume_sampler
            resume_sampler(self, games, excluded)
            games = tuple(game for game in games if game not in excluded)
            print(f"{self.config.env.env_name} sampler: {len(games)} tasks, {len(excluded)} excluded", flush=True)
            from .search_backend import SearchTaskPool
            self.pool = SearchTaskPool(self.config, games)
            self.parallel = ParallelEnvironments(self.pool, int(self.settings.env_workers))
        self.sampling_times = dict.fromkeys(("environment_init_s", "environment_step_s", "model_generation_s"), 0.)
        from .skills import collect_online
        from .sampler_state import save_sampler
        if self.parallel.bulk_url:
            self.parallel.reset_bulk_metrics()
        output = collect_online(self, gen_batch, actor_rollout_wg)
        if self.parallel.bulk_url:
            self.trainer.props_sampling.update({f"bulk_retrieval_{key}": value
                                                for key,value in self.parallel.bulk_metrics.items()})
        save_sampler(self)
        return output
