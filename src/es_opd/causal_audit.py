"""Bounded diagnostic exports. All scoring is no-grad; the training objective is unchanged."""
import json
from pathlib import Path

import torch

from es_opd.causal import digest, protocol_record
from es_opd.teacher import build_privileged_batch, privileged_texts


def fkl_watch_descent(p_prob, p_tail, q_tail, support, p_head, q_head, token_id):
    """Negative derivative of top-K+tail FKL wrt a single student logit.

    This is a local logit direction, NOT a full parameter gradient or a promised
    next-step probability change. Outside top-K the teacher's individual token
    probability is absent from the actual coarsened loss.
    """
    if token_id in support:
        j = support.index(token_id)
        return q_head[j] - p_head[j]
    return p_prob * (q_tail / max(p_tail, 1e-30) - 1)


class CausalAudit:
    def __init__(self, trainer):
        self.trainer = trainer
        self.pilot = trainer.es_cfg['causal_pilot']
        self.out = Path(trainer.config.trainer.default_local_dir)
        data = json.loads(Path(self.pilot['probes_path']).read_text())
        if digest(data) != self.pilot['probes_hash']:
            raise ValueError('Diagnostic cases differ from the matrix manifest')
        self.cases = data['cases']
        if len(self.cases) != 8:
            raise ValueError('Fixed probes require exactly 8 rows for 8-GPU dispatch')
        self.watch = {}
        for token in ('</think>', '<think>', '<|im_end|>'):
            ids = trainer.tokenizer.encode(token, add_special_tokens=False)
            if len(ids) == 1:
                self.watch[token] = ids[0]
        if '</think>' not in self.watch:
            raise ValueError('This pilot expects a single Qwen3 </think> token')

    def write(self, filename, record):
        self.out.mkdir(parents=True, exist_ok=True)
        with (self.out / filename).open('a') as f:
            f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')

    def responses(self, batch, phase):
        t = self.trainer
        rlen = batch.batch['responses'].shape[-1]
        stats = {key: 0 for key in ('missing_action', 'empty_action', 'format_flag', 'out_of_pool',
                                    'pool_known', 'repeated_close', 'close_think_count')}
        examples, n = [], 0
        # Metrics use every real response; exported text is deliberately bounded.
        for i in range(len(batch)):
            if batch.non_tensor_batch.get('es_padding', [False] * len(batch))[i]:
                continue
            mask = batch.batch['attention_mask'][i].bool()
            response = t.tokenizer.decode(batch.batch['responses'][i][mask[-rlen:]], skip_special_tokens=False)
            prompt = t.tokenizer.decode(batch.batch['input_ids'][i, :-rlen][mask[:-rlen]], skip_special_tokens=False)
            audit = protocol_record(response, prompt)
            n += 1
            for key in stats:
                stats[key] += int(audit[key])
            category = 'bad' if audit['missing_action'] or audit['empty_action'] or audit['repeated_close'] or audit['out_of_pool'] else 'other'
            if sum(x['category'] == category for x in examples) < 2:
                examples.append(dict(category=category, prompt=prompt, response=response, **audit))
        self.write('protocol_metrics.jsonl', dict(step=t.global_steps, phase=phase, responses=n, counts=stats, examples=examples))
        return {f'audit/{phase}/{key}': value / max(n, 1) for key, value in stats.items()}

    def _batch(self):
        from verl import DataProto
        from verl.utils.model import compute_position_id_with_mask
        tok = self.trainer.tokenizer
        plen = int(self.trainer.config.data.max_prompt_length)
        rlen = 128
        inputs, responses, masks = [], [], []
        for case in self.cases:
            p = tok.encode(case['prompt'], add_special_tokens=False)[-plen:]
            r = tok.encode(case['response'], add_special_tokens=False)[:rlen]
            if not p or not r:
                raise ValueError('Diagnostic case has no prompt/response tokens')
            padded_r = r + [tok.pad_token_id] * (rlen - len(r))
            inputs.append([tok.pad_token_id] * (plen - len(p)) + p + padded_r)
            responses.append(padded_r)
            masks.append([0] * (plen - len(p)) + [1] * len(p) + [1] * len(r) + [0] * (rlen - len(r)))
        mask = torch.tensor(masks, dtype=torch.long)
        return DataProto.from_dict(tensors=dict(input_ids=torch.tensor(inputs, dtype=torch.long),
                                                responses=torch.tensor(responses, dtype=torch.long),
                                                attention_mask=mask, position_ids=compute_position_id_with_mask(mask)))

    def token_rows(self, batch, q, p, indices, weights=None, zone=None):
        tok = self.trainer.tokenizer
        rlen = batch.batch['responses'].shape[-1]
        for i in indices:
            mask = batch.batch['attention_mask'][i, -rlen:].bool()
            for j in torch.where(mask)[0].tolist()[:128]:
                support = q.batch['es_support'][i, j].tolist()
                ph, qh = p.batch['es_logp'][i, j].exp().tolist(), q.batch['es_logp'][i, j].exp().tolist()
                watches = {}
                for k, (name, token_id) in enumerate(self.watch.items()):
                    pp, qp = float(p.batch['es_watch_prob'][i, j, k]), float(q.batch['es_watch_prob'][i, j, k])
                    watches[name] = dict(student=pp, teacher=qp, in_support=token_id in support,
                                          fkl_logit_descent=fkl_watch_descent(pp, ph[-1], qh[-1], support, ph[:-1], qh[:-1], token_id))
                token_id = int(batch.batch['responses'][i, j])
                yield dict(row=int(i), position=j, token_id=token_id,
                           token=tok.decode([token_id], skip_special_tokens=False),
                           student_entropy=float(p.batch['es_entropy'][i, j]),
                           teacher_entropy=float(q.batch['es_entropy'][i, j]),
                           sampled_logp_gap=float(q.batch['es_sample_logp'][i, j] - p.batch['es_sample_logp'][i, j]),
                           student_tail=ph[-1], teacher_tail=qh[-1], watches=watches,
                           route_weight=float(weights[i, j]) if weights is not None else None,
                           zone=int(zone[i, j]) if zone is not None else None)

    def training_teacher(self, batch, q, p, weights, zone):
        """Inspect actual rollout routes, not routes re-computed on diagnostic cases."""
        # First two close-token rows and first two other rows, with first 128 tokens.
        close_id = self.watch['</think>']
        rlen = batch.batch['responses'].shape[-1]
        mask = batch.batch['response_mask'].bool()
        close = (batch.batch['responses'] == close_id) & mask
        active = (weights > 0) & mask
        rows = torch.where(close.any(-1))[0].tolist()[:2]
        rows += [i for i in torch.where(mask.any(-1) & ~close.any(-1))[0].tolist()[:2] if i not in rows]
        cases = []
        if rows:
            selected = batch.select_idxs(rows)
            texts, _ = privileged_texts(selected, self.trainer.tokenizer, self.trainer.skill_provider,
                                        self.trainer.es_cfg['teacher_source'])
            teacher = build_privileged_batch(selected, self.trainer.tokenizer, texts,
                                             int(self.trainer.config.data.max_prompt_length),
                                             int(self.trainer.es_cfg['max_hint_tokens']))
            for j, i in enumerate(rows):
                valid = batch.batch['attention_mask'][i].bool()
                teacher_ids = teacher.batch['input_ids'][j, :-rlen][teacher.batch['attention_mask'][j, :-rlen].bool()].tolist()
                cases.append(dict(row=i,
                                  prompt=self.trainer.tokenizer.decode(batch.batch['input_ids'][i, :-rlen][valid[:-rlen]], skip_special_tokens=False),
                                  response=self.trainer.tokenizer.decode(batch.batch['responses'][i][valid[-rlen:]], skip_special_tokens=False),
                                  teacher_prefix=self.trainer.tokenizer.decode(teacher_ids, skip_special_tokens=False),
                                  teacher_prefix_ids_hash=digest(teacher_ids),
                                  metadata={key: str(batch.non_tensor_batch[key][i]) for key in ('gamefile', 'uid', 'traj_uid', 'turn_step', 'es_episode_success')
                                            if key in batch.non_tensor_batch}))
        self.write('training_teacher.jsonl', dict(step=self.trainer.global_steps, stage='pre_update', cases=cases,
                                                   sampled_close_tokens=int(close.sum()),
                                                   active_close_tokens=int((close & active).sum()),
                                                   active_tokens=int(active.sum()), valid_tokens=int(mask.sum()),
                                                   tokens=list(self.token_rows(batch, q, p, rows, weights, zone))))

    def probe(self):
        t = self.trainer
        batch = self._batch()
        texts, _ = privileged_texts(batch, t.tokenizer, t.skill_provider, t.es_cfg['teacher_source'])
        teacher = build_privileged_batch(batch, t.tokenizer, texts, int(t.config.data.max_prompt_length), int(t.es_cfg['max_hint_tokens']))
        cfg = dict(topk=int(t.es_cfg['topk']), micro_batch_size=1, watch_token_ids=list(self.watch.values()))
        teacher.meta_info['es_distribution'] = cfg
        q = t.actor_rollout_wg.compute_es_distribution(teacher)
        batch.batch['es_support'] = q.batch['es_support']
        batch.meta_info['es_distribution'] = cfg
        p = t.actor_rollout_wg.compute_es_distribution(batch)
        rlen = batch.batch['responses'].shape[-1]
        prefix_info = []
        for i, case in enumerate(self.cases):
            ids = teacher.batch['input_ids'][i, :-rlen][teacher.batch['attention_mask'][i, :-rlen].bool()].tolist()
            prompt_ids = batch.batch['input_ids'][i, :-rlen][batch.batch['attention_mask'][i, :-rlen].bool()].tolist()
            prefix_info.append(dict(id=case['id'], source_step=case['source_step'], teacher_prefix_ids_hash=digest(ids),
                                    student_prefix_ids_hash=digest(prompt_ids),
                                    teacher_prefix=t.tokenizer.decode(ids, skip_special_tokens=False)))
        stage = 'baseline' if t.global_steps == self.pilot['start_step'] else 'post_update'
        self.write('fixed_probes.jsonl', dict(step=t.global_steps, stage=stage, watch_ids=self.watch, temperature=float(t.config.actor_rollout_ref.rollout.temperature),
                                             cases=prefix_info, tokens=list(self.token_rows(batch, q, p, range(8)))))
