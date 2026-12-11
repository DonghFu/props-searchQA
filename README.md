# PROPS on SearchQA

Train Qwen3-1.7B on multi-turn SearchQA with online skills and a positive-gain gate for on-policy self-distillation (OPSD). The repository includes the training loop, exact CPU retrieval, a versioned 497-question validation panel, checkpoint retention and recovery, and greedy evaluation.

**Default recipe:** 150 training steps on 4 GPUs, 128 tasks per step, 4 Base and 4 Guided trajectories per task, actor microbatch 2 per GPU, at most 4 turns, and a 4-turn history window.

## Get started

Use Linux with Python 3.12 and a PyTorch-compatible CUDA setup. The single-step comparison used 4 A100 PCIe 40 GB GPUs. Plan CPU RAM for the full in-memory FAISS index (about 60 GiB) plus the corpus, Ray workers and optimizer offload. A host with at least 128 GiB RAM, roughly 32 CPU cores and 100 GiB of fast disk for assets and caches is a practical starting point. Allocate additional storage for checkpoints and rollout logs.

```bash
git clone https://github.com/DonghFu/props-searchQA.git
cd props-searchQA
python -m pip install -r requirements.txt
python -m pip install ninja packaging setuptools wheel
MAX_JOBS=4 python -m pip install --no-build-isolation flash-attn==2.7.4.post1

python scripts/prepare_data.py
python scripts/prepare_retrieval.py
hf download Qwen/Qwen3-1.7B --local-dir assets/model
```

The preparation scripts pin the upstream Search-R1 dataset, FAISS index, Wikipedia corpus and E5 encoder by revision. They verify the raw question splits and the large retrieval files with SHA-256. Use `--raw-dir PATH` for existing raw question parquet files or `--existing --output-dir PATH` for existing retrieval files in the layout defined by the preparation script. [Question data](https://huggingface.co/datasets/PeterJinGo/nq_hotpotqa_train) · [FAISS index](https://huggingface.co/datasets/PeterJinGo/wiki-18-e5-index) · [Wikipedia corpus](https://huggingface.co/datasets/PeterJinGo/wiki-18-corpus) · [E5 encoder](https://huggingface.co/intfloat/e5-base-v2) · [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)

Supply the API key via `DEEPSEEK_API_KEY` or set an absolute `DEEPSEEK_KEY_FILE`. Set `DEEPSEEK_BASE_URL` and `DEEPSEEK_MODEL` to your provider's OpenAI-compatible endpoint and JSON-capable model. The measured run used the provider alias `deepseek-v4.1-flash-1017`. Set the model explicitly if your provider uses a different name. The API receives training trajectory text for skill synthesis.

```bash
export DEEPSEEK_KEY_FILE=/absolute/path/to/local-key-file
export DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
export DEEPSEEK_MODEL=YOUR_PROVIDER_MODEL

./run.sh --run-dir runs/smoke --prepare-only --smoke
./run.sh --run-dir runs/smoke --smoke
./run.sh --run-dir runs/searchqa
```

`--prepare-only` builds and checks the resolved recipe without launching Ray. `--smoke` performs one full 128 × (4 + 4) step with an optimizer update and skips evaluation and checkpoint writing. The normal launcher skips step-0 validation, validates and saves every 10 steps, and evaluates the best checkpoint after training. Pass `--data-dir`, `--retrieval-dir`, `--model-dir`, or `--config` to supply your own paths or recipe. For the full launcher, use four visible GPUs. You can set `CUDA_VISIBLE_DEVICES` to select them. `./run.sh --help` lists the launcher options. [Training configuration](configs/searchqa.yaml)

## How a training step works

```mermaid
flowchart LR
    T["Sample 128 questions"] --> B["4 Base rollouts per question"]
    B --> S["DeepSeek synthesizes a skill from Base traces"]
    S --> G["4 Guided rollouts per question"]
    B --> R["GRPO on both groups"]
    G --> R
    B --> P{"Guided wins > Base wins?"}
    G --> P
    P -->|Yes| D["OPSD on Base response tokens"]
    R --> U["Combined actor update"]
    D --> U
```

Each episode uses the Search environment's normalized exact-match outcome. Base rollouts start from the question without a skill. Guided rollouts use the generated skill as additional prompt context. An HTTP 400 during skill synthesis excludes that question from future draws, archives its rejected Base rollouts, and resamples a replacement for the same slot. Every completed training step still contains 512 Base and 512 Guided trajectories. [Sampling and gate](src/props_searchqa/skills.py) · [Skill API](src/props_searchqa/deepseek.py) · [Exact-match reward](src/agent_system/environments/env_package/search/third_party/skyrl_gym/envs/search/utils.py)

**GRPO.** Within each question and arm, a trainable turn receives its final episode outcome $R$. The code computes the mean and sample standard deviation across trainable turns in that group, then assigns advantage $(R - \mu)/(\sigma+10^{-6})$ to its response tokens. The clipped policy loss uses the current-to-rollout token probability ratio. Every trajectory contributes the mean of its generated-token losses, with equal Base and Guided weights in the default recipe. [Advantage estimator](src/verl/trainer/ppo/core_algos.py) · [Trajectory weights](src/props_searchqa/skills.py)

**OPSD.** The gate is $\mathbb{1}[\text{Guided wins} > \text{Base wins}]$. For example, Guided 3/4 and Base 1/4 activates OPSD for that question's Base trajectories. The same actor produces detached teacher targets using the Base prompt plus the skill. The student uses the original Base prompt. Both score the same Base responses under teacher forcing, including reasoning and action tokens admitted by the response mask. The teacher selects 16 tokens per scored position and pools all remaining mass into one tail bucket. Both distributions are projected onto that shared support, and the auxiliary loss is forward KL, $D_{\mathrm{KL}}(p_{\text{teacher}} \Vert p_{\text{student}})$. [Teacher construction and masking](src/props_searchqa/trainer.py) · [Distribution and KL](src/es_opd/core.py) · [Token-weighted loss](src/es_opd/actor.py)

The actor objective combines **clipped GRPO loss + 0.01 × reference KL − 0.001 × entropy + 0.1 × gated OPSD loss**. The two objectives meet at the loss before backpropagation. Rollout sampling uses temperature 1.0, up to 4,096 prompt tokens and up to 512 generated tokens per turn. The vLLM tensor parallel size is 2. [Actor update](src/verl/workers/actor/dp_actor.py) · [Resolved defaults](configs/searchqa.yaml)

## CPU retrieval

1. **32 Ray CPU actors** parse search actions and advance different episode slots in parallel. The driver sends one bulk HTTP request for the active searches in each rollout round.
2. The retrieval service deduplicates exact queries in the request and reuses results from an 8,192-entry in-memory LRU cache across rounds. It limits uncached queries in flight to 12. The CPU queue waits 12 ms to group ready requests, with a maximum batch size of 64.
3. E5 encodes the batch and a shared exact FAISS inner-product index returns the ordered top 3 passages. The driver returns each result to its originating episode slot. The existing Search environment handles passage formatting, history and reward.

The main controls are `algorithm.props.env_workers`, `env.search.bulk_retrieval_window` and `SEARCHQA_RETRIEVAL_THREADS` (default 20). `SEARCHQA_CORPUS_DIR` lets you put the expanded JSONL and cache on fast local storage. The validation path uses batches of 256 questions and a separate 32-worker retrieval pool. [Ray rollout workers](src/props_searchqa/environments.py) · [Retriever service](src/searchqa_retriever.py) · [Search slot adapter](src/props_searchqa/search_backend.py)

### Measured single-step comparison

Both runs used the same ordered 128 training questions and 1,024 trajectories. Generated-token counts differed because rollouts were sampled.

| Wall-clock time | Per-query HTTP | Bulk CPU path | Reduction |
| --- | ---: | ---: | ---: |
| Environment interaction | 488.4 s | 98.3 s | 79.9% |
| Rollout and skill synthesis | 685.4 s | 277.0 s | 59.6% |
| Actor update | 304.5 s | 301.2 s | 1.1% |
| Entire training step | 1,101.1 s | 686.8 s | 37.6% |

In a separate 96-query replay, windows 12 and 24 both reproduced the ordered top 3 documents for every query. The HTTP baseline took 10.78 s, window 12 took 8.95 s, and window 24 took 40.25 s. These are measurements from one training step and one CPU replay on the original hardware. You can compare both HTTP paths on your own queries with `python runtime/retrieval_benchmark.py --help`.

## Validation, checkpoints and recovery

- [Fixed validation IDs](data/val497.json) contain 71 questions each from 2WikiMultihopQA, Bamboogle, HotpotQA, MuSiQue, NQ, PopQA and TriviaQA. IDs are zero-based positions in the pinned test split. Data preparation follows the checked-in ID order and writes a manifest tying the prepared parquet files to the original split.
- At steps 10, 20, …, 150 the trainer runs greedy evaluation on the fixed panel and records exact-match accuracy. The checkpoint manager keeps the two newest periodic checkpoints plus the best and final ones. Checkpoints share storage when their roles overlap. Ties for best keep the earlier checkpoint. [Checkpoint policy](src/props_searchqa/checkpoint_policy.py)
- On storage I/O failures, the supervisor locates the latest complete save and resumes training from it. It checks all four model, optimizer and per-rank state shards, the dataloader state, the OPSD state and the task sampler RNG. Partial progress is archived under the attempt directory. Rerun the same command with the same run directory to resume manually. [Supervisor](runtime/supervisor.py) · [Sampler state](src/props_searchqa/sampler_state.py)
- After training, the best checkpoint runs greedy evaluation on all 51,713 test questions. The report also gives accuracy over the 51,216 questions outside the validation panel. Completed full-test batches are persisted so interrupted evaluations can resume. [Coverage and metric computation](src/searchqa_run_support.py)

Run outputs are under the supplied run directory.

| Path | Contents |
| --- | --- |
| `resolved.yaml` | Exact settings and input paths |
| `checkpoints/iteration_metrics.jsonl` | Step timing, returns, success rates and loss metrics |
| `checkpoints/{best,final}` | Checkpoint pointers |
| `evaluation/val497/step_*/metrics.json` | Validation accuracy and per-dataset breakdowns |
| `evaluation/full51713/metrics.json` | Full-test accuracy and accuracy excluding panel IDs |
| `logs/`, `recovery/` | Training and retrieval logs, retries and archived partial work |

## Provenance

The code is released under Apache-2.0. The repository uses portions of the AgentRLOPD source snapshot at commit `9acaa88eb574414072e190bde718cb7cc689f8e1` and code from veRL, verl-agent, SkyRL and Search-R1. The model, question data and retrieval assets come from the upstream projects linked above, under their respective terms. [License](LICENSE) · [Notice](NOTICE) · [AgentRLOPD snapshot](https://gitservice.cstcloud.cn/sunqingshuai/AgentRLOPD) · [veRL](https://github.com/volcengine/verl) · [verl-agent](https://github.com/langfengQ/verl-agent) · [SkyRL](https://github.com/NovaSky-AI/SkyRL) · [Search-R1](https://github.com/PeterGriffinJin/Search-R1)
