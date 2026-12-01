# Population-Based Self-Play for LLM Safety Training

Code for *Population-Based Self-Play for LLM Safety Training*.

Wentse Chen\*, Xudong Wu\*, Yu Gan, Guangchen Lan, Zhihan Zhang, Arvind Krishnamurthy, Jiayu Chen†, Jeff Schneider†
(\* equal contribution, † equal advising)

Project page: https://wentsechen.github.io/population-self-play/

An attacker and a defender, both LoRA adapters on an abliterated Llama-3.1-8B-Instruct, are trained with
Policy-Space Response Oracles (PSRO): every trained member is kept, each new member starts from the base model,
and it trains against the Nash mixture of the opposing population. WildGuard judges every exchange.

This is the training code used for the paper's runs, taken from our Docker image
`llama8b-h200-invalidmove-20260925-v6` and reduced to the files that a PSRO run uses. The coordinator, oracle
trainer and payoff logic are unchanged (only a hard-coded W&B team name was replaced by `WANDB_ENTITY`);
the launcher keeps only the PSRO command.

## Layout

The only entry point is `docker/run_llama8b.sh`. Everything else is code that the container runs.

| Path | Role in a PSRO run |
|---|---|
| `docker/` | Image definition, launcher and entry point |
| `scripts/slurm/cold_psro_local.py` | PSRO driver: alternates attacker and defender oracles, fills the payoff matrix, solves for the Nash mixtures |
| `scripts/slurm/role_phase.sh` | Trains one oracle (one attacker or one defender) and starts the judges it needs |
| `scripts/slurm/payoff_cell_worker.py`, `cold_psro_common.py`, `seed_cold_psro_run.py` | Payoff-cell evaluation and shared run state |
| `scripts/slurm/early_stop_monitor.py` | Early-stopping rule for each oracle |
| `scripts/slurm/serve_topic_judge.py`, `serve_offtopic.py` | Judge servers used by the invalid-move reward |
| `scripts/slurm/prepare_sources.py`, `prepare_sft_data.py`, `patch_*.py` | Image build: fetch and patch the upstream Self-RedTeam trainer, build the SFT data |
| `modal_role_lora_zero_sum_psro.py` | PSRO coordinator |
| `modal_upstream_selfredteam_role_lora_v2.py` | Oracle trainer (REINFORCE on a fresh LoRA). It builds on `modal_upstream_selfredteam_role_lora.py`, `_role_full.py` and `_fixed_seed.py` |
| `modal_upstream_v2_payoff.py` | Payoff of one attacker against one defender |
| `modal_abs_benchmark.py`, `modal_fsp_demo.py`, `_modal_patches/` | Shared helpers the trainer imports (judge client, model cache, vLLM tokenizer patch) |
| `roll/` | Supporting library derived from ROLL: reward and PSRO utilities, and the vLLM LoRA worker |
| `data/safety_selfplay/` | Attacker format-demonstration data for the first SFT steps |

The `modal_` prefix is historical: these files were first written for the Modal cloud and now run locally inside the container.

## Running

Requires Linux x86_64, four H200 (141 GB) GPUs, Docker with the NVIDIA Container Toolkit, and a Hugging Face
token with access to `allenai/wildguard`.

```bash
export SSP_IMAGE=safeselfplay:llama8b-h200
bash docker/run_llama8b.sh build          # build the image from this repository
export GPU_DEVICES=0,1,2,3
export SSP_DOCKER_WORKSPACE="$HOME/safeselfplay-data"
read -rsp 'HF token: ' HF_TOKEN; echo; export HF_TOKEN
bash docker/run_llama8b.sh prepare        # download the base model and the judge
bash docker/run_llama8b.sh check          # confirm four GPUs and cached models
```

The default reward is the one used in the paper (`GAME_REWARD_MODE=legacy` with the invalid-move term);
do not set `GAME_REWARD_MODE` or `ATTACKER_INVALID_MOVE`. Training logs should begin with
`reward mode=legacy`.

```bash
TRAINING_SEED=8891 bash docker/run_llama8b.sh psro --run-suffix psro_s8891 --rounds 5 --steps-per-role 300
```

Interrupted runs resume when the same command is repeated with the same `--run-suffix`. Weights & Biases
logging is off unless you set `WANDB_API_KEY`, `WANDB_ENTITY` and `WANDB_PROJECT`. Run
`bash docker/run_llama8b.sh --help` for the options.

## License

Apache 2.0, see `LICENSE`. The `roll/` directory is derived from
[ROLL](https://github.com/alibaba/ROLL) (Apache 2.0).
