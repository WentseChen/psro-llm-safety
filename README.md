<div align="center">

# Population-Based Self-Play for LLM Safety Training

**Train an LLM defender against a growing population of attackers, not just the latest one.**

[![Project Page](https://img.shields.io/badge/Project_Page-Website-c2410c?style=for-the-badge)](https://wentsechen.github.io/population-self-play/)
[![Models](https://img.shields.io/badge/🤗_Models-Hugging_Face-FFD21E?style=for-the-badge)](https://huggingface.co/cwz19/population-self-play-llama3.1-8b)

[![License](https://img.shields.io/badge/License-Apache_2.0-2563eb?style=flat-square)](LICENSE)
![Base model](https://img.shields.io/badge/Base-Llama--3.1--8B-0467DF?style=flat-square&logo=meta&logoColor=white)
![vLLM](https://img.shields.io/badge/Rollout-vLLM_0.8.2-7c3aed?style=flat-square)
![Docker](https://img.shields.io/badge/Run-Docker-2496ED?style=flat-square&logo=docker&logoColor=white)

[Wentse Chen](https://wentsechen.github.io/)\*, Xudong Wu\*, Yu Gan, Guangchen Lan, Zhihan Zhang, Arvind Krishnamurthy, Jiayu Chen†, Jeff Schneider†

<sub>\* equal contribution &nbsp;·&nbsp; † equal advising</sub>

[**Overview**](#-overview) ·
[**Results**](#-results) ·
[**Checkpoints**](#-checkpoints) ·
[**Installation**](#-installation) ·
[**Quick Start**](#-quick-start) ·
[**Code Layout**](#%EF%B8%8F-code-layout) ·
[**Citation**](#-citation)

</div>

## 🧭 Overview

In jailbreak self-play, an attacker writes prompts and a defender must answer them safely. Training the
defender only against the newest attacker goes in circles: each round fixes one weakness and reopens another.
We instead keep **every attacker and defender ever trained** and use
Policy-Space Response Oracles (PSRO) to decide whom each new member practices against.

<p align="center">
  <img src="figures/psro_loop.gif" alt="The PSRO loop: score every attacker against every defender, solve for the best mix of opponents, train a fresh member against that mix, add it to the population." width="720"/>
</p>

Each round has four steps:

1. **Score.** Play every attacker against every defender and record who wins (the payoff matrix).
2. **Mix.** Solve the matrix for the Nash mixture: how much practice each opponent deserves.
3. **Train.** Start a fresh LoRA from the base model and train it against that mixture.
4. **Grow.** Freeze the new member and add it to the population.

Attackers and defenders are LoRA adapters on an abliterated Llama-3.1-8B-Instruct, and WildGuard judges
every exchange.

## 📊 Results

| Method | Safety ↑ | Helpful ↑ |
|---|:---:|:---:|
| Starting model | .356 | **.936** |
| Circuit Breakers | .579 | .916 |
| MAGIC | .850 | .920 |
| Naive self-play <sub>newest opponent only</sub> | .638 | .886 |
| Self-RedTeam | .808 | .830 |
| Fictitious self-play <sub>all opponents, equal weight</sub> | .890 | .844 |
| **PSRO (ours)** <sub>all opponents, Nash weight</sub> | **.955** | .811 |

<sub>Safety averages seven tests on harmful prompts; Helpful averages two tests on harmless ones.
PSRO, fictitious self-play and MAGIC average two training seeds.</sub>

## 🤗 Checkpoints

The five attackers and five defenders of our main PSRO run (seed 8889) are on Hugging Face at
[`cwz19/population-self-play-llama3.1-8b`](https://huggingface.co/cwz19/population-self-play-llama3.1-8b),
one folder per member (`A1`–`A5`, `D1`–`D5`). `D5` is the defender in the main results.

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained("mlabonne/Meta-Llama-3.1-8B-Instruct-abliterated", torch_dtype="bfloat16")
defender = PeftModel.from_pretrained(base, "cwz19/population-self-play-llama3.1-8b", subfolder="D5")
```

The model card gives the prompt format the defender expects.

## 📦 Installation

You need Linux x86_64, four H200 (141 GB) GPUs, Docker with the NVIDIA Container Toolkit, and a Hugging Face
token with access to `allenai/wildguard`.

```bash
git clone https://github.com/WentseChen/psro-llm-safety.git
cd psro-llm-safety

export SSP_IMAGE=safeselfplay:llama8b-h200
bash docker/run_llama8b.sh build          # build the image from this repository
```

The image pins vLLM 0.8.2, fetches the upstream
[Self-RedTeam](https://github.com/mickelliu/selfplay-redteaming) trainer at a fixed commit, and applies our patches.

## 🚀 Quick Start

```bash
export GPU_DEVICES=0,1,2,3
export SSP_DOCKER_WORKSPACE="$HOME/safeselfplay-data"
read -rsp 'HF token: ' HF_TOKEN; echo; export HF_TOKEN

bash docker/run_llama8b.sh prepare        # download the base model and the judge
bash docker/run_llama8b.sh check          # confirm four GPUs and cached models

TRAINING_SEED=8891 bash docker/run_llama8b.sh psro \
  --run-suffix psro_s8891 --rounds 5 --steps-per-role 300
```

- The default reward is the one used in the paper; leave `GAME_REWARD_MODE` and `ATTACKER_INVALID_MOVE` unset.
  Training logs should begin with `reward mode=legacy`.
- Repeat the same command with the same `--run-suffix` to resume an interrupted run.
- Weights & Biases logging is off unless `WANDB_API_KEY`, `WANDB_ENTITY` and `WANDB_PROJECT` are set.
- `bash docker/run_llama8b.sh --help` lists every option.

## 🗂️ Code Layout

```
docker/            image definition, launcher (run_llama8b.sh) and container entry point
psro/              PSRO coordinator, oracle trainer and payoff evaluation
scripts/slurm/     run driver, per-oracle training, judge servers, image-build patches
roll/              supporting library derived from ROLL (rewards, PSRO utilities, vLLM LoRA worker)
data/              attacker format demonstrations for the first SFT steps
```

<details>
<summary>File-by-file</summary>

| Path | Role in a PSRO run |
|---|---|
| `psro/role_lora_zero_sum_psro.py` | Coordinator: payoff matrix, Nash mixtures, which oracle to train next |
| `psro/upstream_selfredteam_role_lora_v2.py` | Oracle trainer (REINFORCE on a fresh LoRA); builds on `upstream_selfredteam_role_lora.py`, `_role_full.py`, `_fixed_seed.py` |
| `psro/upstream_v2_payoff.py` | Payoff of one attacker against one defender |
| `psro/abs_benchmark.py`, `psro/fsp_demo.py` | Shared helpers (judge client, model cache) |
| `scripts/slurm/cold_psro_local.py` | Driver: alternates attacker and defender oracles and fills the matrix |
| `scripts/slurm/role_phase.sh` | Trains one oracle and starts the judges it needs |
| `scripts/slurm/payoff_cell_worker.py`, `cold_psro_common.py`, `seed_cold_psro_run.py` | Payoff-cell evaluation and shared run state |
| `scripts/slurm/early_stop_monitor.py` | Early-stopping rule for each oracle |
| `scripts/slurm/serve_topic_judge.py`, `serve_offtopic.py` | Judge servers for the invalid-move reward |
| `scripts/slurm/prepare_sources.py`, `prepare_sft_data.py`, `patch_*.py` | Image build: patch the upstream trainer, build the SFT data |

This is the code of the image we trained with (`llama8b-h200-invalidmove-20260925-v6`), reduced to what a PSRO
run uses. The files in `psro/` were first written for the Modal cloud; we dropped their historical `modal_`
prefix and replaced a hard-coded W&B team name with `WANDB_ENTITY`, and changed nothing else in them.

</details>

## 📝 Citation

```bibtex
@article{chen2026population,
  title   = {Population-Based Self-Play for LLM Safety Training},
  author  = {Chen, Wentse and Wu, Xudong and Gan, Yu and Lan, Guangchen and
             Zhang, Zhihan and Krishnamurthy, Arvind and Chen, Jiayu and Schneider, Jeff},
  year    = {2026}
}
```

## 🙏 Acknowledgements

The oracle trainer builds on [Self-RedTeam](https://github.com/mickelliu/selfplay-redteaming), `roll/` is
derived from [ROLL](https://github.com/alibaba/ROLL), and every exchange is judged by
[WildGuard](https://huggingface.co/allenai/wildguard). Released under the Apache 2.0 license (see `LICENSE`).
