# Mibot-RUA-Preview

Mibot-RUA is a closed-loop embodied coding agent for the [RoboDojo](https://robodojo-benchmark.com) benchmark. A frontier language model observes three RGB cameras and the robot's proprioceptive state, writes Python against a compact Robot SDK in a persistent session, and controls two ARX X5 arms without any weight training.

On each task, the agent explores public seed-0 development layouts to build structured text and code knowledge—a task brief, experiences, skills with cited evidence, and reusable Python geometry tools—then freezes a verified snapshot for evaluation on layouts of other seeds under the official step budget. Unexplored tasks read a cross-task general snapshot curated from the explored tasks' releases.

<p align="center"><img src="docs/assets/overview.gif" width="100%" alt="Figure 1: The three nested loops of Mibot-RUA"></p>

<p align="center"><sub><b>Figure 1.</b> Three nested loops: closed-loop Python perception and control within an episode, autonomous exploration with cited evidence across episodes, and cross-task curation for unexplored tasks.</sub></p>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/assets/rollout_make_toast_random.gif" width="100%" alt="make_toast_random"><br>
      <sub><code>make_toast_random</code> (3×)</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/assets/rollout_pack_objects_into_box_random.gif" width="100%" alt="pack_objects_into_box_random"><br>
      <sub><code>pack_objects_into_box_random</code> (3×)</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="docs/assets/rollout_plug_in_charger.gif" width="100%" alt="plug_in_charger"><br>
      <sub><code>plug_in_charger</code> (1×)</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/assets/rollout_organize_table.gif" width="100%" alt="organize_table"><br>
      <sub><code>organize_table</code> (2×)</sub>
    </td>
  </tr>
</table>

<p align="center"><sub>Seed-1 evaluation rollouts (head, left-wrist, and right-wrist RGB views).</sub></p>

## Official Result

RoboDojo official evaluation (November 2026, seed 3, 34 tasks across four dimensions, 1,700 episodes; [LeaderBoard](https://robodojo-benchmark.com/LeaderBoard)):

| Metric | Generalization | Precision | Long-Horizon | Memory | Average |
|---|---:|---:|---:|---:|---:|
| Success rate (%) | 69.83 | 73.50 | 77.00 | 97.00 | **79.33** |
| Score | 75.07 | 76.39 | 87.09 | 97.23 | **83.94** |

- Standard and `_random` variants on the 12 Generalization tasks reach 70.00% and 69.67% success.
- The official result does not include the Open dimension. The Open tasks are never explored and read only the general knowledge curated from the 34 explored tasks. In our own run with the released knowledge (seed 1, layouts 10–15 of each of the 8 Open tasks, 48 episodes), they reach a 70.83% success rate and a score of 72.92.

## Method Overview

- **Within an episode (`runtime/`, `episode.py`, `robot_service/`):** Observes three RGB cameras and arm state (never depth, camera parameters, or object poses), runs Python geometry and zero-step `dry_run=True` checks, executes IK-solved motions, and consolidates skills/tools with cited evidence in development.
- **Across episodes (`manager.py`, `replay.py`, `history.py`):** Picks the next seed-0 episode (`reset_same` with divergence-checked command replay, `switch_layout`, or `end` after an advisory review), curates periodically, freezes an evidence-verified release snapshot, and evaluates on seed-1/2 holdout layouts.
- **Across tasks (`knowledge/`, `general_campaign.py`, `freeze.py`):** Curates task-agnostic skills and tools from explored task releases for unexplored Open tasks.
- **Evaluation & isolation (`submission.py`, `holdout.py`, `pipeline.py`):** Runs model Python in a separate worker under an audit-hook guard and Linux Landlock (when supported); only development episodes return the official outcome/score, while evaluation episodes return neither. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for full details.

<details>
<summary><b>Loop diagrams and visual case studies (click to expand)</b></summary>

<br>

<p align="center"><img src="docs/assets/within_episode.png" width="100%" alt="One turn of the within-episode loop on insert_tubes"></p>

**Within an episode.** Observing, Python geometry, and `dry_run=True` checks consume zero control steps; only physical motion and `robot.hold` advance the simulation.

<p align="center"><img src="docs/assets/insert_tubes_overlays.jpg" width="78%" alt="Wrist-camera views of a held tube on insert_tubes"></p>

<p align="center">
  <img src="docs/assets/insert_tubes.gif" width="49%" alt="insert_tubes">
  <img src="docs/assets/pour_liquid_into_cup.gif" width="49%" alt="pour_liquid_into_cup">
</p>

<p align="center">
  <img src="docs/assets/rollout_sort_nesting_dolls_by_size_random.gif" width="60%" alt="sort_nesting_dolls_by_size_random">
</p>

**Case studies.** Top: ellipse fit on a held tube cap in `insert_tubes` before and after wrist tilt correction. Middle: `insert_tubes` (1×) and `pour_liquid_into_cup` (2×, using the free left wrist camera to observe the stream occluded from the head camera). Bottom: `sort_nesting_dolls_by_size_random` (2×).

<p align="center"><img src="docs/assets/across_episodes.png" width="100%" alt="Exploration across episodes on seed-0 layouts"></p>

**Across episodes.** Consolidation updates experiences, skills, tools, and the task brief after each seed-0 episode, followed by `plan_next_episode` (with divergence-checked command replay) and periodic curation.

<p align="center"><img src="docs/assets/knowledge.png" width="100%" alt="Knowledge tiers and the evidence check of a release snapshot"></p>

**Knowledge and release.** Knowledge has three tiers: episode recordings (L1: frames, commands, and experience records), task knowledge (L2: task brief, skills, and tools), and general knowledge (L3). Released knowledge comprises 289 skills and 65 tools across 34 tasks plus 38 general skills and 4 general tools; a release snapshot admits only active skills and tools whose cited frame or command is found in a recorded seed-0 run.

</details>

## Installation

**Requirements:** Linux with an NVIDIA GPU (~8–9 GB VRAM per simulator), a [RoboDojo](https://robodojo-benchmark.com/doc/) checkout with task assets/layouts (tested at commit `87c8315` with the 2026-12-01 assets), Python 3.11 (RoboDojo's conda env), `ffmpeg`, and an OpenAI Responses API endpoint (official results use `gpt-6-astra` at `reasoning_effort="xhigh"`). Export `OMNI_KIT_ACCEPT_EULA=YES` (NVIDIA Omniverse EULA) in the shell that runs the harness or the evaluation, so that Isaac Sim starts without a prompt.

```bash
cd /path/to/RoboDojo
git clone https://github.com/ffanyt/Mibot-RUA-Preview Mibot-RUA
cd Mibot-RUA
pip install -r requirements-dev.txt
python -m pytest mibot_rua/tests robot_service/tests   # offline suite: no GPU or API calls
```

Store API credentials outside the repository, one JSON file per endpoint, at `~/.config/robodojo/credentials/<name>.json` (`chmod 600`). The examples below use `~/.config/robodojo/credentials/openai.json`, which `--key-alias openai` selects:

```json
{"base_url": "https://api.openai.com/v1", "model": "gpt-6-astra", "reasoning_effort": "xhigh", "api_key": "sk-..."}
```

Validate with `python -m mibot_rua.run check-config --key-alias openai`. Commands that invoke the model incur API charges; pass `--dry-run` on `mibot_rua.run`, `general_campaign`, or `pipeline` commands to inspect the plan without API calls or simulation.

## Usage

`python -m mibot_rua <command>` dispatches to `mibot_rua.run`, `general_campaign` (`general`), `pipeline`, `freeze`, `probe`, `smoke`, and `report`.

### Evaluate with the released knowledge

The leaderboard snapshots (34 task archives + `general.tar.gz`, pinned by `submission/knowledge/eval.json`) are attached to the `knowledge-eval` GitHub release of [Mibot-RUA](https://github.com/ffanyt/Mibot-RUA-Preview):

```bash
python -m submission.export policy --out /path/to/RoboDojo/XPolicyLab/policy/Mibot_RUA \
    --knowledge submission/knowledge/eval.json --tag knowledge-eval
cd /path/to/RoboDojo/XPolicyLab/policy/Mibot_RUA
conda create -y -n mibot_rua_policy python=3.11
bash install.sh --policy-python "$(conda run -n mibot_rua_policy which python)" "$(conda run -n RoboDojo which python)"
bash download_checkpoint.sh eval 1 "$(conda run -n RoboDojo which python)"
export MIBOT_RUA_BASE_URL=<Responses API base URL> MIBOT_RUA_API_KEY=<key>
cd /path/to/RoboDojo
bash scripts/robodojo.sh eval --policy-dir XPolicyLab/policy/Mibot_RUA --task stack_bowls --ckpt eval \
    --policy-env mibot_rua_policy --action-type joint --seed 1 --eval-num native
```

The example uses seed 1. Seed 3 is the seed of RoboDojo's official evaluation; its layouts are not part of the public assets.

The leaderboard result was obtained with an earlier RoboDojo version; this repository has been updated to RoboDojo `87c8315`. See [submission/Mibot_RUA/README.md](submission/Mibot_RUA/README.md) for adapter configuration and restart semantics.

### Run all tasks (pipeline)

From the repository checkout, `mibot_rua.pipeline` runs per-task exploration across parallel GPU slots, builds the general snapshot once all selected tasks have release snapshots, and exports the XPolicyLab policy:

```bash
ROBODOJO=/path/to/RoboDojo
python -m mibot_rua.pipeline all --name all_tasks --key-alias openai --repo $ROBODOJO --gpus 0,1,2,3 \
    --out $ROBODOJO/XPolicyLab/policy/Mibot_RUA
python -m mibot_rua.pipeline status --name all_tasks     # inspect progress
python -m mibot_rua.pipeline stop   --name all_tasks     # pause cleanly after current episodes
```

Subcommands `explore`, `general`, and `package` can also run individually; re-running resumes unfinished tasks, `--tasks` selects a subset (e.g., across multiple machines), `--video-dir DIR` runs `video` first when `DIR/<task>.mp4` exists, and `--max-episodes N` caps episodes per task.

### Explore and package step by step

#### 1. Explore a single task

Freeze a source copy first (if Mibot-RUA is not cloned directly inside `/path/to/RoboDojo`, pass `--robodojo $ROBODOJO` to `freeze`), then run all campaign commands from the frozen copy:

```bash
ROBODOJO=/path/to/RoboDojo
python -m mibot_rua.freeze --name pour1 && cd ../Mibot-RUA-frozen-pour1
python -m mibot_rua.smoke --task pour_balls_into_vase --layout 0 --repo $ROBODOJO
python -m mibot_rua.run video   --task pour_balls_into_vase --campaign pour1 --key-alias openai --repo $ROBODOJO --video demo.mp4
python -m mibot_rua.run develop --task pour_balls_into_vase --campaign pour1 --key-alias openai --repo $ROBODOJO --max-episodes 20
python -m mibot_rua.run stop    --campaign pour1 --after-episode   # from another shell in the frozen copy
```

`--video` takes a local `.mp4` (`video_url(task)` in `mibot_rua/tasks.py` or `$ROBODOJO/task_demo/<name>.mp4`). When the agent ends development, release curation and holdout evaluation run automatically unless `--no-evaluate-on-end` is passed (or run `curate --release` and `evaluate --snapshot <id>` manually). Outputs live under `runs/<campaign>/`.

#### 2. Package the agent

Run `submission.export` from a clean repository checkout (not a frozen copy). Export task archives first, or include `general=<snapshot_dir>` once built:

```bash
RUNS=../Mibot-RUA-frozen-pour1/runs
python -m submission.export knowledge --ckpt mine --out ARCHIVES_DIR --pins pins.json \
    pour_balls_into_vase=$RUNS/pour1/knowledge/snapshots/<id> ... [general=<runs-root>/general1/knowledge/snapshots/<id>]
python -m submission.export policy --out $ROBODOJO/XPolicyLab/policy/Mibot_RUA --knowledge pins.json --tag <release-tag>
```

Upload `ARCHIVES_DIR/knowledge/mine/*.tar.gz` to `<release-tag>` on the repository configured in `RELEASE` of `submission/export.py`, or omit `--tag` and test locally with `MIBOT_RUA_ARTIFACTS_DIR=/absolute/path/to/ARCHIVES_DIR`.

#### 3. Build general knowledge for unexplored tasks

Install the packaged task snapshots into a policy folder (`MIBOT_RUA_ARTIFACTS_DIR=/abs/path/to/ARCHIVES_DIR bash download_checkpoint.sh mine`), then run from the repository checkout with absolute `POLICY` paths:

```bash
POLICY=/abs/path/to/XPolicyLab/policy/Mibot_RUA
python -m mibot_rua.general_campaign sources  --name general1 --release $POLICY/release.json --knowledge-root $POLICY/checkpoints/mibot-rua-knowledge-mine
python -m mibot_rua.general_campaign extract  --name general1 --key-alias openai
python -m mibot_rua.general_campaign curate   --name general1 --key-alias openai
python -m mibot_rua.general_campaign review   --name general1 --key-alias openai
python -m mibot_rua.general_campaign snapshot --name general1
```

## Repository Layout

```text
docs/                ARCHITECTURE.md and README visual assets (docs/assets/)
mibot_rua/           agent harness: CLI (run.py, __main__.py), campaigns (manager.py, pipeline.py),
                     episodes & replay (episode.py, replay.py), model loop & sandbox (runtime/),
                     knowledge & cross-task curation (knowledge/, general_campaign.py),
                     holdout & evaluator entry (holdout.py, holdout.json, submission.py), offline tests/
robot_service/       Isaac Sim / RoboDojo ARX X5 service, IK/trajectory adapter, local RPC, Robot SDK
submission/          XPolicyLab policy template (Mibot_RUA/), exporter (export.py), pins (knowledge/eval.json)
```

## Citation

If you use Mibot-RUA, please cite:

```bibtex
@software{xiaomi2026mibotrua,
  author = {Fan, Yutao and Kang, Li and Ni, Zhenyang and Yu, Jiwen and Zhou, Heng and Qin, Yiran and Kong, Tao},
  title  = {Xiaomi Mibot-RUA: A Harness for In-Loop Self-Improving Embodied Agents},
  year   = {2026},
  url    = {https://github.com/ffanyt/Mibot-RUA-Preview}
}
```

## License

Released under the [MIT License](LICENSE).
