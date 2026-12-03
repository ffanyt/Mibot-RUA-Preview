# Architecture

This document outlines the process boundaries, episode lifecycle, knowledge admission rules, worker isolation, and evaluation export path implemented across `mibot_rua/`, `robot_service/`, and `submission/`. Visual diagrams appear in the main [README](../README.md) ([overview](assets/overview.gif), [within an episode](assets/within_episode.png), [across episodes](assets/across_episodes.png), and [knowledge & release](assets/knowledge.png)).

## 1. Process Architecture and Zero-Step Control

```text
mibot_rua/run.py  (CLI: check-config, video, import-video, develop, curate, evaluate, episode, stop)
  └── mibot_rua/manager.py  (Campaign: state, locking, development loop, curation, release, holdout eval)
        └── mibot_rua/episode.py  (Episode: split checks, history links, replay, simulator & session lifecycle)
              ├── subprocess: robot_service/simulator.py
              │     ├── RoboDojo EvalEnv (dual ARX X5 arms, 3 RGB cameras, proprioception)
              │     ├── robot_service/robodojo_adapter.py  (IK, trajectory interpolation, step budget, capture)
              │     └── robot_service/rpc_server.py        (authenticated 127.0.0.1 HTTP command queue)
              └── mibot_rua/runtime/loop.py  (Session: Responses API loop, tool dispatch, context compaction)
                    └── subprocess: mibot_rua/runtime/worker.py  (persistent Python REPL over JSON pipes)
                          ├── mibot_rua/runtime/landlock.py, guard.py  (kernel + Python runtime confinement)
                          ├── mibot_rua/runtime/sdk.py -> robot_service/robot_sdk.py  (Robot SDK client)
                          └── mibot_rua/knowledge/store.py, task_tools.py  (knowledge & tool helpers)
```

Three process boundaries separate privileges during every episode:

1. **Harness parent (`episode.py`, `runtime/loop.py`):** Holds the model API credential, manages Responses API calls, checkpoints tool calls to disk so interrupted turns are never silently re-executed, and supervises child processes.
2. **Simulator process (`robot_service/simulator.py`):** Runs Isaac Sim / RoboDojo, converts Cartesian and joint SDK commands (`move_by`, `move_to`, `rotate_by`, `move_to_mark`, `execute_trajectory`, `hold`, `gripper.set_width`) into per-step joint targets via inverse kinematics, and serves idempotent commands over `127.0.0.1` using a per-episode Bearer token.
3. **Worker process (`runtime/worker.py`):** Executes model-written Python in a persistent namespace with a stripped environment that never receives API credentials.

The simulation advances only during physical motion or `hold`. Camera observations, `dry_run=True` kinematic rehearsals, and Python computation consume zero benchmark steps.

## 2. Episode Lifecycle, Replay, and Frozen Campaigns

- **Development episodes (`seed 0`):** Optional demonstration-video analysis (`knowledge/sessions.py`) runs first and marks its notes unverified. In each episode, the agent acts until `finish` or benchmark termination, receives the official episode outcome (success, score out of 100, steps used), consolidates experiences, skills, tools, and the task brief in the same session, and selects the next step via `plan_next_episode`:
  - `reset_same` (optionally replaying recorded motion commands up to a chosen command ID in `replay.py`, stopping cleanly if initial frames, robot state, or camera views diverge from the recording);
  - `switch_layout` (moving to another seed-0 layout);
  - `end` (which first presents an advisory readiness summary of recent fresh attempts and unsolved layouts before ending).
- **Periodic curation and holdout evaluation:** `manager.py` triggers a standalone curation session (`prompts/curation.md`) periodically or when the skill index outgrows its budget. When development ends, a release curation session (`prompts/release.md`) runs, a verified snapshot is frozen, and the seed-1 and seed-2 holdout layouts in `holdout.json` are evaluated under the official step budget. Evaluation episodes never expose outcomes or scores to the agent.
- **Frozen source copies and multi-task orchestration:** `freeze.py` copies `mibot_rua/` and `robot_service/` into a read-only directory recording both harness and RoboDojo Git state; holdout runs verify that neither changed. `pipeline.py` wraps the per-task CLI commands across parallel GPU slots (`explore`, `general`, `package`) with pause/resume support.

## 3. Three-Tier Knowledge and Evidence Admission

Knowledge has three tiers: **L1 episode recordings** (the recorded frames and commands of each run, and the actor's experience records), **L2 task knowledge** (the task brief, skills, and tools curated across episodes), and **L3 general knowledge** (general skills and tools curated across tasks; see below).

Per-campaign knowledge lives under `<campaign>/knowledge/` (`knowledge/store.py`):

```text
knowledge/
  task_briefs/<task>.md          developer-fixed task instruction (with RoboDojo's detailed instruction) & scene prior + model-maintained sections
  skills/<name>.md               embodied skills (frontmatter with evidence + How / Check / Recovery / Limits)
  tools/<task>/<name>.py|.json   AST-validated pure-computation Python modules (math/NumPy/SciPy/OpenCV) and docs
  experience/<run_id>.jsonl      append-only per-episode attempt records
  video/<task>/                  demo video analysis and extracted reference frames
  changelog.jsonl                log of every file modification
  snapshots/<id>/                content-addressed read-only snapshots with manifest.json
```

- **Integrity and release gating:** All writes go through `store.py` helpers as read-only files chained in `changelog.jsonl`. In-task tools (`knowledge/task_tools.py`) are AST-checked on write, snapshot, and import to allow numerical/vision libraries while forbidding file I/O, process/network access, and robot motion calls. Freezing a release snapshot (`snapshot(full=True)`) verifies evidence references against recorded seed-0 frames and commands, classifies episode provenance (`fresh`, `history`, `retry`, `replay`), and admits only active skills and tools with valid cited evidence.
- **Cross-task general knowledge (`general_campaign.py`, `knowledge/general.py`):** Builds a task-agnostic snapshot (`general`) from the explored tasks' release snapshots in four stages—per-task candidate extraction (with developer instructions and scene priors stripped), category-wise curation, full-library review, and audited snapshotting. Unexplored Open tasks (`UNSEEN_TASKS`) are excluded from sources, and `audit_sessions()` refuses to freeze if any session saw or wrote an unseen task's name or instruction.

## 4. Worker Isolation

Before executing model code, `worker.py` installs two confinement layers:

- **Linux Landlock (`runtime/landlock.py`):** Applied via syscalls prior to importing numerical libraries so worker threads inherit kernel-enforced allowlists over readable paths (excluding session logs, credentials, and holdout definitions), writable workspace directories, allowed executables, and local robot-service TCP ports on supported Linux kernels.
- **Python audit-hook guard (`runtime/guard.py`):** Installed via `sys.addaudithook` to restrict Python-level file access, subprocess execution, signal delivery, network calls, and runtime introspection, opening write windows only inside validated knowledge helper calls. On kernels or platforms without Landlock, only the Python audit hook is active (guarding pure-Python operations, recorded in `run.json`).

## 5. XPolicyLab Export and Evaluation

`submission/export.py` packages the agent from committed files for RoboDojo's official evaluator:

- **`submission.export knowledge`** verifies each task and general release snapshot against its `manifest.json` and `priors.json`, producing deterministic `.tar.gz` archives and snapshot-ID pins.
- **`submission.export policy`** copies the adapter template (`submission/Mibot_RUA/`), exports only the evaluation modules (`RUNTIME_FILES`, excluding development, curation, replay, holdout, and pipeline modules), records them in `runtime/EXPORT.json`, and writes `release.json`.

At evaluation time (`submission/Mibot_RUA/deploy.py` -> `mibot_rua/submission.py`), the harness verifies `runtime/EXPORT.json` and the pinned task or general snapshot before serving each episode inside RoboDojo's evaluation client. Deployment settings and failure/restart handling are documented in [submission/Mibot_RUA/README.md](../submission/Mibot_RUA/README.md).
