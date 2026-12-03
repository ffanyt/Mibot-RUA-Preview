"""Scripted smoke test of the harness on the real simulator, with no model calls.

A local stand-in for the Responses gateway plays a fixed script through the full
harness (worker, guard, knowledge helpers, consolidation, replay):

  episode 1 (development): observe, small safe motions of both arms and grippers,
            log an experience, finish, write a skill with evidence, then
            plan_next_episode(reset_same, replay_to=<last motion>)
  episode 2: the harness replays episode 1's motions and compares state and RGB;
            then observe, finish and end (confirmed after the readiness review).

The report lists replay differences per command, used to calibrate the replay
tolerances. It needs the GPU simulator, but no API key and no paid calls:

  python -m mibot_rua.smoke --task pour_balls_into_vase --layout 0 [--dry-run]
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

from mibot_rua.runtime.client import DEFAULTS, HARNESS_ROOT

SKILL = """---
when: Smoke test only; not a real skill.
type: strategy
tasks: []
---
## How
Move each arm up and down by 1 cm.
## How to check
Both action reports say reached.
## Failure signals and recovery
Any partial report.
## Limits
Written by the scripted smoke test.
"""


def script():
    """Dev-session steps; callables receive the request payload."""
    from mibot_rua.tests.scripted_model import call, python, response

    motions = python(
        'left, right = robot.arm("left"), robot.arm("right")\n'
        'reports = [left.move_by(dz_m=0.01), left.move_by(dz_m=-0.01), right.move_by(dz_m=0.01),\n'
        '           right.move_by(dz_m=-0.01), left.gripper.set_width(0.06), left.gripper.open()]\n'
        'last = reports[-1]\n'
        'display(last, cameras=["cam_head"])', 120)
    state = {}

    def decide(payload):
        text = next(item['output'] for item in payload['input']
                    if item.get('type') == 'function_call_output' and item.get('call_id') == motions['call_id'])
        state['replay_to'] = re.findall(r'#\d+ ([0-9a-f]{8}) ', text)[-1]
        return response(call('plan_next_episode', decision='reset_same', layout_id=None,
                             replay_to=state['replay_to'], handoff='Smoke test: replay the motions.'))

    first = [
        response(call('observe', cameras=None)),
        response(motions),
        response(python('log_experience("Smoke motions ran.", "success")', 30)),
        response(call('finish', summary='Smoke motions.', self_assessment='unclear')),
        response(python(f'print(write_skill("smoke.up-down", {SKILL!r}, "smoke test"))\n'
                        'print(add_evidence("smoke.up-down", "effective", last["command_id"]))', 60)),
        decide,
    ]
    second = [
        response(call('observe', cameras=None)),
        response(call('finish', summary='Replay checked.', self_assessment='unclear')),
        response(python('retire_skill("smoke.up-down", "smoke test cleanup")', 30)),
        # The first end gets the readiness review; the second confirms it.
        response(call('plan_next_episode', decision='end', layout_id=None, replay_to=None, handoff='Smoke done.')),
        response(call('plan_next_episode', decision='end', layout_id=None, replay_to=None, handoff='Smoke done.')),
    ]
    return first + second


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--task', default='pour_balls_into_vase')
    parser.add_argument('--layout', type=int, default=0)
    parser.add_argument('--campaign', default='smoke_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S'))
    parser.add_argument('--runs-root', default=str(HARNESS_ROOT / 'runs'))
    for name in ('repo', 'env_cfg', 'device_id', 'lock_file', 'ffmpeg', 'simulator_home'):
        parser.add_argument('--' + name.replace('_', '-'))
    parser.add_argument('--startup-timeout-s', type=int)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--fake-simulator', action='store_true', help=argparse.SUPPRESS)  # offline self-test
    args = parser.parse_args(argv)
    defaults = {key: getattr(args, key) for key in ('repo', 'env_cfg', 'device_id', 'lock_file', 'ffmpeg',
                                                     'simulator_home', 'startup_timeout_s')
                if getattr(args, key) is not None}
    if args.fake_simulator:
        defaults['simulator'] = [sys.executable, '-m', 'mibot_rua.tests.fake_sim']
    plan = {'task': args.task, 'layout': args.layout, 'campaign': args.campaign, 'runs_root': args.runs_root,
            'episode_settings': defaults, 'model_calls': 'none (local script)'}
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    from mibot_rua.run import stop_on_sigterm
    stop_on_sigterm()
    from mibot_rua.manager import Campaign
    from mibot_rua.tests.fake_gateway import FakeGateway
    from mibot_rua.tests.scripted_model import ScriptedModel
    model = ScriptedModel(script())
    with FakeGateway(model) as gateway:
        config = dict(DEFAULTS, base_url=gateway.base_url, api_key='sk-local-smoke-no-network', api_retries=0,
                      reasoning_effort=None)
        campaign = Campaign(args.runs_root, args.campaign, args.task, config,
                            episode_defaults={**defaults, 'model_api_waits_s': ()})
        state = campaign.develop(start_layout=args.layout, max_episodes=2, curate_every=100)
    report = {'plan': plan, 'status': state['status'], 'episodes': state['episodes'], 'requests': len(model.payloads)}
    second = Path(args.runs_root) / args.campaign / state['episodes'][-1]['run_id'] / 'run.json'
    if second.is_file():
        report['replay'] = json.loads(second.read_text()).get('replay')
    path = Path(args.runs_root) / args.campaign / 'smoke_report.json'
    path.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({'report': str(path), 'status': state['status'],
                      'replay': {k: (report.get('replay') or {}).get(k) for k in ('planned', 'replayed', 'stopped',
                                                                                  'reason')}}, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
