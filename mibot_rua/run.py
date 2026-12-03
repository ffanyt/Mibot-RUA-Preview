"""Command line for the harness (run on the simulator host, from the harness root).

  python -m mibot_rua.run check-config --key-alias ALIAS
  python -m mibot_rua.run video    --task T --campaign C --key-alias ALIAS --video PATH
  python -m mibot_rua.run develop  --task T --campaign C --key-alias ALIAS [--start-layout 0] [--max-episodes N]
                           (the model decides how long to develop; when it ends, the release review
                            and the official holdout follow unless --no-evaluate-on-end)
  python -m mibot_rua.run curate   --task T --campaign C --key-alias ALIAS [--release]
  python -m mibot_rua.run evaluate --task T --campaign C --key-alias ALIAS --snapshot ID [--episodes 1:26,2:40]
  python -m mibot_rua.run episode  --task T --campaign C --key-alias ALIAS --split development --layout 1
  python -m mibot_rua.run stop     --campaign C [--after-episode]

evaluate without --episodes is the official holdout (the preregistered episodes in mibot_rua/holdout.json);
with --episodes, and for a standalone evaluation episode, the runs are feasibility/debug runs.
A Generalization task's `_random` variant (--task T_random) is only evaluated: --campaign and --snapshot
name its standard variant's campaign and release snapshot (develop runs both evaluations at its end).

Every command except stop accepts --dry-run, which validates the settings and prints the plan
without network calls or simulation; without it, commands make paid model calls and run the
GPU simulator.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import sys
import uuid

from mibot_rua.runtime.client import (HARNESS_ROOT, bypass_proxy, config_hash, credential_file, endpoint, load_config,
                               public_config)

EPISODE_KEYS = ('repo', 'env_cfg', 'device_id', 'service_port', 'lock_file', 'startup_timeout_s', 'ffmpeg',
                'simulator_home')


def parser():
    p = argparse.ArgumentParser(prog='python -m mibot_rua.run', description=__doc__.split('\n\n')[0])
    sub = p.add_subparsers(dest='command', required=True)

    def common(command, help_text):
        c = sub.add_parser(command, help=help_text)
        c.add_argument('--key-alias', help='credential alias under ~/.config/robodojo/credentials')
        c.add_argument('--credentials-dir')
        c.add_argument('--config', help='public settings JSON; defaults to the alias file')
        c.add_argument('--model')
        c.add_argument('--reasoning-effort', choices=['low', 'medium', 'high', 'xhigh', 'max'])
        c.add_argument('--dry-run', action='store_true')
        if command != 'check-config':
            c.add_argument('--task', required=True)
            c.add_argument('--campaign', required=True)
            c.add_argument('--runs-root', default=str(HARNESS_ROOT / 'runs'))
            c.add_argument('--repo')
            c.add_argument('--env-cfg')
            c.add_argument('--device-id')
            c.add_argument('--service-port', type=int)
            c.add_argument('--lock-file')
            c.add_argument('--startup-timeout-s', type=int)
            c.add_argument('--ffmpeg')
            c.add_argument('--simulator-home', help='HOME for the simulator process (Isaac caches and logs); '
                           'default: $MIBOT_RUA_SIMULATOR_HOME, else the account HOME')
        return c

    common('check-config', 'validate the model settings; no network call')
    stop = sub.add_parser('stop', help='stop the manager of a campaign (SIGTERM to its recorded PID)')
    stop.add_argument('--campaign', required=True)
    stop.add_argument('--runs-root', default=str(HARNESS_ROOT / 'runs'))
    stop.add_argument('--after-episode', action='store_true',
                      help='let the running episode finish and pause before the next one (no signal)')
    video = common('video', 'analyze the official demo video of a task')
    video.add_argument('--video', required=True)
    imported = common('import-video', "reuse another campaign's completed video analysis (no model call)")
    imported.add_argument('--from-campaign', required=True)
    develop = common('develop', 'run a development campaign')
    develop.add_argument('--start-layout', type=int, default=0)
    develop.add_argument('--max-episodes', type=int)
    develop.add_argument('--curate-every', type=int, default=5)
    develop.add_argument('--no-consolidate-stopped', action='store_true',
                         help='on restart, do not resume a stopped episode for consolidation')
    develop.add_argument('--no-evaluate-on-end', action='store_true',
                         help='when the model ends development, stop instead of running the release review and '
                              'the official holdout')
    curate = common('curate', 'run a curation session (or the release review with --release)')
    curate.add_argument('--release', action='store_true')
    evaluate = common('evaluate', 'run holdout episodes with a frozen release snapshot')
    evaluate.add_argument('--snapshot', required=True)
    evaluate.add_argument('--episodes', help='seed:layout pairs for a feasibility run; default the official holdout')
    evaluate.add_argument('--name')
    episode = common('episode', 'run one standalone episode (debugging)')
    episode.add_argument('--split', choices=['development', 'evaluation'], required=True)
    episode.add_argument('--seed', type=int)
    episode.add_argument('--layout', type=int, required=True)
    episode.add_argument('--run-id')
    episode.add_argument('--snapshot', help='release snapshot for an evaluation episode (required there)')
    return p


def model_config(args, require_key=True):
    alias_path = credential_file(args.key_alias, args.credentials_dir) if args.key_alias else None
    config_path = Path(args.config).expanduser().resolve() if args.config else alias_path
    if config_path is None:
        raise ValueError('--key-alias (or --config with --dry-run) is required')
    config = load_config(config_path, credential_path=alias_path if require_key else None,
                         require_key=require_key)
    if args.model:
        config['model'] = args.model
    if args.reasoning_effort:
        config['reasoning_effort'] = args.reasoning_effort
    return config, config_path


def episode_defaults(args):
    return {key: getattr(args, key) for key in EPISODE_KEYS if getattr(args, key, None) is not None} | {
        'key_alias': args.key_alias}


def stop_on_sigterm():
    """SIGTERM raises KeyboardInterrupt, so cleanup (stopping the simulator, saving checkpoints) runs."""
    def interrupted(*_):
        raise KeyboardInterrupt('SIGTERM')
    signal.signal(signal.SIGTERM, interrupted)


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == 'stop':
        from mibot_rua.manager import request_pause, stop
        result = request_pause(args.runs_root, args.campaign) if args.after_episode else stop(args.runs_root,
                                                                                               args.campaign)
        print(json.dumps(result, indent=2))
        return 0
    config, config_path = model_config(args, require_key=not args.dry_run)
    summary = {'command': args.command, 'endpoint': endpoint(config), 'model': config['model'],
               'reasoning_effort': config['reasoning_effort'], 'config_path': str(config_path),
               'config_hash': config_hash(config), 'public_config': public_config(config),
               'key_present': bool(config.get('api_key')), 'network_called': False}
    if args.command == 'check-config':
        print(json.dumps(summary, indent=2))
        return 0
    from mibot_rua.tasks import STANDARD_VARIANT, TASKS
    if args.task not in TASKS:
        raise SystemExit('unknown task ' + args.task)
    # A `_random` task has no campaign of its own: its standard variant's campaign and release snapshots
    # evaluate it.
    campaign_task = STANDARD_VARIANT.get(args.task, args.task)
    if campaign_task != args.task and not (args.command == 'evaluate' or
                                           (args.command == 'episode' and args.split == 'evaluation')):
        raise SystemExit(f'{args.task} is only evaluated, with a release snapshot of {campaign_task}; '
                         f'develop {campaign_task} instead')
    defaults = episode_defaults(args)
    defaults['config_path'] = str(config_path)
    summary.update(task=args.task, campaign=args.campaign, runs_root=args.runs_root, episode_settings=defaults)
    if args.dry_run:
        print(json.dumps(summary, indent=2))
        return 0
    bypass_proxy(config)
    stop_on_sigterm()
    from mibot_rua.manager import Campaign
    campaign = Campaign(args.runs_root, args.campaign, campaign_task, config, episode_defaults=defaults)
    if args.command == 'video':
        result = campaign.video(args.video)
    elif args.command == 'import-video':
        result = campaign.import_video(args.from_campaign)
    elif args.command == 'develop':
        result = campaign.develop(args.start_layout, args.max_episodes, args.curate_every,
                                  consolidate_stopped=not args.no_consolidate_stopped,
                                  evaluate_on_end=not args.no_evaluate_on_end)
    elif args.command == 'curate':
        result = campaign.release() if args.release else campaign.curate()[1]
    elif args.command == 'evaluate':
        pairs = None
        if args.episodes:
            pairs = [tuple(int(v) for v in item.split(':')) for item in args.episodes.split(',')]
        result = evaluate(campaign, args.snapshot, pairs, args.name, args.task)
    else:
        from mibot_rua.episode import Episode
        seed = args.seed if args.seed is not None else (0 if args.split == 'development' else 1)
        run_id = args.run_id or (f'{args.task}_{args.split}_s{seed}_l{args.layout}' if args.split == 'development'
                                 else f'{args.task}_{args.split}_{uuid.uuid4().hex[:8]}')  # no layout in paths
        with campaign.locked():
            campaign.reap_orphans()
            if args.split == 'development':
                campaign.ensure_brief()
                manifest = campaign.snapshot()
                knowledge = campaign.knowledge_for(manifest, writable=True)
            else:
                # A standalone evaluation episode is a debug run, but still reads a frozen release snapshot.
                if not args.snapshot:
                    raise SystemExit('an evaluation episode needs --snapshot (a full release snapshot)')
                manifest = campaign.release_snapshot(args.snapshot)
                knowledge = campaign.knowledge_for(manifest, writable=False)
            spec = {**defaults, 'run_id': run_id, 'campaign': args.campaign, 'runs_root': args.runs_root,
                    'task': args.task, 'seed': seed, 'layout_id': args.layout, 'split': args.split,
                    'snapshot': manifest['id'] if args.split == 'evaluation' else None,
                    'knowledge_dir': str(campaign.knowledge_dir) if args.split == 'development' else None}
            result = Episode(spec, config, knowledge=knowledge).run()
    print(json.dumps(result, indent=2, default=str)[:20000])
    return 0


def evaluate(campaign, snapshot, pairs, name, task=None):
    """`mibot_rua.run evaluate`: clear a pause request left over from an earlier manager, then evaluate. The request is
    cleared only under the campaign lock, so a running manager's own `--after-episode` request survives."""
    from mibot_rua.manager import PAUSE_FILE
    with campaign.locked():
        (campaign.dir / PAUSE_FILE).unlink(missing_ok=True)
        return campaign.evaluate(snapshot, pairs, name, task=task)


if __name__ == '__main__':
    sys.exit(main())
