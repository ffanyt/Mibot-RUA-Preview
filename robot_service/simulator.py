"""Start the unmodified official evaluator, replacing only its policy transport."""
import importlib
import json
import os
from pathlib import Path
import queue
import secrets
import sys
import time
import traceback

ROOT = Path(os.environ['ROBODOJO_ROOT'])
OUT = Path(os.environ['ROBOT_RUN_DIR'])
os.chdir(ROOT)
sys.path[:0] = [str(ROOT), str(ROOT / 'XPolicyLab')]
namespace = importlib.import_module('src.eval_client.main').__dict__
import src.eval_client.eval_env as eval_module
from robodojo_adapter import RoboDojoAdapter
from rpc_server import CommandServer
from evidence import EvidenceQueryError
from task_catalog import select_layout
from env.seed_manager.seed_manager import SeedManager

# Select one native layout without rewriting its JSON, task logic or scoring.
if 'ROBOT_LAYOUT_ID' in os.environ:
    native_init_eval = SeedManager.init_eval
    def init_selected_layout(self, *args, **kwargs):
        native_init_eval(self, *args, **kwargs)
        select_layout(self, int(os.environ['ROBOT_LAYOUT_ID']), os.environ['ROBOT_LAYOUT_SHA256'])
    SeedManager.init_eval = init_selected_layout


def close_attempt(env):
    """The evaluator's end-of-episode check, for an episode that did not end by itself."""
    if not env.end_flag[0]:
        env.success[0] = False
        env.is_episode_end()


def record_attempt(env, path):
    """Score the attempt the moment it ends (development only).

    The robot can no longer move, so this is the state the evaluator would score at the stop; the stop then
    skips the check (end_flag is set) and the evaluator reuses the score cached here. The score follows
    eval_env.run_eval: 1 for success, else the task's partial credit.
    """
    try:
        close_attempt(env)
        score = 1.0 if env.success[0] else (env.reward_manager.get_score()[0] / 100.0
                                            if hasattr(env, 'get_score') else 0.0)
        result = {'benchmark_success': bool(env.success[0]), 'score': float(score),
                  'unstable': 0 in getattr(env, 'unstable_envs', ()), 'physical_steps': int(env.take_action_cnt[0])}
    except Exception:
        error = traceback.format_exc()
        with (OUT / 'service_errors.log').open('a') as f: f.write(error)
        result = {'error': error.strip().splitlines()[-1]}
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(result))
    temp.replace(path)


class NoTransport:
    def __init__(self, *args, **kwargs): pass
    def call(self, *args, **kwargs): return None
    def close(self): pass


def episode(env):
    if 'ROBOT_LAYOUT_ID' in os.environ and env.env_seeds != [int(os.environ['ROBOT_LAYOUT_ID'])]:
        raise RuntimeError('Actual evaluator layout does not match the requested input')
    adapter = RoboDojoAdapter(env, OUT / 'recording')
    token = secrets.token_urlsafe(32)
    server = CommandServer(token)
    url = server.start()
    adapter.capture()
    (OUT / 'robot_description.json').write_text(json.dumps(adapter.describe(), indent=2))
    connection = OUT / 'connection.json'
    temp = OUT / 'connection.tmp'
    temp.write_text(json.dumps({'url': url, 'token': token, 'episode_id': OUT.name}))
    temp.chmod(0o600)
    temp.replace(connection)
    print('ROBOT_SERVICE_READY', flush=True)
    last_request = time.monotonic()
    attempt_path = OUT / 'attempt_result.json' if os.environ.get('ROBOT_ATTEMPT_RESULT') == '1' else None
    try:
        # Finishing closes physical control, not the observation channel. Keep
        # serving final images until the agent exits and the runner requests stop.
        while True:
            if (OUT / 'stop_requested').exists(): break
            try: record = server.next()
            except queue.Empty:
                idle_timeout = float(os.environ.get('ROBOT_IDLE_TIMEOUT', '2400'))
                if idle_timeout and time.monotonic() - last_request > idle_timeout:
                    raise TimeoutError('Robot service idle timeout: infrastructure interruption, not a completed policy trial')
                continue
            last_request = time.monotonic()
            try:
                result = adapter.execute(record)
                server.complete(record, result)
                if attempt_path and not attempt_path.exists() and (adapter.finish_requested or env.end_flag[0]):
                    record_attempt(env, attempt_path)
            except Exception as exception:
                error = traceback.format_exc()
                if isinstance(exception, EvidenceQueryError) and record['request']['method'] in ('history', 'inspect'):
                    server.complete(record, {'status': 'rejected', 'error': str(exception),
                                            'error_type': 'read_only_request_validation'}, 'fault')
                    with (OUT / 'request_errors.jsonl').open('a') as f:
                        f.write(json.dumps({'command_id': record['id'], 'request': record['request'],
                            'error_type': 'read_only_request_validation', 'message': str(exception),
                            'wall_time_s': time.time()})+'\n')
                else:
                    # The model sees only the exception's last line; the traceback (simulator code) stays in the log.
                    lines = [line for line in error.strip().splitlines() if line.strip()]
                    server.complete(record, {'status': 'fault', 'error': lines[-1] if lines else 'fault'}, 'fault')
                    with (OUT / 'service_errors.log').open('a') as f: f.write(error)
        close_attempt(env)
        final = adapter.capture()
        result = {'benchmark_success': bool(env.success[0]),
            'physical_steps': int(env.take_action_cnt[0]), **adapter.budget,
            'official_result_dir': str(env.save_dir), 'final_observation_id': final['observation_id'],
            'clock_mode': 'paused_between_commands', 'actuator_samples': adapter.low_step}
        (OUT / 'result.json').write_text(json.dumps(result, indent=2))
    finally:
        adapter.close()
        # Let the client receive a final finish/status response before shutting down.
        time.sleep(.5)
        server.close()


eval_module.WsModelClient = NoTransport
factory = namespace['create_eval_env']


def create_env(*args, **kwargs):
    env = factory(*args, **kwargs)
    def guarded_episode():
        try: episode(env)
        except BaseException:
            (OUT / 'episode_error.txt').write_text(traceback.format_exc())
            # The official evaluator retries Exceptions on another seed. A service
            # failure must terminate this attempt, not silently change the task state.
            raise SystemExit(1)
    env.eval_one_episode = guarded_episode
    return env


namespace['main'].__globals__['create_eval_env'] = create_env
try: namespace['main']()
except BaseException:
    (OUT / 'bootstrap_error.txt').write_text(traceback.format_exc())
    raise
