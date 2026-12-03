"""Stand-in for robot_service/simulator.py in offline episode tests.

Serves a FakeRobot in ROBOT_RUN_DIR until stop_requested appears, then writes
result.json like the real simulator. FAKE_ROBOT_OPTIONS holds FakeRobot options.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

from mibot_rua.tests.fake_robot import FakeRobot


def main():
    out = Path(os.environ['ROBOT_RUN_DIR'])
    options = json.loads(os.environ.get('FAKE_ROBOT_OPTIONS') or '{}')
    robot = FakeRobot(out, **options)
    description = robot._execute({'request': {'method': 'describe', 'params': {}}})
    (out / 'robot_description.json').write_text(json.dumps(description))
    robot.start()
    print('ROBOT_SERVICE_READY', flush=True)
    while not (out / 'stop_requested').exists():
        time.sleep(0.05)
    result = {'benchmark_success': bool(robot.ended),
              'physical_steps': robot.step, 'benchmark_step_limit': description['benchmark_step_limit'],
              'step_limit': robot.step_limit, 'final_observation_id': robot._frame_id()}
    (out / 'result.json').write_text(json.dumps(result))
    robot.stop()


if __name__ == '__main__':
    main()
