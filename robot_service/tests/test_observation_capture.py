from types import SimpleNamespace
import pytest
from observation_capture import capture_observation


class LaggedEnv:
    """Fake rendering pipeline with delayed frames and a recording side effect."""
    def __init__(self):
        self.sim = SimpleNamespace(sim=SimpleNamespace(current_time=1.0, current_time_step_index=250))
        self.take_action_cnt = [25]
        self.pending = ['old', 'current', 'current', 'current', 'current', 'current']
        self.image = 'old'
        self.recorded = []

    def render(self):
        self.image = self.pending.pop(0)

    def get_obs(self):
        self.render()
        self.recorded.append(self.image)
        return {'rgb': self.image}


def test_refresh_discards_stale_frames_without_recording_duplicates():
    env = LaggedEnv()
    obs, details = capture_observation(env)
    assert obs['rgb'] == 'current'
    assert env.recorded == ['current']
    assert details['clock_before'] == details['clock_after']
    assert details['total_wall_s'] >= 0


@pytest.mark.parametrize('field', ['current_time', 'current_time_step_index', 'control_step'])
def test_unexpected_physics_advance_rejects_observation(field):
    env = LaggedEnv()
    render = env.render
    def advancing_render():
        render()
        if field == 'control_step': env.take_action_cnt[0] += 1
        else: setattr(env.sim.sim, field, getattr(env.sim.sim, field) + 1)
    env.render = advancing_render
    with pytest.raises(RuntimeError, match='advanced the simulation clock'):
        capture_observation(env)


def test_failed_read_is_not_replaced_with_cached_rgb():
    env = LaggedEnv()
    def broken(): raise OSError('camera read failed')
    env.get_obs = broken
    with pytest.raises(OSError, match='camera read failed'):
        capture_observation(env)
