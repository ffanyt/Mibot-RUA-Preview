import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from mibot_rua.knowledge.sessions import Curation
from mibot_rua.knowledge.store import Knowledge
from mibot_rua.runtime.client import DEFAULTS
from mibot_rua.tests.fake_gateway import FakeGateway
from mibot_rua.tests.scripted_model import ScriptedModel, call, outputs_for, python, response, user_texts
from mibot_rua.tests.test_knowledge import SKILL

TASK = 'pour_balls_into_vase'


class SessionFixture:
    def __init__(self, steps):
        self.temp = tempfile.TemporaryDirectory()
        self.campaign = Path(self.temp.name) / 'runs' / 'c1'
        store = Knowledge(self.campaign / 'knowledge', {'task': TASK}, writable=True)
        store.init_brief(TASK, 'Pour all the balls from the cup into the vase.')
        self.model = ScriptedModel(steps)
        self.gateway = FakeGateway(self.model).__enter__()
        self.config = dict(DEFAULTS, base_url=self.gateway.base_url, api_key='sk-session-test-00000', api_retries=0)

    def close(self):
        self.gateway.__exit__(None, None, None)
        for path in Path(self.temp.name).rglob('*'):
            if path.is_file() and not path.is_symlink():
                path.chmod(0o644)
        self.temp.cleanup()


class CurationTest(unittest.TestCase):
    def test_curation_edits_knowledge_through_helpers_only(self):
        write = python(f'print(write_skill("grasp.cup-side", {SKILL!r}, "merged two notes"))\n'
                       'print("robot" in globals())')
        stray = python('open("../../../skills/x.md", "w")')
        fx = SessionFixture([response(write), response(stray), response(call('end_session', summary='done'))])
        try:
            result = Curation(fx.campaign, TASK, fx.config).run()
            self.assertEqual(result['status'], 'completed')
            self.assertEqual(result['end']['summary'], 'done')
            payloads = fx.model.payloads
            self.assertEqual([t['name'] for t in payloads[0]['tools']], ['python_exec', 'end_session'])
            self.assertIn('You maintain the skill library and the task brief for pour_balls_into_vase',
                          payloads[0]['instructions'])
            self.assertIn('Current skill index:', user_texts(payloads[0])[0])
            self.assertIn('that has only ever been tried one way as an open question', payloads[0]['instructions'])
            self.assertIn('Created skill grasp.cup-side.\nFalse', outputs_for(payloads[1], write['call_id']))
            self.assertIn('guard:', outputs_for(payloads[2], stray['call_id']))
            store = Knowledge(fx.campaign / 'knowledge')
            self.assertEqual(store.problems(), [])
            self.assertEqual(store.changelog()[-1]['session'], 'curation')
            keys = {payload.get('prompt_cache_key') for payload in payloads}
            self.assertEqual(len(keys), 1)  # one cache key for the whole session, like an episode
            self.assertTrue(next(iter(keys)).startswith(f'rua-{fx.campaign.name}-curation_'))
        finally:
            fx.close()

    def test_the_opening_lists_each_development_runs_official_result(self):
        fx = SessionFixture([])
        try:
            record = {'schema': 'mibot_rua_run/1', 'split': 'development', 'seed': 0, 'task': TASK, 'layout_id': 2,
                      'wall_finished': 'now', 'source_integrity': 'verified', 'git': {'frozen_source_matches': True}}
            for name, external in (('r1', {'benchmark_success': True, 'official_score': 1.0, 'physical_steps': 766,
                                           'benchmark_step_limit': 800}),
                                   ('r2', {'benchmark_success': False, 'official_score': 0.5}), ('r3', None)):
                (fx.campaign / name / 'recording').mkdir(parents=True)
                (fx.campaign / name / 'run.json').write_text(json.dumps({**record, 'run_id': name,
                                                                         'external_result': external}))
            text = Curation(fx.campaign, TASK, fx.config).opening_text()
            self.assertIn('r1 (layout 2, official result: success (score 100), 766/800 steps) at ', text)
            self.assertIn('r2 (layout 2, official result: not a success (score 50 of 100)) at ', text)
            self.assertIn('r3 (layout 2, no official result) at ', text)
            self.assertIn("Each development run's official result is listed with its recording",
                          Curation(fx.campaign, TASK, fx.config).instructions())
        finally:
            fx.close()

    def test_release_prompt_is_added(self):
        fx = SessionFixture([response(call('end_session', summary='ok'))])
        try:
            Curation(fx.campaign, TASK, fx.config, release=True).run()
            self.assertIn('release review', fx.model.payloads[0]['instructions'])
        finally:
            fx.close()


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'ffmpeg is not installed')
class VideoAnalysisTest(unittest.TestCase):
    def test_video_helpers_and_outputs(self):
        work = python('info = video_info()\nprint(info["duration_s"] > 1.5, info["width"])\n'
                      'pairs = frames(0, 1.5, 3)\nprint([t for t, _ in pairs])\n'
                      'display_image(pairs[1][1], "middle")\nprint(save_frame(pairs[1][1], "t0p75", pairs[1][0]))')
        write = python('print(save_analysis("Timeline: 0.0 s start; 0.75 s middle (frames/t0p75.png).", "first"))\n'
                       'print(update_brief("From the demo video", "Not physically verified: a test pattern.", '
                       '"video"))')
        blocked = python('import subprocess\nsubprocess.run(["ls"])')
        fx = SessionFixture([response(work), response(write), response(blocked),
                             response(call('end_session', summary='analyzed'))])
        try:
            video = Path(fx.temp.name) / 'demo.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=duration=2:size=160x120:rate=10',
                            '-pix_fmt', 'yuv420p', str(video)], check=True)
            # Through the campaign, on a fresh knowledge directory: the brief is initialized first.
            from mibot_rua.manager import Campaign
            shutil.rmtree(fx.campaign / 'knowledge')
            result = Campaign(fx.campaign.parent, fx.campaign.name, TASK, fx.config).video(video)
            self.assertEqual(result['status'], 'completed')
            payloads = fx.model.payloads
            self.assertEqual([t['name'] for t in payloads[0]['tools']], ['python_exec', 'update_plan', 'end_session'])
            output = outputs_for(payloads[1], work['call_id'])
            self.assertIn('True 160', output)
            self.assertIn('[0.0, 0.75, 1.5]', output)
            self.assertIn('video/pour_balls_into_vase/frames/t0p75.png', output)
            self.assertIn('guard:', outputs_for(payloads[3], blocked['call_id']))
            folder = fx.campaign / 'knowledge' / 'video' / TASK
            self.assertTrue((folder / 'frames' / 't0p75.png').is_file())
            self.assertIn('Timeline', (folder / 'analysis.md').read_text())
            meta = json.loads((folder / 'meta.json').read_text())
            self.assertEqual(len(meta['sha256']), 64)
            self.assertAlmostEqual(meta['duration_s'], 2.0, delta=0.2)
            self.assertEqual([(frame['name'], frame['t']) for frame in meta['frames']], [('t0p75.png', 0.75)])
            store = Knowledge(fx.campaign / 'knowledge')
            self.assertIn('Not physically verified: a test pattern.', store.brief(TASK))
            self.assertEqual(store.problems(), [])
        finally:
            fx.close()


if __name__ == '__main__':
    unittest.main()
