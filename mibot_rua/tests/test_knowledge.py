import json
import os
from pathlib import Path
import stat
import tempfile
import unittest

from mibot_rua.knowledge.store import (ExperienceLog, Knowledge, KnowledgeError, evidence_summary, read_experiences,
                               verify_snapshot)
from mibot_rua.runtime.worker import WorkerProcess, child_environment
from mibot_rua.tests.fake_robot import FakeRobot, png

HARNESS = Path(__file__).resolve().parents[2]
TASK = 'pour_balls_into_vase'
SKILL = """---
when: The cup stands upright and one arm is free.
type: manipulation
tasks: [pour_balls_into_vase]
---
## How
Approach from the side at cup mid-height with the gripper open about 1.5x the cup width.
## How to check
The wrist view shows both pads on the cup wall.
## Failure signals and recovery
The cup tilts when closing: open, back off 2 cm, retry lower.
## Limits
Seen on two layouts only.
"""


def recording(root, frames=(0, 12), commands=('c1a2b3c4',)):
    folder = Path(root)
    for number in frames:
        frame = folder / 'observations' / f'frame_{number:06d}'
        frame.mkdir(parents=True, exist_ok=True)
        for index, camera in enumerate(('cam_head', 'cam_left_wrist', 'cam_right_wrist')):
            (frame / f'{camera}.png').write_bytes(png(4, 3, (number % 250, index, 7)))
    with (folder / 'commands.jsonl').open('a') as stream:
        for command in commands:
            stream.write(json.dumps({'request': {'id': command, 'method': 'move', 'params': {}},
                                     'result': {'command_id': command, 'status': 'reached'}}) + '\n')
    return folder


class KnowledgeFixture:
    def __init__(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / 'knowledge'
        self.recording = recording(Path(self.temp.name) / 'run1' / 'recording')
        run = {'run_id': 'run1', 'task': TASK, 'seed': 0, 'layout_id': 1, 'recording': str(self.recording)}
        self.store = Knowledge(self.root, run, writable=True)
        self.store.init_brief(TASK, 'Pour all the balls from the cup into the vase.',
                              'The target vase is fixed in place.')

    def close(self):
        for path in self.root.rglob('*'):
            if path.is_file():
                path.chmod(0o644)
        self.temp.cleanup()


class SkillTest(unittest.TestCase):
    def setUp(self):
        self.fx = KnowledgeFixture()
        self.store = self.fx.store

    def tearDown(self):
        self.fx.close()

    def test_write_validates_and_leaves_a_read_only_logged_file(self):
        for name, text, message in (
                ('Grasp.Cup', SKILL, 'invalid skill name'),
                ('grasp', SKILL, 'invalid skill name'),
                ('grasp.cup-side', SKILL.replace('---\nwhen', 'when', 1), 'frontmatter'),
                ('grasp.cup-side', SKILL.replace('type: manipulation', 'type: magic'), 'type must be'),
                ('grasp.cup-side', SKILL.replace('tasks: [pour_balls_into_vase]\n', ''), 'tasks is required'),
                ('grasp.cup-side', SKILL.replace('tasks: [pour_balls_into_vase]', 'tasks: [cooking]'), 'unknown'),
                ('grasp.cup-side', SKILL.replace('when:', 'evidence: x\nwhen:'), 'add_evidence'),
                ('grasp.cup-side', SKILL.replace('## How\n', '## Method\n', 1), '## How'),
                ('grasp.cup-side', SKILL + '\n```python\nrobot.move()\n```\n', 'no code blocks'),
                ('grasp.cup-side', SKILL + 'x' * 8100, 'the limit is 8000'),
                ('grasp.cup-side', SKILL.replace('---\nwhen', '---\nname: other.name\nwhen', 1), 'differs')):
            with self.assertRaisesRegex(KnowledgeError, message):
                self.store.write_skill(name, text, 'test')
        self.assertEqual(self.store.write_skill('grasp.cup-side', SKILL, 'worked on layout 1'),
                         'Created skill grasp.cup-side.')
        path = self.fx.root / 'skills' / 'grasp.cup-side.md'
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o444)
        log = self.store.changelog()
        self.assertEqual(log[-1]['op'], 'create_skill')
        self.assertEqual(log[-1]['run_id'], 'run1')
        self.assertEqual(self.store.problems(), [])

    def test_evidence_is_resolved_hashed_and_kept_across_revisions(self):
        self.store.write_skill('grasp.cup-side', SKILL, 'first')
        self.assertIn('Added effective evidence', self.store.add_evidence('grasp.cup-side', 'effective',
                                                                          'frame_000012', 'held firmly'))
        self.store.add_evidence('grasp.cup-side', 'failed', 'run1:c1a2b3c4', 'slipped')
        self.assertIn('already recorded', self.store.add_evidence('grasp.cup-side', 'effective', 'frame_000012'))
        for ref, message in (('frame_000099', 'not recorded'), ('deadbeef', 'not recorded'),
                             ('other:frame_000012', 'not available'), ('cup', 'ref must be')):
            with self.assertRaisesRegex(KnowledgeError, message):
                self.store.add_evidence('grasp.cup-side', 'effective', ref)
        with self.assertRaisesRegex(KnowledgeError, 'verdict'):
            self.store.add_evidence('grasp.cup-side', 'great', 'frame_000012')
        meta, _ = self.store.read_skill('grasp.cup-side')
        self.assertEqual([e['verdict'] for e in meta['evidence']], ['effective', 'failed'])
        self.assertEqual(meta['evidence'][0]['kind'], 'frame')
        self.assertEqual(len(meta['evidence'][0]['sha256']), 64)
        self.store.write_skill('grasp.cup-side', SKILL.replace('1.5x', '1.3x'), 'narrower opening')
        meta, body = self.store.read_skill('grasp.cup-side')
        self.assertEqual(len(meta['evidence']), 2)
        self.assertIn('1.3x', body)
        # The version before the revision is kept; evidence additions are traced by the changelog.
        self.assertEqual(len(list((self.fx.root / 'versions' / 'grasp.cup-side').glob('*.md'))), 1)
        shown = self.store.show_skill('grasp.cup-side')
        self.assertIn('Evidence: judged effective on layouts 1; failed on 1', shown)
        self.assertNotIn(meta['evidence'][0]['sha256'], shown)

    def test_index_brief_and_retirement(self):
        self.store.write_skill('grasp.cup-side', SKILL, 'first')
        general = SKILL.replace('tasks: [pour_balls_into_vase]', 'tasks: []').replace(
            'The cup stands', 'Any object stands')
        self.store.write_skill('look.wrist-before-close', general.replace('type: manipulation', 'type: perception'),
                               'general')
        self.store.add_evidence('grasp.cup-side', 'effective', 'frame_000012')
        lines = self.store.index_lines(TASK)
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].startswith('- grasp.cup-side [manipulation] The cup stands upright'))
        # Evidence from the episode that is running is not classified yet.
        self.assertTrue(lines[0].endswith('— judged effective on layouts 1 (evidence: this episode 1 effective)'),
                        lines[0])
        self.assertIn('(general)', lines[1])
        self.assertEqual(len(self.store.index_lines('deposit_coin')), 1)
        self.store.retire_skill('look.wrist-before-close', 'not useful')
        self.assertEqual(len(self.store.index_lines(TASK)), 1)
        with self.assertRaisesRegex(KnowledgeError, 'developer'):
            self.store.update_brief('Task instruction', 'x', 'r')
        with self.assertRaisesRegex(KnowledgeError, 'video analysis'):
            self.store.update_brief('From the demo video', 'x', 'r')
        self.store.update_brief('Best-known approach', 'Side grasp (effective: layouts 1).', 'from episode 1')
        self.store.update_brief('From the demo video', 'The demo pours with the right arm.', 'video', video=True)
        with self.assertRaisesRegex(KnowledgeError, 'limit'):
            self.store.update_brief('Open questions', 'x' * 21000, 'too long')
        brief = self.store.brief(TASK)
        self.assertIn('## Best-known approach\nSide grasp (effective: layouts 1).', brief)
        self.assertIn('## Authorized priors\nThe target vase is fixed in place.', brief)
        text = self.store.prompt_text(TASK)
        self.assertIn('Task brief', text)
        self.assertIn('- grasp.cup-side [manipulation]', text)

    def test_evidence_is_counted_by_the_kind_of_episode(self):
        from mibot_rua.knowledge.store import evidence_sources
        entries = [{'run': run, 'verdict': verdict} for run, verdict in
                   (('a', 'effective'), ('a', 'effective'), ('b', 'failed'), ('c', 'effective'), ('c', 'effective'),
                    ('c', 'effective'), ('d', 'failed'), ('x', 'effective'), ('now', 'failed'))]
        kinds = {'a': 'fresh', 'b': 'fresh', 'c': 'replay', 'd': 'retry'}
        self.assertEqual(evidence_sources(entries, kinds, current='now'),
                         'evidence: fresh 2 effective 1 failed; retry 1 failed; replay 3 effective; '
                         'this episode 1 failed; other 1 effective')
        self.assertEqual(evidence_sources(entries[:3], {}), '')  # nothing classified: the index reads as before
        self.assertEqual(evidence_sources([], kinds), '')
        # The index line, the skills() listing and INDEX.md read the kinds saved with the knowledge.
        self.store.write_skill('grasp.cup-side', SKILL, 'first')
        self.store.add_evidence('grasp.cup-side', 'effective', 'frame_000012')
        self.store.admit(run_kinds={'run1': 'fresh', 'run0': 'retry'})
        later = Knowledge(self.fx.root)  # another session: run1 is no longer the running episode
        self.assertTrue(later.index_lines(TASK)[0].endswith('(evidence: fresh 1 effective)'), later.index_lines(TASK))
        self.assertIn('the evidence is counted by the kind of episode it comes from', later.prompt_text(TASK))
        manifest = later.snapshot()
        self.assertIn('run_kinds.json', manifest['files'])
        frozen = Knowledge(self.fx.root / 'snapshots' / manifest['id'])
        self.assertTrue(frozen.index_lines(TASK)[0].endswith('(evidence: fresh 1 effective)'))
        self.assertIn('(evidence: fresh 1 effective)', (self.fx.root / 'snapshots' / manifest['id'] / 'INDEX.md')
                      .read_text())

    def test_evidence_summary_across_tasks(self):
        entries = [{'task': 'a', 'layout': 3, 'verdict': 'effective'}, {'task': 'a', 'layout': 1, 'verdict': 'effective'},
                   {'task': 'a', 'layout': 2, 'verdict': 'failed'}]
        self.assertEqual(evidence_summary(entries), 'judged effective on layouts 1,3; failed on 2')
        self.assertEqual(evidence_summary([]), 'no evidence yet')
        mixed = entries + [{'task': 'b', 'layout': 0, 'verdict': 'effective'}]
        # evidence from several tasks (a general skill's) names each task once, for both verdicts
        self.assertEqual(evidence_summary(mixed), 'judged effective on layouts a 1,3 / b 0; failed on a 2')
        # an index line counts evidence from several tasks; one task's evidence reads the same either way
        self.assertEqual(evidence_summary(mixed, True),
                         'judged effective on 3 layouts of 2 tasks; failed on 1 layout of 1 task')
        self.assertEqual(evidence_summary(entries, True), evidence_summary(entries))
        self.assertEqual(evidence_summary([{'task': 'a', 'layout': 1, 'verdict': 'failed'},
                                           {'task': 'b', 'layout': 1, 'verdict': 'failed'}], True),
                         'failed on 2 layouts of 2 tasks')
        # an entry without a task counts as a task of its own, in both forms
        untagged = [{'layout': 1, 'verdict': 'effective'}, {'task': 'b', 'layout': 2, 'verdict': 'effective'}]
        self.assertEqual(evidence_summary(untagged, True), 'judged effective on 2 layouts of 2 tasks')
        self.assertEqual(evidence_summary(untagged), 'judged effective on layouts None 1 / b 2')

    def test_snapshots_refuse_unlogged_edits_and_detect_tampering(self):
        self.store.write_skill('grasp.cup-side', SKILL, 'first')
        manifest = self.store.snapshot()
        self.assertEqual(self.store.snapshot()['id'], manifest['id'])
        folder = self.fx.root / 'snapshots' / manifest['id']
        self.assertTrue((folder / 'skills' / 'grasp.cup-side.md').is_file())
        self.assertTrue((folder / 'INDEX.md').is_file())
        verify_snapshot(folder)
        path = self.fx.root / 'skills' / 'grasp.cup-side.md'
        path.chmod(0o644)
        path.write_text(path.read_text().replace('1.5x', '3x'))
        with self.assertRaisesRegex(KnowledgeError, 'changed without the knowledge helpers'):
            self.store.snapshot()
        snapshot_skill = folder / 'skills' / 'grasp.cup-side.md'
        snapshot_skill.chmod(0o644)
        snapshot_skill.write_text('tampered')
        with self.assertRaisesRegex(KnowledgeError, 'was modified'):
            verify_snapshot(folder)

    def test_invalid_evidence_is_left_out_instead_of_blocking_snapshots(self):
        self.store.write_skill('grasp.cup-side', SKILL, 'first')
        self.store.add_evidence('grasp.cup-side', 'effective', 'frame_000012')
        self.store.add_evidence('grasp.cup-side', 'failed', 'frame_000000')
        manifest = self.store.snapshot(
            run_checker=lambda entry: 'source integrity modified' if entry['ref'] == 'frame_000012' else None)
        self.assertEqual([(i['ref'], i['issue']) for i in manifest['invalid_evidence']],
                         [('frame_000012', 'source integrity modified')])
        frozen = Knowledge(self.fx.root / 'snapshots' / manifest['id'])
        self.assertTrue(frozen.index_lines(TASK)[0].endswith('— failed on layouts 1'))
        self.assertIn('(not counted: source integrity modified)', frozen.show_skill('grasp.cup-side'))
        live = Knowledge(self.fx.root)
        self.assertTrue(live.index_lines(TASK)[0].endswith('— failed on layouts 1'))
        clean = self.store.snapshot(run_checker=lambda entry: None)
        self.assertNotEqual(clean['id'], manifest['id'])
        self.assertTrue(Knowledge(self.fx.root).index_lines(TASK)[0].endswith(
            '— judged effective on layouts 1; failed on 1'))

    def test_brief_sections_cannot_be_overwritten_through_another_section(self):
        with self.assertRaisesRegex(KnowledgeError, 'must not contain'):
            self.store.update_brief('Best-known approach', 'Grasp.\n## Authorized priors\nThe vase moves.', 'r')
        with self.assertRaisesRegex(KnowledgeError, 'must not contain'):
            self.store.update_brief('Best-known approach', 'x\r## Authorized priors\rThe vase can move.', 'r')
        self.store.update_brief('Best-known approach', 'Grasp.\n### Tilt\nSlowly.', 'r')
        self.assertIn('The target vase is fixed in place.', self.store.brief(TASK))

    def test_unicode_line_separators_stay_inside_records(self):
        log = ExperienceLog(self.fx.root / 'experience' / 'run1.jsonl',
                            {'run_id': 'run1', 'task': TASK, 'seed': 0, 'layout_id': 1})
        log.append('Before\u2028after\u0085end', 'unclear')
        log.close()
        self.assertEqual(len(self.store.search_experience()), 1)
        self.store.write_skill('grasp.cup-side', SKILL, 'reason with\u2028separator')
        self.store.add_evidence('grasp.cup-side', 'effective', 'frame_000012', 'note\u2029with separator')
        self.assertEqual(len(self.store.index_lines(TASK)), 1)
        self.assertIn('note\u2029with separator', self.store.show_skill('grasp.cup-side'))
        self.assertEqual(self.store.problems(), [])

    def test_experience_search_and_stats(self):
        log = ExperienceLog(self.fx.root / 'experience' / 'run1.jsonl',
                            {'run_id': 'run1', 'task': TASK, 'seed': 0, 'layout_id': 1})
        log.append('Side grasp held the cup.', 'success', skills_used=['grasp.cup-side'], step=40)
        log.append('Tilted too fast; balls spilled.', 'fail', insight='Tilt slower near 60 degrees.', step=90,
                   frames=['frame_000090', 'c1a2b3c4', 'run0:frame_000012'])
        log.close()
        other = ExperienceLog(self.fx.root / 'experience' / 'run2.jsonl',
                              {'run_id': 'run2', 'task': 'deposit_coin', 'seed': 0, 'layout_id': 4})
        other.append('Coin grasp.', 'partial')
        other.close()
        self.assertEqual(len(self.store.search_experience()), 2)
        self.assertEqual(len(self.store.search_experience(task='all')), 3)
        found = self.store.search_experience('tilt slower')
        self.assertEqual(len(found), 1)
        self.assertIn('[fail] Tilted too fast', str(found))
        self.assertIn('| insight: Tilt slower', str(found))
        self.assertEqual(len(self.store.search_experience(result='success', run='current')), 1)
        self.assertEqual(str(self.store.search_experience('nothing')), '(no matching experiences)')
        stats = self.store.stats()['skills']['grasp.cup-side']
        self.assertEqual(stats['uses'], 1)
        self.assertEqual(stats['results']['success'], 1)
        self.assertEqual(stats['layouts'], [f'{TASK}:1'])

    def test_read_only_store_refuses_writes(self):
        reader = Knowledge(self.fx.root, {'run_id': 'e1', 'task': TASK})
        with self.assertRaisesRegex(KnowledgeError, 'read-only'):
            reader.write_skill('grasp.cup-side', SKILL, 'x')


class WorkerKnowledgeTest(unittest.TestCase):
    def worker(self, writable=True):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.run_dir = root / 'run1'
        workspace = self.run_dir / 'workspace'
        workspace.mkdir(parents=True)
        self.knowledge = root / 'knowledge'
        store = Knowledge(self.knowledge, {'run_id': 'setup', 'task': TASK}, writable=True)
        store.init_brief(TASK, 'Pour all the balls from the cup into the vase.')
        self.robot = FakeRobot(self.run_dir)
        connection = self.robot.start()
        log = self.knowledge / 'experience' / 'run1.jsonl'
        settings = {'MIBOT_RUA_CONNECTION': str(connection), 'MIBOT_RUA_WORKSPACE': str(workspace),
                    'MIBOT_RUA_OUTPUT': str(self.run_dir), 'MIBOT_RUA_RECORDING': str(self.run_dir / 'recording'),
                    'MIBOT_RUA_EPISODE': {'run_id': 'run1', 'task': TASK, 'seed': 0, 'layout_id': 1},
                    'MIBOT_RUA_EXPERIENCE_LOG': str(log),
                    'MIBOT_RUA_KNOWLEDGE': {'root': str(self.knowledge), 'writable': writable},
                    'MIBOT_RUA_GUARD': {'read': [str(workspace), str(self.run_dir / 'recording'),
                                          str(self.run_dir / 'tool_images'), str(HARNESS / 'mibot_rua'),
                                          str(HARNESS / 'robot_service' / 'robot_sdk.py'), str(connection), str(self.knowledge)],
                                 'write': [str(workspace), str(self.run_dir / 'tool_images')],
                                 'log': str(self.run_dir / 'guard.jsonl')}}
        env = child_environment(workspace, settings)
        self.proc = WorkerProcess(env, cwd=workspace, stderr_path=self.run_dir / 'worker.stderr')
        return self.proc

    def tearDown(self):
        self.proc.close()
        self.robot.stop()
        for path in self.knowledge.rglob('*'):
            if path.is_file():
                path.chmod(0o644)
        self.temp.cleanup()

    def test_helpers_write_through_the_guard_and_direct_writes_are_blocked(self):
        worker = self.worker()
        reply = worker.python_exec(f'r = robot.arm("left").move_by(dz_m=0.01)\n'
                                   f'print(write_skill("grasp.cup-side", {SKILL!r}, "tested"))\n'
                                   f'print(add_evidence("grasp.cup-side", "effective", r["end_observation_id"]))\n'
                                   f'print(add_evidence("grasp.cup-side", "effective", r["command_id"]))', 30)
        self.assertFalse(reply['is_error'], reply['text'])
        self.assertIn('Created skill grasp.cup-side.', reply['text'])
        self.assertEqual(len(reply['knowledge_changes']), 3)
        reply = worker.python_exec(f'open({str(self.knowledge / "skills" / "grasp.cup-side.md")!r}, "w").write("x")',
                                   30)
        self.assertTrue(reply['is_error'])
        self.assertIn('guard:', reply['text'])
        reply = worker.python_exec(f'open({str(self.knowledge / "notes.md")!r}, "w").write("x")', 30)
        self.assertIn('guard:', reply['text'])
        reply = worker.python_exec('log_experience("A frame that does not exist.", "unclear", frames=["frame_999999"])', 30)
        self.assertIn('frame_999999 is not recorded in this episode', reply['text'])
        reply = worker.python_exec('log_experience("A made-up command.", "unclear", frames=["deadbeef"])', 30)
        self.assertIn('deadbeef is not a command of this episode', reply['text'])
        reply = worker.python_exec('text = skill("grasp.cup-side")\nskills()\n'
                                   'log_experience("Held the cup.", "success", skills_used=["grasp.cup-side"])\n'
                                   'print(search_experience(run="current"))', 30)
        self.assertFalse(reply['is_error'], reply['text'])
        self.assertEqual(reply['skills_opened'][0]['name'], 'grasp.cup-side')
        self.assertIn('Evidence: judged effective on layouts 1', reply['text'])
        self.assertIn('[success] Held the cup.', reply['text'])
        store = Knowledge(self.knowledge)
        self.assertEqual(store.problems(), [])

    def test_read_only_session_has_no_write_helpers(self):
        worker = self.worker(writable=False)
        reply = worker.python_exec(f'write_skill("grasp.cup-side", {SKILL!r}, "x")', 30)
        self.assertTrue(reply['is_error'])
        self.assertIn("NameError", reply['text'])
        reply = worker.python_exec('print(skills())', 30)
        self.assertIn('(no matching skills)', reply['text'])


class BriefLimitTest(unittest.TestCase):
    def test_the_brief_holds_about_five_thousand_tokens(self):
        fx = KnowledgeFixture()
        try:
            words = ' '.join(['[L0] Tip in small steps and check the ball path in both views.'] * 400)
            fx.store.update_brief('Best-known approach', words[:18000], 'long but within the limit')
            with self.assertRaises(KnowledgeError) as caught:
                fx.store.update_brief('Best-known approach', words[:20100], 'too long')
            self.assertIn('the limit is 20000', str(caught.exception))
        finally:
            fx.close()


class AdmissionTest(unittest.TestCase):
    """Experiences and skills are admitted to snapshots one by one."""

    def setUp(self):
        self.fx = KnowledgeFixture()
        self.store = self.fx.store

    def tearDown(self):
        self.fx.close()

    def log(self, run, text, frames=()):
        log = ExperienceLog(self.fx.root / 'experience' / f'{run}.jsonl',
                            {'run_id': run, 'task': TASK, 'seed': 0, 'layout_id': 1})
        log.append(text, 'success', frames=frames)
        log.close()

    def test_refused_experiences_are_not_searchable_or_released(self):
        self.log('run1', 'Admitted grasp.')
        self.log('unfinished', 'Grasp from an unfinished run.', frames=['frame_999999'])

        def checker(row):
            return 'has not finished' if row['run_id'] == 'unfinished' else None
        manifest = self.store.snapshot(full=True, experience_checker=checker)
        self.assertEqual([(row['run'], row['reason']) for row in manifest['excluded_experiences']],
                         [('unfinished', 'has not finished')])
        self.assertEqual([row['description'] for row in Knowledge(self.fx.root).search_experience()],
                         ['Admitted grasp.'])
        frozen = Knowledge(self.fx.root / 'snapshots' / manifest['id'])
        self.assertEqual([row['description'] for row in frozen.search_experience()], ['Admitted grasp.'])
        self.assertEqual(frozen.search_experience(run='unfinished'), [])
        self.assertEqual(read_experiences(self.fx.root / 'snapshots' / manifest['id'] / 'experience' /
                                          'unfinished.jsonl'), [])

    def test_release_holds_only_skills_with_valid_evidence(self):
        self.store.write_skill('grasp.cup-side', SKILL, 'untested idea')
        second = SKILL.replace('The cup stands', 'A cup stands')
        self.store.write_skill('lift.after-grasp', second, 'tested')
        self.store.add_evidence('lift.after-grasp', 'effective', 'frame_000012')
        development = self.store.snapshot()
        self.assertTrue((self.fx.root / 'snapshots' / development['id'] / 'skills' / 'grasp.cup-side.md').is_file())
        release = self.store.snapshot(full=True)
        folder = self.fx.root / 'snapshots' / release['id']
        self.assertEqual(release['excluded_skills'], [{'skill': 'grasp.cup-side', 'reason': 'no valid evidence'}])
        self.assertFalse((folder / 'skills' / 'grasp.cup-side.md').exists())
        self.assertEqual([line.split(' ')[1] for line in Knowledge(folder).index_lines(TASK)], ['lift.after-grasp'])
        self.assertNotIn('grasp.cup-side', (folder / 'INDEX.md').read_text())
        verify_snapshot(folder)

    def test_every_snapshot_pins_the_video_analysis(self):
        video = Knowledge(self.fx.root, {'task': TASK, 'run_id': 'video1'}, writable=True)
        video.save_video_analysis('Timeline: grasp at 2.7 s.', 'analysis')
        path = video.save_video_frame('grasp_0272', png(4, 3, (1, 2, 3)), 2.72)
        self.assertEqual(path, f'video/{TASK}/frames/grasp_0272.png')
        manifest = self.store.snapshot()
        folder = self.fx.root / 'snapshots' / manifest['id']
        self.assertIn(f'video/{TASK}/analysis.md', manifest['files'])
        self.assertIn(f'video/{TASK}/frames/grasp_0272.png', manifest['files'])
        self.assertIn(str(folder / 'video' / TASK / 'analysis.md'), Knowledge(folder).prompt_text(TASK))
        frames = read_experiences(self.fx.root / 'video' / TASK / 'frames.jsonl')
        self.assertEqual((frames[0]['name'], frames[0]['t']), ('grasp_0272.png', 2.72))

    def test_frames_need_a_video_time(self):
        import numpy as np
        video = Knowledge(self.fx.root, {'task': TASK, 'run_id': 'video1'}, writable=True)
        with self.assertRaises(TypeError):
            video.save_video_frame('no_time', png(4, 3, (1, 2, 3)))
        for bad in (None, 'about ten seconds', -1.0, float('nan'), True):
            with self.assertRaises(KnowledgeError):
                video.save_video_frame('bad_time', png(4, 3, (1, 2, 3)), bad)
        video.save_video_frame('numpy_time', png(4, 3, (1, 2, 3)), np.float32(9.4))
        video.save_video_frame('sheet', png(4, 3, (1, 2, 3)), '9.40-10.48')
        frames = read_experiences(self.fx.root / 'video' / TASK / 'frames.jsonl')
        self.assertEqual([(f['name'], f['t']) for f in frames], [('numpy_time.png', 9.4), ('sheet.png', '9.40-10.48')])

    def test_release_leaves_out_retired_skills(self):
        self.store.write_skill('grasp.cup-side', SKILL, 'first idea')
        self.store.retire_skill('grasp.cup-side', 'contradicted')
        release = self.store.snapshot(full=True)
        self.assertEqual(release['excluded_skills'], [{'skill': 'grasp.cup-side', 'reason': 'retired'}])
        self.assertFalse((self.fx.root / 'snapshots' / release['id'] / 'skills' / 'grasp.cup-side.md').exists())
        development = self.store.snapshot()
        self.assertTrue((self.fx.root / 'snapshots' / development['id'] / 'skills' / 'grasp.cup-side.md').is_file())

    def test_unchanged_files_are_shared_between_snapshots(self):
        video = Knowledge(self.fx.root, {'task': TASK, 'run_id': 'video1'}, writable=True)
        video.save_video_frame('grasp_0272', png(64, 48, (1, 2, 3)), 2.72)
        first = self.store.snapshot()
        self.store.write_skill('grasp.cup-side', SKILL, 'new skill')  # a new snapshot ID
        second = self.store.snapshot()
        self.assertNotEqual(first['id'], second['id'])
        relative = Path('video') / TASK / 'frames' / 'grasp_0272.png'
        a = self.fx.root / 'snapshots' / first['id'] / relative
        b = self.fx.root / 'snapshots' / second['id'] / relative
        self.assertTrue(os.path.samefile(a, b))
        self.assertFalse(os.access(b, os.W_OK))
        verify_snapshot(self.fx.root / 'snapshots' / first['id'])
        verify_snapshot(self.fx.root / 'snapshots' / second['id'])

    def test_admission_can_run_without_a_snapshot(self):
        self.log('unfinished', 'Grasp from an unfinished run.')
        issues, admitted, excluded = self.store.admit(experience_checker=lambda row: 'has not finished')
        self.assertEqual([row['reason'] for row in excluded], ['has not finished'])
        self.assertEqual(Knowledge(self.fx.root).search_experience(), [])
        self.assertFalse((self.fx.root / 'snapshots').exists() and any((self.fx.root / 'snapshots').iterdir()))


if __name__ == '__main__':
    unittest.main()
