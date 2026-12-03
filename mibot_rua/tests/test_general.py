"""Cross-task curation and general knowledge."""
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
import unittest

from mibot_rua.knowledge.general import (UNSEEN_TASKS, Candidates, GeneralKnowledge, SourceLibrary, audit_general,
                                  build_sources, check_candidate, collect_candidates, source_checker, text_of,
                                  unseen_markers)
from mibot_rua.knowledge.store import ExperienceLog, Knowledge, KnowledgeError, sha256_file
from mibot_rua.runtime import context
from mibot_rua.runtime.client import DEFAULTS
from mibot_rua.tests.fake_gateway import FakeGateway
from mibot_rua.tests.scripted_model import ScriptedModel, call, outputs_for, python, response, user_texts
from mibot_rua.tests.test_knowledge import recording

PRIOR = 'The wooden rack is fixed in place on the table.'


def task_skill(task, how='Close on the rim from the side, then lift 2 cm and check the wrist view.'):
    return (f'---\nwhen: A bowl or cup rests upright with its rim clear.\ntype: manipulation\ntasks: [{task}]\n---\n'
            f'## How\n{how}\n## How to check\nBoth pads on the rim.\n## Failure signals and recovery\nSlips: regrasp.\n'
            '## Limits\nTwo layouts.')


CAMERA = '''def pixel_to_table(u, v, height=0.0):
    """Table coordinates of a head-camera pixel (a stand-in camera model)."""
    return [round(0.001 * u, 4), round(0.001 * v + height, 4)]
'''
CAMERA_DOC = ('pixel_to_table(u, v, height=0.0) -> [x, y]: table coordinates of a head-camera pixel. '
              'Check: pixel (0, 0) maps to [0.0, 0.0].')

GENERAL_SKILL = ('---\nwhen: A rigid object with a rim rests upright and an arm can reach its side.\ntype: manipulation\n'
                 'tasks: []\n---\n## How\nClose on the rim from the side; lift a little and look before carrying.\n'
                 '## How to check\nThe wrist view shows both pads on the rim after the small lift.\n'
                 '## Failure signals and recovery\nThe object tilts: put it down, open, regrasp lower.\n'
                 '## Limits\nSeen on bowls and a T-shaped block only.')


def source_snapshot(root, task, skill, mention='', invalid_failed=False):
    """A full release snapshot of a practised task, made by the store as a campaign's release makes one: brief
    with developer and learned sections, a video analysis, a skill with two pieces of evidence, an experience."""
    root = Path(root)
    run_id = f'{task}_r1'
    rec = recording(root / run_id / 'recording')
    store = Knowledge(root / 'live', {'run_id': run_id, 'task': task, 'seed': 0, 'layout_id': 2,
                                      'recording': str(rec)}, writable=True)
    store.init_brief(task, 'Do the task as instructed.', PRIOR)
    store.update_brief('Best-known approach', 'Approach slowly and check each grasp.' + mention, 'learned')
    store.update_brief('From the demo video', 'The demonstration grasps the rim.', 'video', video=True)
    store.save_video_analysis('# Analysis\nThe demonstration grasps the rim.', 'video')
    store.write_skill(skill, task_skill(task), 'learned')
    store.add_evidence(skill, 'effective', 'frame_000012', 'held')
    store.add_evidence(skill, 'failed', 'c1a2b3c4', 'slipped')
    store.write_tool('head_camera', CAMERA, CAMERA_DOC, 'fitted from the head view')
    store.add_evidence('head_camera', 'effective', 'frame_000012', 'grasp target matched')
    log = ExperienceLog(root / 'live' / 'experience' / f'{run_id}.jsonl',
                        {'run_id': run_id, 'task': task, 'seed': 0, 'layout_id': 2})
    log.append('Closed on the rim from the side and lifted 2 cm; the bowl stayed level.', 'success',
               'a side rim grasp holds')
    log.close()
    manifest = store.snapshot(run_checker=lambda entry: 'tampered' if invalid_failed and entry['verdict'] == 'failed'
                              else None, full=True, label='release', run_kinds={run_id: 'fresh'})
    return root / 'live' / 'snapshots' / manifest['id'], manifest


def unlock(root):
    for path in [Path(root), *Path(root).rglob('*')]:
        if not path.is_symlink() and path.exists():
            path.chmod(0o755 if path.is_dir() else 0o644)


class Sources:
    """Two practised tasks (stack_bowls, push_T) as release snapshots, and their source view."""

    def __init__(self, invalid_failed=False):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.snapshots = {}
        for task, skill in (('stack_bowls', 'grasp.bowl-rim'), ('push_T', 'grasp.t-stem')):
            self.snapshots[task], _ = source_snapshot(self.root / task, task, skill,
                                                      invalid_failed=invalid_failed and task == 'push_T')
        self.view = self.root / 'campaign' / 'sources'

    def build(self, **kwargs):
        return build_sources(self.snapshots, self.view, **kwargs)

    def close(self):
        unlock(self.root)
        self.temp.cleanup()


class SourceViewTest(unittest.TestCase):
    def setUp(self):
        self.fx = Sources()

    def tearDown(self):
        self.fx.close()

    def test_the_view_keeps_what_the_model_wrote_and_nothing_the_developer_wrote(self):
        record = self.fx.build()
        self.assertEqual(sorted(record['tasks']), ['push_T', 'stack_bowls'])
        markers = unseen_markers()
        for path in [self.fx.view, *self.fx.view.rglob('*')]:
            if path.is_file():
                text = text_of(path).lower()
                self.assertEqual([m for m in markers if m in text], [], path)
                self.assertNotIn(str(self.fx.root / 'stack_bowls'), text_of(path))  # no install paths either
            else:
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o555, path)
        folder = self.fx.view / 'stack_bowls'
        names = sorted(path.relative_to(folder).as_posix() for path in folder.rglob('*') if path.is_file())
        self.assertEqual(names, ['evidence_issues.json', 'experience/stack_bowls_r1.jsonl', 'experience_admission.json',
                                 'run_kinds.json', 'skills/grasp.bowl-rim.md', 'source.json',
                                 'task_briefs/stack_bowls.md', 'tools/stack_bowls/head_camera.json',
                                 'tools/stack_bowls/head_camera.py'])
        brief = (folder / 'task_briefs' / 'stack_bowls.md').read_text()
        self.assertIn('## Best-known approach\nApproach slowly and check each grasp.', brief)
        for hidden in ('wooden rack', 'Do the task as instructed', 'Authorized priors', 'Task instruction',
                       'demonstration', 'From the demo video'):
            self.assertNotIn(hidden, brief)
        self.assertFalse(any('wooden rack' in path.read_text() for path in self.fx.view.rglob('*') if path.is_file()))
        for path in self.fx.view.rglob('*'):
            if path.is_file():
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o444, path)
        source = json.loads((folder / 'source.json').read_text())
        self.assertEqual(source['manifest_sha256'], sha256_file(self.fx.snapshots['stack_bowls'] / 'manifest.json'))
        with self.assertRaisesRegex(ValueError, 'built once'):
            self.fx.build()

    def test_a_task_evaluated_unseen_is_never_a_source(self):
        unseen, _ = source_snapshot(self.fx.root / 'unseen', 'align_blocks', 'push.blocks-row')
        with self.assertRaisesRegex(ValueError, 'cannot be a source: align_blocks'):
            build_sources({**self.fx.snapshots, 'align_blocks': unseen}, self.fx.view)
        with self.assertRaisesRegex(ValueError, 'practised standard tasks'):
            build_sources({'stack_bowls_random': self.fx.snapshots['stack_bowls']}, self.fx.view)
        named, _ = source_snapshot(self.fx.root / 'named', 'hang_mugs', 'grasp.mug-handle',
                                   mention=' Like general_pickup.')
        with self.assertRaisesRegex(ValueError, 'names tasks that are evaluated unseen \\(general_pickup\\)'):
            build_sources({'hang_mugs': named}, self.fx.view)
        self.assertFalse(self.fx.view.exists())

    def test_the_pins_are_checked(self):
        with self.assertRaisesRegex(ValueError, 'not the pinned one'):
            self.fx.build(pins={'push_T': {'snapshot_id': 'other'}})

    def test_the_library_reads_the_sources(self):
        self.fx.build()
        library = SourceLibrary(self.fx.view)
        self.assertEqual(library.tasks, ['push_T', 'stack_bowls'])
        self.assertIn('stack_bowls: snapshot', library.overview())
        self.assertIn('grasp.bowl-rim [manipulation]', library.index('stack_bowls'))
        self.assertIn('Close on the rim from the side', library.skill('stack_bowls', 'grasp.bowl-rim'))
        self.assertEqual(len(library.search('rim')), 2)
        self.assertEqual(len(library.search('rim', task='push_T')), 1)
        self.assertEqual(library.run_kinds(), {'push_T_r1': 'fresh', 'stack_bowls_r1': 'fresh'})
        self.assertEqual(SourceLibrary(self.fx.view, ['push_T']).tasks, ['push_T'])
        with self.assertRaisesRegex(KnowledgeError, 'not a source here'):
            SourceLibrary(self.fx.view, ['push_T']).index('stack_bowls')


class GeneralKnowledgeTest(unittest.TestCase):
    def setUp(self):
        self.fx = Sources(invalid_failed=True)
        self.fx.build()
        self.library = SourceLibrary(self.fx.view)
        self.root = self.fx.root / 'campaign' / 'knowledge'
        self.store = GeneralKnowledge(self.root, {'run_id': 'general_x', 'session': 'general'}, self.library,
                                      writable=True)

    def tearDown(self):
        self.fx.close()

    def test_only_general_skills_with_inherited_evidence(self):
        with self.assertRaisesRegex(KnowledgeError, 'only general skills'):
            self.store.write_skill('grasp.rim-side', GENERAL_SKILL.replace('tasks: []', 'tasks: [stack_bowls]'), 'x')
        self.assertEqual(self.store.write_skill('grasp.rim-side', GENERAL_SKILL, 'merged'), 'Created skill grasp.rim-side.')
        message = self.store.inherit_evidence('grasp.rim-side', 'stack_bowls', 'grasp.bowl-rim')
        self.assertIn('Added 2 evidence entries', message)
        self.assertIn('already holds', self.store.inherit_evidence('grasp.rim-side', 'stack_bowls', 'grasp.bowl-rim'))
        # push_T's failed entry was found invalid when its release was frozen: it is not inherited
        self.assertIn('(1 effective, 0 failed)', self.store.inherit_evidence('grasp.rim-side', 'push_T', 'grasp.t-stem'))
        with self.assertRaisesRegex(KnowledgeError, 'no valid failed evidence'):
            self.store.inherit_evidence('grasp.rim-side', 'push_T', 'grasp.t-stem', 'failed')
        for args, match in ((('grasp.rim-side', 'push_T', 'grasp.missing'), 'no skill or tool named'),
                            (('grasp.rim-side', 'align_blocks', 'x.y'), 'not a source here'),
                            (('grasp.none', 'push_T', 'grasp.t-stem'), 'no skill named')):
            with self.assertRaisesRegex(KnowledgeError, match):
                self.store.inherit_evidence(*args)
        for refused in (lambda: self.store.add_evidence('grasp.rim-side', 'effective', 'frame_000012'),
                        lambda: self.store.update_brief('Best-known approach', 'x', 'r', task='stack_bowls'),
                        lambda: self.store.save_video_analysis('# x', 'r', task='stack_bowls')):
            with self.assertRaises(KnowledgeError):
                refused()
        meta, _ = self.store.read_skill('grasp.rim-side')
        self.assertEqual({entry['source']['task'] for entry in meta['evidence']}, {'push_T', 'stack_bowls'})
        self.assertFalse(any('note' in entry for entry in meta['evidence']))  # the sources' notes stay behind
        line = self.store.index_lines(None)[0]
        self.assertIn('grasp.rim-side [manipulation] (general)', line)
        self.assertIn('judged effective on 2 layouts of 2 tasks; failed on 1 layout of 1 task', line)
        # opening the skill lists the layouts task by task
        self.assertIn('judged effective on layouts push_T 2 / stack_bowls 2; failed on stack_bowls 2',
                      self.store.show_skill('grasp.rim-side'))
        self.assertEqual(self.store.problems(), [])
        # any task reads general skills: an unseen task sees them in its opening
        self.assertIn('grasp.rim-side [manipulation] (general)', self.store.prompt_text('align_blocks'))

    def test_general_tools_are_written_in_their_own_folder_with_inherited_evidence(self):
        self.assertIn('Created tool camera_model', self.store.write_tool('camera_model', CAMERA, CAMERA_DOC, 'agreed'))
        with self.assertRaisesRegex(KnowledgeError, 'only from a source tool'):
            self.store.inherit_evidence('camera_model', 'stack_bowls', 'grasp.bowl-rim')
        self.store.write_tool('fitted_model', CAMERA.replace('0.001 * u', '0.002 * u'), CAMERA_DOC, 'refit')
        with self.assertRaisesRegex(KnowledgeError, 'differs from stack_bowls head_camera'):
            self.store.inherit_evidence('fitted_model', 'stack_bowls', 'head_camera')
        self.assertTrue((self.root / 'tools' / 'general' / 'camera_model.json').is_file())
        self.assertIn('Added 1 evidence entries to camera_model from stack_bowls head_camera',
                      self.store.inherit_evidence('camera_model', 'stack_bowls', 'head_camera'))
        self.store.inherit_evidence('camera_model', 'push_T', 'head_camera')
        with self.assertRaisesRegex(KnowledgeError, 'no general tool named'):
            self.store.inherit_evidence('other_model', 'push_T', 'head_camera')
        meta, _ = self.store.read_tool('camera_model', 'general')
        self.assertEqual({e['source']['code_sha256'] for e in meta['evidence']}, {meta['sha256']})
        # a doc-only revision keeps the evidence; a code change drops what was gathered with other code
        self.assertNotIn('removed', self.store.write_tool('camera_model', CAMERA, CAMERA_DOC + ' Metres.', 'doc'))
        changed = self.store.write_tool('camera_model', CAMERA + '\nSCALE = 1\n', CAMERA_DOC, 'constant')
        self.assertIn('2 inherited evidence entries were for other code and were removed', changed)
        self.store.write_tool('camera_model', CAMERA, CAMERA_DOC, 'back to the source code')
        self.store.inherit_evidence('camera_model', 'stack_bowls', 'head_camera')
        self.store.inherit_evidence('camera_model', 'push_T', 'head_camera')
        self.store.write_tool('unsupported_model', CAMERA, CAMERA_DOC, 'no evidence')
        self.assertEqual(self.store.problems(), [])
        manifest = self.store.snapshot(run_checker=source_checker(self.library), full=True, label='general',
                                       run_kinds=self.library.run_kinds())
        self.assertEqual(manifest['excluded_tools'], [{'tool': 'fitted_model', 'task': 'general',
                                                       'reason': 'no valid evidence'},
                                                      {'tool': 'unsupported_model', 'task': 'general',
                                                       'reason': 'no valid evidence'}])
        folder = self.root / 'snapshots' / manifest['id']
        self.assertEqual(audit_general(folder), [])
        frozen = Knowledge(folder)
        # an unseen task lists and reads the general tool; a task with its own tool of that name keeps its own
        line = frozen.tool_lines('align_blocks')[0]
        self.assertTrue(line.startswith('- camera_model (general) [pixel_to_table] pixel_to_table(u, v, height=0.0)'),
                        line)
        self.assertIn('judged effective on 2 layouts of 2 tasks', line)
        # importing the tool lists the layouts task by task
        self.assertIn('judged effective on layouts push_T 2 / stack_bowls 2', frozen.show_tool('camera_model', 'align_blocks'))
        meta, code = frozen.read_tool('camera_model', 'align_blocks')
        self.assertEqual((meta['task'], code), ('general', CAMERA))
        self.assertEqual(frozen.tool_paths('camera_model', 'align_blocks', resolve=True)[0],
                         folder / 'tools' / 'general' / 'camera_model.py')
        self.assertIn('Tools for this task', frozen.prompt_text('align_blocks'))

    def test_the_snapshot_counts_only_evidence_still_found_in_its_source(self):
        self.store.write_skill('grasp.rim-side', GENERAL_SKILL, 'merged')
        self.store.inherit_evidence('grasp.rim-side', 'stack_bowls', 'grasp.bowl-rim')
        self.store.write_skill('check.unsupported', GENERAL_SKILL, 'no evidence yet')
        check = source_checker(self.library)
        meta, _ = self.store.read_skill('grasp.rim-side')
        entry = meta['evidence'][0]
        self.assertIsNone(check(entry))
        self.assertEqual(check({k: v for k, v in entry.items() if k != 'source'}), 'not inherited from a source')
        self.assertIn('another snapshot', check({**entry, 'source': {**entry['source'], 'snapshot': 'old'}}))
        self.assertIn('not among the valid', check({**entry, 'ref': 'frame_000099'}))
        manifest = self.store.snapshot(run_checker=check, full=True, label='general',
                                       run_kinds=self.library.run_kinds())
        self.assertEqual(manifest['excluded_skills'], [{'skill': 'check.unsupported', 'reason': 'no valid evidence'}])
        folder = self.root / 'snapshots' / manifest['id']
        self.assertEqual(audit_general(folder), [])
        for index in (folder / 'INDEX.md', self.root / 'INDEX.md'):
            text = index.read_text()
            self.assertTrue(text.startswith('# Skill index (generated)\n\n## general\n- '), text)
            self.assertIn('grasp.rim-side [manipulation] (general)', text)
            self.assertEqual(text.count('## '), 1, text)  # one section, no task names
        self.assertEqual(sorted(path.name for path in (folder / 'skills').iterdir()), ['grasp.rim-side.md'])
        line = Knowledge(folder).index_lines(None)[0]
        self.assertTrue(line.endswith('— judged effective on layouts 2; failed on 2 (evidence: fresh 1 effective 1 failed)'),
                        line)
        self.assertFalse((folder / 'task_briefs').exists() or (folder / 'tools').exists())

    def test_the_audit_refuses_more_than_general_skills(self):
        folder = self.fx.root / 'audit'
        (folder / 'skills').mkdir(parents=True)
        (folder / 'tools' / 'push_T').mkdir(parents=True)
        (folder / 'tools' / 'push_T' / 't.py').write_text('x = 1')
        (folder / 'skills' / 'grasp.t.md').write_text(task_skill('push_T'))
        (folder / 'skills' / 'grasp.u.md').write_text(GENERAL_SKILL.replace('T-shaped', 'solve_equation'))
        (folder / 'tools' / 'general').mkdir()
        (folder / 'tools' / 'general' / 'm.py').write_text('# as in pour_by_language\nx = 1\n')
        (folder / 'INDEX.md').write_text('## general_pickup\n')
        problems = audit_general(folder)
        self.assertEqual(len(problems), 5, problems)
        self.assertTrue(any('m.py names pour_by_language' in p for p in problems))
        self.assertTrue(any('INDEX.md names general_pickup' in p for p in problems))
        self.assertTrue(any('task skill (push_T)' in p for p in problems))
        self.assertTrue(any('names solve_equation' in p for p in problems))


class CandidateTest(unittest.TestCase):
    def setUp(self):
        self.fx = Sources()
        self.fx.build()
        self.library = SourceLibrary(self.fx.view, ['stack_bowls'])

    def tearDown(self):
        self.fx.close()

    def test_candidates_are_checked(self):
        row = {'name': 'grasp.rim-side', 'text': GENERAL_SKILL, 'sources': ['grasp.bowl-rim'],
               'why': 'Rims recur on many containers.'}
        self.assertEqual(check_candidate(row, self.library, 'stack_bowls')['type'], 'manipulation')
        for change, match in (({'text': GENERAL_SKILL.replace('tasks: []', 'tasks: [stack_bowls]')}, 'general'),
                              ({'text': GENERAL_SKILL.replace('tasks: []\n', '')}, 'general'),
                              ({'sources': ['grasp.t-stem']}, 'no skill or tool named'),
                              ({'sources': []}, 'sources lists'),
                              ({'why': 'As in pour_by_language.'}, 'may not name'),
                              ({'why': ''}, 'why must be'),
                              ({'name': 'Grasp'}, 'invalid candidate name'),
                              ({'text': GENERAL_SKILL.replace('## How\n', '## Way\n', 1)}, '## How')):
            with self.assertRaisesRegex(KnowledgeError, match):
                check_candidate({**row, **change}, self.library, 'stack_bowls')

    def test_collection_keeps_the_last_proposal_of_each_name_and_lists_refusals(self):
        workspace = self.fx.root / 'ws'
        workspace.mkdir()
        good = check_candidate({'name': 'grasp.rim-side', 'text': GENERAL_SKILL, 'sources': ['grasp.bowl-rim'],
                                'why': 'first'}, self.library, 'stack_bowls')
        lines = [json.dumps(good), json.dumps({**good, 'why': 'second'}), json.dumps({**good, 'name': 'Bad'}), '{']
        (workspace / 'candidates.jsonl').write_text('\n'.join(lines) + '\n')
        rows, refused = collect_candidates(self.library, 'stack_bowls', workspace)
        self.assertEqual([(row['name'], row['why']) for row in rows], [('grasp.rim-side', 'second')])
        self.assertEqual(len(refused), 2)
        path = self.fx.root / 'all.jsonl'
        path.write_text(json.dumps({'id': 'stack_bowls#1', **rows[0]}) + '\n')
        candidates = Candidates(path, ['perception'])
        self.assertEqual(candidates.listing(), [])
        self.assertIn('stack_bowls#1 [manipulation] stack_bowls: grasp.rim-side', Candidates(path).listing()[0])
        self.assertIn('Why general: second', Candidates(path).show('stack_bowls#1'))


class Gateway:
    def __init__(self, steps):
        self.model = ScriptedModel(steps)
        self.gateway = FakeGateway(self.model).__enter__()
        self.config = dict(DEFAULTS, base_url=self.gateway.base_url, api_key='sk-general-test-00000', api_retries=0)

    def close(self):
        self.gateway.__exit__(None, None, None)


PROPOSE = '''print(source_index("{task}"))
print(propose("grasp.rim-side", {text!r}, ["{skill}"], "rims recur on containers and blocks"))'''


class CampaignTest(unittest.TestCase):
    """The whole cross-task curation with a scripted model: sources, extraction, curation, review, snapshot."""

    def setUp(self):
        self.fx = Sources()
        self.release = self.fx.root / 'release.json'
        pins = {task: {'snapshot_id': json.loads((folder / 'manifest.json').read_text())['id']}
                for task, folder in self.fx.snapshots.items()}
        self.knowledge_root = self.fx.root / 'installed'
        for task, folder in self.fx.snapshots.items():
            shutil.copytree(folder, self.knowledge_root / task)
        # an unseen task pinned in the release is left out of the sources
        unseen, _ = source_snapshot(self.fx.root / 'unseen', 'align_blocks', 'push.blocks-row')
        shutil.copytree(unseen, self.knowledge_root / 'align_blocks')
        pins['align_blocks'] = {'snapshot_id': 'x'}
        self.release.write_text(json.dumps({'knowledge': {'ckpt_name': 'eval', 'tasks': pins}}))

    def tearDown(self):
        self.fx.close()

    def test_sources_extraction_curation_review_and_snapshot(self):
        from mibot_rua.general_campaign import GeneralCampaign
        other = str(self.fx.root / 'runs' / 'g1' / 'sources' / 'push_T' / 'source.json')
        listing = python('print(sorted(k for k in globals() if not k.startswith("_")))')
        sessions = str(self.fx.root / 'runs' / 'g1' / 'knowledge' / 'sessions')
        read_other = python('import os\n'
                            f'for attempt in (lambda: open({other!r}).read(), lambda: os.listdir({sessions!r})):\n'
                            '    try:\n        print(attempt())\n    except Exception as exc:\n        print(repr(exc))')
        steps = []
        for task, skill in (('push_T', 'grasp.t-stem'), ('stack_bowls', 'grasp.bowl-rim')):
            steps.append(response(listing if task == 'push_T' else read_other))
            steps += [response(python(PROPOSE.format(task=task, text=GENERAL_SKILL, skill=skill))),
                      response(call('end_session', summary=f'{task} done'))]
        curate = python('print(candidates())\n'
                        f'print(write_skill("grasp.rim-side", {GENERAL_SKILL!r}, "merged two candidates"))\n'
                        'print(inherit_evidence("grasp.rim-side", "stack_bowls", "grasp.bowl-rim"))\n'
                        'print(inherit_evidence("grasp.rim-side", "push_T", "grasp.t-stem"))')
        steps += [response(curate), response(call('end_session', summary='one skill')),
                  response(call('end_session', summary='reviewed'))]
        gw = Gateway(steps)
        try:
            campaign = GeneralCampaign(self.fx.root / 'runs', 'g1', gw.config)
            built = campaign.build_sources(self.release, self.knowledge_root)
            self.assertEqual((built['sources'], built['left_out']), (2, ['align_blocks']))
            extracted = campaign.extract(parallel=1)
            self.assertEqual({task: row['candidates'] for task, row in extracted['ran'].items()},
                             {'push_T': 1, 'stack_bowls': 1})
            self.assertEqual(campaign.extract()['ran'], {})  # completed extractions are not repeated
            payloads = gw.model.payloads
            self.assertEqual(len(payloads), 6)  # three requests per extraction session
            names = outputs_for(payloads[1], listing['call_id'])
            for helper in ('propose', 'source_index', 'source_skill', 'search_sources'):
                self.assertIn(f"'{helper}'", names)
            for absent in ('write_skill', 'inherit_evidence', 'add_evidence', 'robot', 'candidates', 'tool',
                           'write_tool'):
                self.assertNotIn(f"'{absent}'", names)
            denied = outputs_for(payloads[4], read_other['call_id'])
            self.assertEqual(denied.count('guard:'), 2, denied)  # another source; other sessions' files
            self.assertIn('Skills of stack_bowls:', user_texts(payloads[3])[0])
            self.assertNotIn('push_T', user_texts(payloads[3])[0])
            self.assertIn('practising the task stack_bowls', payloads[3]['instructions'])
            self.assertEqual(campaign.curate(groups=('manipulation',)), {'manipulation': 'completed'})
            opening, after = gw.model.payloads[-2], gw.model.payloads[-1]
            self.assertIn('This session handles the candidates of manipulation', opening['instructions'])
            self.assertIn('Candidates (2):', user_texts(opening)[0])
            self.assertIn('Created skill grasp.rim-side.', outputs_for(after, curate['call_id']))
            self.assertIn('Added 2 evidence entries', outputs_for(after, curate['call_id']))
            self.assertEqual(campaign.curate(release=True, allow_missing=True), {'review': 'completed'})
            self.assertIn('review of the whole library', gw.model.payloads[-1]['instructions'])
            for payload in gw.model.payloads:
                text = payload['instructions'] + json.dumps(payload['input'])
                self.assertEqual([task for task in UNSEEN_TASKS if task in text], [], payload['instructions'][:80])
            result = campaign.snapshot()
            self.assertEqual((result['skills'], result['problems']), (1, []))
            frozen = GeneralKnowledge(result['folder'])
            self.assertIn('judged effective on 2 layouts of 2 tasks', frozen.index_lines(None)[0])
            status = campaign.status()
            self.assertEqual((status['sources'], status['extracted'], status['candidates']), (2, 2, 2))
        finally:
            gw.close()

    def test_a_session_that_saw_an_unseen_task_keeps_the_knowledge_from_being_frozen(self):
        from mibot_rua.general_campaign import GeneralCampaign
        propose = python(PROPOSE.format(task='push_T', text=GENERAL_SKILL, skill='grasp.t-stem')
                         + '\nopen("candidates.jsonl", "a").write(\'{"body": "x"}\\n\')')
        dig = python('import mibot_rua.tasks\nprint(mibot_rua.tasks.OFFICIAL_DIMENSIONS)')
        write = python(f'print(write_skill("grasp.rim-side", {GENERAL_SKILL!r}, "merged"))\n'
                       'print(inherit_evidence("grasp.rim-side", "push_T", "grasp.t-stem"))')
        gw = Gateway([response(propose), response(call('end_session', summary='done')),
                      response(dig), response(write), response(call('end_session', summary='done'))])
        try:
            campaign = GeneralCampaign(self.fx.root / 'runs', 'g3', gw.config)
            campaign.build_sources(self.release, self.knowledge_root)
            ran = campaign.extract(['push_T'], parallel=1)['ran']
            self.assertEqual(ran, {'push_T': {'status': 'completed', 'candidates': 1, 'refused': 1}})
            self.assertEqual(campaign.curate(groups=('manipulation',), allow_missing=True),
                             {'manipulation': 'completed'})
            self.assertEqual(campaign.curate(groups=('manipulation',), allow_missing=True),
                             {'manipulation': 'already done'})
            with self.assertRaisesRegex(ValueError, 'saw or wrote text of tasks evaluated unseen'):
                campaign.snapshot()
            self.assertEqual(campaign.events('snapshot'), [])
            # moving the session away does not get past the audit
            sessions = campaign.knowledge_dir / 'sessions'
            moved = self.fx.root / 'moved'
            moved.mkdir()
            curation = next(path for path in sessions.iterdir() if path.name.startswith('general_manipulation'))
            curation.rename(moved / curation.name)
            with self.assertRaisesRegex(ValueError, 'recorded sessions are missing'):
                campaign.snapshot()
            (moved / curation.name).rename(curation)
            # a reviewer may accept the hits with a reason: frozen, and logged
            result = campaign.snapshot(accept='the model printed the task table; no skill uses it')
            self.assertEqual((result['session_audit'], result['skills']), ('accepted', 1))
            self.assertEqual(campaign.events('audit_accepted')[-1]['reason'],
                             'the model printed the task table; no skill uses it')
        finally:
            gw.close()

    def test_an_extraction_at_its_call_cap_keeps_its_candidates(self):
        from mibot_rua.general_campaign import GeneralCampaign
        propose = python(PROPOSE.format(task='push_T', text=GENERAL_SKILL, skill='grasp.t-stem'))
        gw = Gateway([response(propose)])
        try:
            campaign = GeneralCampaign(self.fx.root / 'runs', 'g2', gw.config)
            campaign.build_sources(self.release, self.knowledge_root)
            result = campaign.extract(['push_T'], parallel=1, max_calls=1)
            self.assertEqual(result['ran'], {'push_T': {'status': 'call_limit', 'candidates': 1, 'refused': 0}})
            self.assertEqual(campaign.extract(['push_T'])['ran'], {})  # done: not repeated
        finally:
            gw.close()

    def test_the_prompts_name_no_task_evaluated_unseen(self):
        for name in ('general_extraction.md', 'general_curation.md', 'general_review.md'):
            text = context.read_prompt(name)
            self.assertEqual([task for task in UNSEEN_TASKS if task in text], [], name)
        from mibot_rua.knowledge.sessions import SourceExtraction
        with self.assertRaisesRegex(ValueError, 'never a source'):
            SourceExtraction(self.fx.root / 'runs' / 'g1', 'align_blocks', dict(DEFAULTS), self.fx.view)


class MarkerTest(unittest.TestCase):
    def test_markers_catch_names_and_instruction_text_but_not_ordinary_phrases(self):
        markers = unseen_markers()
        for present in ('pour_by_language', 'pour-by-language', 'pour by language', 'general_pickup',
                        'use the set square to push the three blocks into a straight'):
            self.assertIn(present, markers)
        for absent in ('general pickup', 'align blocks', 'then reset the robot arm', 'objects into the middle basket'):
            self.assertNotIn(absent, markers)

    def test_an_older_source_view_is_refused(self):
        fx = Sources()
        try:
            fx.build()
            source = fx.view / 'push_T' / 'source.json'
            fx.view.joinpath('push_T').chmod(0o755)
            source.chmod(0o644)
            source.write_text(json.dumps({**json.loads(source.read_text()), 'schema': 'mibot_rua_general_sources/1'}))
            with self.assertRaisesRegex(KnowledgeError, 'built by older code'):
                SourceLibrary(fx.view)
        finally:
            fx.close()


class EvaluationTest(unittest.TestCase):
    """An unseen task reads the general snapshot through the same evaluation path as any other task."""

    def setUp(self):
        self.fx = Sources()
        self.fx.build()
        library = SourceLibrary(self.fx.view)
        root = self.fx.root / 'campaign' / 'knowledge'
        store = GeneralKnowledge(root, {'run_id': 'g', 'session': 'general'}, library, writable=True)
        store.write_skill('grasp.rim-side', GENERAL_SKILL, 'merged')
        store.inherit_evidence('grasp.rim-side', 'stack_bowls', 'grasp.bowl-rim')
        store.write_tool('camera_model', CAMERA, CAMERA_DOC, 'agreed')
        store.inherit_evidence('camera_model', 'stack_bowls', 'head_camera')
        manifest = store.snapshot(run_checker=source_checker(library), full=True, label='general',
                                  run_kinds=library.run_kinds())
        self.general = root / 'snapshots' / manifest['id']

    def tearDown(self):
        self.fx.close()

    def test_load_knowledge_falls_back_to_the_general_snapshot(self):
        from mibot_rua import submission
        knowledge = self.fx.root / 'knowledge'
        shutil.copytree(self.fx.snapshots['stack_bowls'], knowledge / 'stack_bowls')
        shutil.copytree(self.general, knowledge / 'general')
        policy = self.fx.root / 'policy'
        policy.mkdir()

        def pin(folder):
            return {'snapshot_id': json.loads((folder / 'manifest.json').read_text())['id']}
        release = {'ckpt_name': 'eval', 'tasks': {'stack_bowls': pin(knowledge / 'stack_bowls')}}
        (policy / 'release.json').write_text(json.dumps({'knowledge': release}))
        with self.assertRaisesRegex(submission.InfrastructureFailure, 'pins no snapshot of align_blocks'):
            submission.load_knowledge('align_blocks', knowledge, policy)
        general_pin = {**pin(knowledge / 'general'), 'tasks': sorted(UNSEEN_TASKS)}
        (policy / 'release.json').write_text(json.dumps({'knowledge': {**release, 'general': general_pin}}))
        with self.assertRaisesRegex(submission.InfrastructureFailure, 'pins no snapshot of push_T'):
            submission.load_knowledge('push_T', knowledge, policy)  # a practised task never falls back
        own = submission.load_knowledge('stack_bowls_random', knowledge, policy)
        self.assertEqual((own['task'], own['scope']), ('stack_bowls', 'task'))
        general = submission.load_knowledge('align_blocks', knowledge, policy)
        self.assertEqual((general['task'], general['scope'], Path(general['root']).name),
                         ('align_blocks', 'general', 'general'))
        text = Knowledge(general['root']).prompt_text('align_blocks')
        self.assertIn('Task brief: nothing learned yet.', text)
        self.assertIn('grasp.rim-side [manipulation] (general)', text)
        self.assertIn('camera_model (general) [pixel_to_table]', text)
        os.chmod(knowledge / 'general' / 'skills' / 'grasp.rim-side.md', 0o644)
        (knowledge / 'general' / 'skills' / 'grasp.rim-side.md').write_text('changed')
        with self.assertRaisesRegex(submission.InfrastructureFailure, 'failed verification'):
            submission.load_knowledge('align_blocks', knowledge, policy)

    def test_an_unseen_task_episode_opens_with_the_general_skills_and_no_prior(self):
        from mibot_rua.tests.test_submission import HAVE_DEPS, SubmissionFixture, env
        if not HAVE_DEPS:
            self.skipTest('needs numpy, scipy and pyyaml')
        from mibot_rua.tasks import OFFICIAL_TASK_INSTRUCTIONS
        use = python('print(tool("camera_model").pixel_to_table(100, 200))')
        fx = SubmissionFixture([response(use), response(call('finish', summary='x', self_assessment='fail'))])
        try:
            shutil.copytree(self.general, fx.knowledge / 'general')
            general = {'snapshot_id': json.loads((self.general / 'manifest.json').read_text())['id'],
                       'tasks': sorted(UNSEEN_TASKS)}
            fx.pin_knowledge({'ckpt_name': 'fixture', 'tasks': {'stack_bowls': fx.pin}, 'general': general})
            fx.run(env(task_name='align_blocks', instruction=OFFICIAL_TASK_INSTRUCTIONS['align_blocks']))
            used = outputs_for(fx.model.payloads[1], use['call_id'])
            self.assertIn('Tool camera_model [general; active; defines pixel_to_table]', used)
            self.assertIn('[0.1, 0.2]', used)
            payload = fx.model.payloads[0]
            opening = payload['instructions'] + '\n'.join(user_texts(payload))
            self.assertIn('grasp.rim-side [manipulation] (general)', opening)
            self.assertIn('Task brief: nothing learned yet.', opening)
            self.assertIn('camera_model (general) [pixel_to_table]', opening)
            self.assertIn(OFFICIAL_TASK_INSTRUCTIONS['align_blocks'], opening)
            self.assertNotIn('Authorized prior', opening)
            record = json.loads(next((fx.runs / 'align_blocks').glob('ep-*/submission_episode.json')).read_text())
            self.assertEqual((record['knowledge_task'], record['knowledge_scope'], record['knowledge_snapshot']),
                             ('align_blocks', 'general', general['snapshot_id']))
        finally:
            fx.close()

    def test_the_export_packs_the_general_snapshot_and_keeps_unseen_tasks_without_their_own(self):
        from submission import export
        out = self.fx.root / 'dataset'
        pins = self.fx.root / 'pins.json'
        # the fixture's practised snapshot states the fixture prior, not the one in priors.json; the release check
        # of the brief is tested in test_priors.py
        original = context.load_priors
        context.load_priors = lambda: {'stack_bowls': PRIOR}
        try:
            export.main(['knowledge', '--ckpt', 'eval', '--out', str(out), '--pins', str(pins),
                         f'stack_bowls={self.fx.snapshots["stack_bowls"]}', f'general={self.general}'])
        finally:
            context.load_priors = original
        written = json.loads(pins.read_text())
        self.assertEqual(sorted(written['tasks']), ['stack_bowls'])
        self.assertEqual(written['general']['archive'], 'knowledge/eval/general.tar.gz')
        self.assertEqual(written['general']['tasks'], sorted(UNSEEN_TASKS))
        with self.assertRaisesRegex(ValueError, 'no knowledge for'):  # a release names every task's knowledge
            export.write_policy(self.fx.root / 'policy', written, allow_dirty=True, commit='0123456789abcdef0000')
        self.assertTrue((out / 'knowledge' / 'eval' / 'general.tar.gz').is_file())
        unseen, _ = source_snapshot(self.fx.root / 'unseen', 'align_blocks', 'push.blocks-row')
        for extra in ([f'general={self.general}'], []):  # with or without general knowledge
            with self.assertRaisesRegex(ValueError, 'get no snapshot of their own: align_blocks'):
                export.main(['knowledge', '--ckpt', 'eval', '--out', str(out), f'align_blocks={unseen}', *extra])
        with self.assertRaisesRegex(ValueError, 'not general knowledge only'):
            export.main(['knowledge', '--ckpt', 'eval', '--out', str(out),
                         f'general={self.fx.snapshots["stack_bowls"]}'])


if __name__ == '__main__':
    unittest.main()
