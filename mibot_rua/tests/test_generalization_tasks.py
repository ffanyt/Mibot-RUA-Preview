"""The Generalization tasks: standard and `_random` variants on the same harness."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from mibot_rua.episode import RUN_ID, decision_hook, validate
from mibot_rua.manager import CAMPAIGN_NAME
from mibot_rua.runtime import context, tools
from mibot_rua.holdout import registered_holdout
from mibot_rua.tasks import (GENERALIZATION_DIMENSION_TASKS, GENERALIZATION_TASKS, OFFICIAL_DEMOS, OFFICIAL_DIMENSIONS,
                      OFFICIAL_TASK_INSTRUCTIONS, RANDOM_VARIANT, STANDARD_VARIANT, TASKS, video_url)
from mibot_rua.tests.evaluation_records import record_official_evaluation


def spec(task, split='development', seed=0, layout=0):
    return {'run_id': f'{task}_g_001_l{layout}', 'task': task, 'seed': seed, 'layout_id': layout,
            'split': split, 'runs_root': None}


class GeneralizationTaskTest(unittest.TestCase):
    def test_every_family_has_a_standard_and_a_random_variant(self):
        self.assertEqual(len(GENERALIZATION_TASKS), 23)  # make_toast was already a Precision-group task
        self.assertEqual(len(RANDOM_VARIANT), 12)
        self.assertEqual(RANDOM_VARIANT['make_toast'], 'make_toast_random')
        for standard, variant in RANDOM_VARIANT.items():
            self.assertEqual(STANDARD_VARIANT[variant], standard)
            self.assertIn(standard, TASKS)
            self.assertIn(variant, TASKS)
            same = standard != 'sweep_blocks'  # its random variant sweeps "the objects"
            self.assertEqual(OFFICIAL_TASK_INSTRUCTIONS[standard] == OFFICIAL_TASK_INSTRUCTIONS[variant], same)
        self.assertEqual(video_url('push_T'), 'https://robodojo-benchmark.com/doc/videos/tasks/push-t.mp4')
        self.assertEqual(OFFICIAL_DEMOS['push_T_random'], 'push-t-random')

    def test_full_task_names_keep_every_derived_run_id_valid(self):
        campaign = 'c' * 48  # the longest campaign name
        self.assertTrue(CAMPAIGN_NAME.fullmatch(campaign))
        self.assertFalse(CAMPAIGN_NAME.fullmatch(campaign + 'c'))
        for task in TASKS:  # run IDs and evaluation names spell out the task (no short names)
            self.assertTrue(RUN_ID.fullmatch(f'{task}_{campaign}_1234_l64'))
            name = f'holdout_{task}_{campaign}_{"0" * 8}'
            self.assertTrue(RUN_ID.fullmatch(name))
            self.assertTrue(RUN_ID.fullmatch(f'{name}_s2_l64_a9'))

    def test_each_variant_has_its_own_holdout_episodes(self):
        for task in GENERALIZATION_TASKS:
            episodes = registered_holdout(task)
            self.assertEqual({e['seed'] for e in episodes}, {1, 2}, task)
            self.assertEqual(len({(e['seed'], e['layout_id']) for e in episodes}), len(episodes), task)

    def test_development_runs_on_the_standard_variant_over_all_seed_0_layouts(self):
        validate(spec('push_T', layout=0))
        validate(spec('push_T', layout=54))
        with self.assertRaises(ValueError):
            validate(spec('push_T', layout=-1))
        for variant in STANDARD_VARIANT:
            with self.assertRaises(ValueError) as caught:
                validate(spec(variant))
            self.assertIn('standard variant', str(caught.exception))

    def test_the_random_variant_is_protected_by_its_own_official_evaluation(self):
        with tempfile.TemporaryDirectory() as runs:
            def evaluation(task, seed, layout):
                return {**spec(task, split='evaluation', seed=seed, layout=layout), 'runs_root': runs, 'snapshot': 's1'}
            record_official_evaluation(runs, 'push_T', 's1')  # the standard variant's evaluation is not enough
            with self.assertRaises(ValueError):
                validate(evaluation('push_T_random', 1, 29))
            validate(evaluation('push_T', 1, 40))
            record_official_evaluation(runs, 'push_T_random', 's1')
            validate(evaluation('push_T_random', 1, 29))


class GeneralizationDimensionTest(unittest.TestCase):
    """The Generalization dimension: its twelve standard tasks and their `_random` variants."""

    def test_the_dimension_holds_every_family_and_its_random_variant(self):
        self.assertEqual(set(GENERALIZATION_DIMENSION_TASKS), set(GENERALIZATION_TASKS) | {'make_toast'})
        self.assertEqual(len(GENERALIZATION_DIMENSION_TASKS), 24)
        for standard in OFFICIAL_DIMENSIONS['Generalization']:
            self.assertIn(RANDOM_VARIANT[standard], GENERALIZATION_DIMENSION_TASKS)

    def test_registered_holdout_refuses_an_invalid_registration(self):
        def holdout(episodes, task='push_T'):
            with mock.patch('pathlib.Path.read_text', return_value=json.dumps({'episodes': episodes})):
                return registered_holdout(task)

        valid = {'push_T': [[1, 26], [2, 26], [1, 27]], 'stack_bowls': [[1, 26]]}
        self.assertEqual(holdout(valid), [{'task': 'push_T', 'seed': 1, 'layout_id': 26},
                                          {'task': 'push_T', 'seed': 2, 'layout_id': 26},
                                          {'task': 'push_T', 'seed': 1, 'layout_id': 27}])  # in their order
        self.assertRaises(ValueError, holdout, {'stack_bowls': [[1, 26]]})  # none of this task
        for pairs in ([],
                      [[1, 26], [1, 26]],  # a repeated (seed, layout)
                      [[0, 26]],  # seed 0 is the exploration seed
                      [[3, 26]],
                      [[1, -1]],
                      [[1, '26']],
                      [[True, 26]],
                      [[1, 26, 0]],
                      [{'seed': 1, 'layout_id': 26}]):
            with self.assertRaises(ValueError, msg=pairs):
                holdout({'push_T': pairs, 'stack_bowls': [[1, 26]]})

    def test_an_official_evaluation_with_extra_results_still_opens_seeds_1_and_2(self):
        # An official evaluation that covers every registered episode (here with extra unregistered results) keeps its
        # snapshot's further seed-1/2 runs allowed; one missing a registered episode does not.
        registered = [(e['seed'], e['layout_id']) for e in registered_holdout('stack_bowls')]
        extra = [pair for pair in ((1, 29), (1, 28), (2, 28), (2, 29)) if pair not in registered][:2]
        with tempfile.TemporaryDirectory() as runs:
            def write(name, pairs):
                folder = Path(runs) / name
                folder.mkdir()
                (folder / 'evaluation.json').write_text(json.dumps({
                    'official': True, 'task': 'stack_bowls', 'snapshot': 's1',
                    'results': [{'seed': s, 'layout_id': l, 'status': 'completed'} for s, l in pairs]}))
            other = {**spec('stack_bowls', split='evaluation', seed=1, layout=29), 'runs_root': runs, 'snapshot': 's1'}
            write('holdout_stack_bowls_partial_s1', registered[:-1] + extra)  # the last registered one missing
            with self.assertRaises(ValueError):
                validate(other)
            write('holdout_stack_bowls_c1_s1', registered[1:] + extra)  # the first registered one missing
            with self.assertRaises(ValueError):
                validate(other)
            write('holdout_stack_bowls_c2_s1', registered + extra)
            validate(other)

    def test_the_developer_report_counts_the_registered_episodes_of_an_official_evaluation(self):
        from mibot_rua.report import build
        with tempfile.TemporaryDirectory() as runs:
            folder = Path(runs) / 'holdout_stack_bowls_c1_s1'
            folder.mkdir()
            registered = [(e['seed'], e['layout_id']) for e in registered_holdout('stack_bowls')]
            extra = [pair for pair in ((1, 29), (1, 28), (2, 28), (2, 29)) if pair not in registered][:2]
            results = [{'seed': s, 'layout_id': l, 'status': 'completed',
                        'external_result': {'benchmark_success': (s, l) in extra}} for s, l in registered + extra]
            (folder / 'evaluation.json').write_text(json.dumps({'official': True, 'task': 'stack_bowls',
                                                                'snapshot': 's1', 'results': results}))
            self.assertEqual(build(folder)['evaluation'], {'snapshot': 's1', 'episodes': len(registered),
                                                            'successes': 0, 'unregistered': 2})


class DevelopmentLayoutTest(unittest.TestCase):
    def test_the_task_section_lists_the_development_layouts(self):
        episode = {'task': 'push_T', 'seed': 0, 'layout_id': 3, 'split': 'development', 'development_layouts': 55}
        text = context.task_section(episode, OFFICIAL_TASK_INSTRUCTIONS['push_T'])
        self.assertIn('- Development layouts of this task: seed 0, layouts 0 to 54.', text)
        evaluation = {**episode, 'split': 'evaluation', 'seed': 1, 'layout_id': 26}
        self.assertNotIn('Development layouts', context.task_section(evaluation, 'x'))

    def test_switch_layout_needs_a_development_layout_of_the_task(self):
        base = {'decision': 'switch_layout', 'replay_to': None, 'handoff': 'h'}
        with self.assertRaises(ValueError):
            tools.validate('plan_next_episode', {**base, 'layout_id': -1})
        self.assertEqual(tools.validate('plan_next_episode', {**base, 'layout_id': 40})['layout_id'], 40)
        with tempfile.TemporaryDirectory() as root:
            run_dir = Path(root) / 'ep1'
            run_dir.mkdir()
            hook = decision_hook(run_dir, {'run_id': 'ep1', 'task': 'push_T', 'seed': 0, 'layout_id': 1}, 30)
            with self.assertRaises(ValueError) as caught:
                hook({**base, 'layout_id': 30})
            self.assertIn('from 0 to 29', str(caught.exception))
            hook({**base, 'layout_id': 29})
            self.assertEqual(json.loads((run_dir / 'handoff.json').read_text())['next_layout_id'], 29)


if __name__ == '__main__':
    unittest.main()
