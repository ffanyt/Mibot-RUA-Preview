"""The long-horizon tasks run on the same harness as the Precision tasks."""
import tempfile
import unittest

from mibot_rua.episode import RUN_ID, validate
from mibot_rua.manager import CAMPAIGN_NAME, Campaign
from mibot_rua.runtime import context
from mibot_rua.holdout import registered_holdout
from mibot_rua.tasks import LONG_HORIZON_TASKS, OFFICIAL_DEMOS, OFFICIAL_TASK_INSTRUCTIONS, PRECISION_TASKS, TASKS
from mibot_rua.tests.evaluation_records import record_official_evaluation


def spec(task, split='development', seed=0, layout=0):
    return {'run_id': f'{task}_lh_001_l{layout}', 'task': task, 'seed': seed, 'layout_id': layout,
            'split': split, 'runs_root': None}


class LongHorizonTaskTest(unittest.TestCase):
    def test_the_eight_tasks_are_registered_next_to_the_precision_tasks(self):
        self.assertEqual(len(LONG_HORIZON_TASKS), 8)
        self.assertEqual(set(LONG_HORIZON_TASKS) & set(PRECISION_TASKS), set())
        for task in LONG_HORIZON_TASKS:
            self.assertIn(task, TASKS)
            self.assertTrue(OFFICIAL_TASK_INSTRUCTIONS[task])
            self.assertIn(task, OFFICIAL_DEMOS)

    def test_the_split_rules_apply_unchanged(self):
        for task in LONG_HORIZON_TASKS:
            validate(spec(task, layout=0))
            validate(spec(task, layout=25))
            validate(spec(task, layout=26))  # development may use any seed-0 layout
            with self.assertRaises(ValueError):
                validate(spec(task, layout=-1))
            with self.assertRaises(ValueError):
                validate(spec(task, seed=1))
            with tempfile.TemporaryDirectory() as runs:
                evaluation = {**spec(task, split='evaluation', seed=1, layout=27), 'runs_root': runs, 'snapshot': 's1'}
                with self.assertRaises(ValueError):  # seeds 1 and 2 are unseen until the official evaluation
                    validate(evaluation)
                record_official_evaluation(runs, task, 's1')
                validate(evaluation)

    def test_each_task_has_distinct_registered_holdout_episodes(self):
        for task in LONG_HORIZON_TASKS:
            episodes = registered_holdout(task)
            self.assertEqual({e['seed'] for e in episodes}, {1, 2}, task)
            if task == 'play_tic_tac_toe':
                # It installs the same board for every seed and layout ID; its episodes differ in the opponent's
                # random moves, which RoboDojo seeds with the layout index (so the indices differ).
                self.assertEqual(len({e['layout_id'] for e in episodes}), len(episodes))
            else:
                self.assertEqual(len({(e['seed'], e['layout_id']) for e in episodes}), len(episodes), task)

    def test_each_task_prior_is_in_the_development_prompt(self):
        priors = context.load_priors()
        for task in LONG_HORIZON_TASKS:
            prior = priors.get(task)
            if not prior:
                continue
            episode = {'task': task, 'seed': 0, 'layout_id': 3, 'split': 'development'}
            text = context.task_section(episode, OFFICIAL_TASK_INSTRUCTIONS[task], prior)
            self.assertIn('Authorized prior: ' + prior, text)

    def test_campaign_and_run_ids_fit_the_name_rules(self):
        with tempfile.TemporaryDirectory() as root:
            for task in LONG_HORIZON_TASKS:
                name = f'lh1-{task}'
                self.assertTrue(CAMPAIGN_NAME.fullmatch(name))
                Campaign(root, name, task, {'model': 'm'})
                self.assertTrue(RUN_ID.fullmatch(f'{task}_{name}_123_l25'))
                self.assertTrue(RUN_ID.fullmatch(f'holdout_{task}_{name}_0123abcd_s2_l54_a9'))

    def test_the_prompts_say_the_demonstration_is_not_necessarily_the_best_way(self):
        video = context.read_prompt('video.md').format(task='make_kong', instruction='x', details='')
        self.assertIn('not necessarily the best', video)
        self.assertIn('not necessarily the best', context.read_prompt('development.md'))


if __name__ == '__main__':
    unittest.main()
