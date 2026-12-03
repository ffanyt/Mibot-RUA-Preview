"""The Open and Memory tasks run on the same harness."""
import tempfile
import unittest

from mibot_rua.episode import validate
from mibot_rua.runtime import context
from mibot_rua.holdout import registered_holdout
from mibot_rua.tasks import (GENERALIZATION_TASKS, LONG_HORIZON_TASKS, OFFICIAL_DEMOS, OFFICIAL_DIMENSIONS,
                      OFFICIAL_TASK_INSTRUCTIONS, OPEN_MEMORY_TASKS, PRECISION_TASKS, TASKS, video_url)
from mibot_rua.tests.evaluation_records import record_official_evaluation


def spec(task, split='development', seed=0, layout=0, **extra):
    return {'run_id': f'{task}_om_001_l{layout}', 'task': task, 'seed': seed, 'layout_id': layout,
            'split': split, 'runs_root': None, **extra}


class OpenMemoryTaskTest(unittest.TestCase):
    def test_the_thirteen_tasks_are_registered_in_their_own_group(self):
        self.assertEqual(len(OPEN_MEMORY_TASKS), 13)
        for group in (PRECISION_TASKS, LONG_HORIZON_TASKS, GENERALIZATION_TASKS):
            self.assertEqual(set(OPEN_MEMORY_TASKS) & set(group), set())
        self.assertEqual(TASKS[-13:], OPEN_MEMORY_TASKS)
        self.assertIn('pour_by_language', PRECISION_TASKS)  # registered there before the Open and Memory tasks
        for task in OPEN_MEMORY_TASKS:
            self.assertTrue(OFFICIAL_TASK_INSTRUCTIONS[task])
            self.assertEqual(video_url(task),
                             f'https://robodojo-benchmark.com/doc/videos/tasks/{OFFICIAL_DEMOS[task]}.mp4')
        self.assertEqual(OFFICIAL_DEMOS['swap_T'], 'swap-t')

    def test_the_official_dimensions_cover_the_42_benchmark_tasks(self):
        self.assertEqual({name: len(tasks) for name, tasks in OFFICIAL_DIMENSIONS.items()},
                         {'Generalization': 12, 'Precision': 8, 'Long-Horizon': 8, 'Memory': 6, 'Open': 8})
        benchmark = [task for tasks in OFFICIAL_DIMENSIONS.values() for task in tasks]
        self.assertEqual(len(set(benchmark)), 42)
        self.assertEqual(set(benchmark) - set(TASKS), set())
        self.assertEqual(set(OFFICIAL_DIMENSIONS['Open']) | set(OFFICIAL_DIMENSIONS['Memory']),
                         set(OPEN_MEMORY_TASKS) | {'pour_by_language'})
        self.assertEqual({task for task in TASKS if task not in benchmark},
                         {task for task in GENERALIZATION_TASKS if task.endswith('_random')})

    def test_each_task_has_distinct_holdout_episodes(self):
        for task in OPEN_MEMORY_TASKS:
            episodes = registered_holdout(task)
            self.assertEqual({e['seed'] for e in episodes}, {1, 2}, task)
            self.assertEqual(len({(e['seed'], e['layout_id']) for e in episodes}), len(episodes), task)

    def test_holdout_episodes_need_no_particular_layout_numbers(self):
        self.assertIn((1, 14), [(e['seed'], e['layout_id']) for e in registered_holdout('press_by_number')])
        validate(spec('press_by_number', 'evaluation', 1, 14, official=True))
        with tempfile.TemporaryDirectory() as runs:
            other = spec('press_by_number', 'evaluation', 1, 5, runs_root=runs, snapshot='s1')
            with self.assertRaises(ValueError):  # no seed-1/2 episode before the official evaluation
                validate(other)
            record_official_evaluation(runs, 'press_by_number', 's1')
            validate(other)
            validate({**other, 'layout_id': 14})  # the holdout episode itself, after its official result
        with self.assertRaises(ValueError):
            validate(spec('swap_blocks', 'evaluation', 0, 3))  # seed 0 is for development
        validate(spec('swap_blocks', layout=54))  # development may use every seed-0 layout

    def test_open_tasks_get_no_task_specific_text(self):
        """The Open tasks are evaluated unseen: no task-specific text at all; they read only the general knowledge.
        A Memory task's prior, if it has one, appears in its development task section."""
        from mibot_rua.tasks import OFFICIAL_DIMENSIONS
        self.assertEqual(set(OFFICIAL_DIMENSIONS['Open']) & set(context.load_priors()), set())
        for task in OFFICIAL_DIMENSIONS['Open']:
            episode = {'task': task, 'seed': 1, 'layout_id': 3, 'split': 'evaluation', 'step_limit': 200}
            text = context.task_section(episode, OFFICIAL_TASK_INSTRUCTIONS[task], context.load_priors().get(task))
            self.assertNotIn('Authorized prior', text)
        for task in OFFICIAL_DIMENSIONS['Memory']:
            prior = context.load_priors().get(task)
            episode = {'task': task, 'seed': 0, 'layout_id': 3, 'split': 'development'}
            text = context.task_section(episode, OFFICIAL_TASK_INSTRUCTIONS[task], prior)
            if prior:
                self.assertIn('Authorized prior: ' + prior, text)
            else:
                self.assertNotIn('Authorized prior', text)


if __name__ == '__main__':
    unittest.main()
