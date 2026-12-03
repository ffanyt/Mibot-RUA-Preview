"""The end-rule line of the readiness review: computed from the episode rows, guidance only."""
import unittest

from mibot_rua import history


def rec(layout, success, steps, budget=800, score=None):
    return {'run_id': f'r{layout}{steps}', 'layout_id': layout,
            'external_result': {'official_score': 1.0 if success else (score or 0.0), 'benchmark_success': success,
                                'physical_steps': steps, 'benchmark_step_limit': budget}}


class ReadinessTest(unittest.TestCase):
    def test_three_fresh_successes_on_different_layouts_within_budget_meet_the_rule(self):
        rows = [(rec(0, False, 900), 'fresh'), (rec(0, True, 700), 'retry'), (rec(1, True, 584), 'fresh'),
                (rec(2, True, 570), 'fresh'), (rec(3, True, 532), 'fresh')]
        text = history.readiness_text(rows, 800)
        self.assertTrue(text.startswith('Readiness by the rule in your instructions'))
        self.assertIn('met: layout 1 succeeded (584/800 steps); layout 2 succeeded (570/800 steps); '
                      'layout 3 succeeded (532/800 steps).', text)
        self.assertNotIn('not met', text)
        self.assertTrue(text.endswith('\nEvery layout you attempted has at least one success.'), text)

    def test_layouts_never_succeeded_on_are_named(self):
        rows = [(rec(0, True, 700), 'fresh'), (rec(1, False, 900), 'fresh'), (rec(2, True, 500), 'fresh'),
                (rec(3, True, 520), 'fresh'), (rec(4, True, 510), 'fresh')]
        text = history.readiness_text(rows, 800)
        self.assertIn('met: layout 2 succeeded', text)  # the last three fresh attempts pass the rule
        self.assertTrue(text.endswith('\nLayouts you attempted but never succeeded on: 1.'), text)
        self.assertEqual(history.unsolved_layouts_text([]), 'No layout attempted yet.')
        self.assertEqual(history.unsolved_layouts_text([(rec(1, False, 900), 'fresh'), (rec(1, True, 600), 'retry')]),
                         'Every layout you attempted has at least one success.')

    def test_a_failure_an_over_budget_success_or_a_repeated_layout_among_the_last_three_is_named(self):
        failed = [(rec(3, False, 270, 600), 'fresh'), (rec(4, True, 598, 600), 'fresh'), (rec(5, True, 422, 600), 'fresh')]
        self.assertIn('not met: layout 3 did not succeed. Your last three fresh attempts: layout 3 did not succeed '
                      '(270/600 steps); layout 4 succeeded (598/600 steps); layout 5 succeeded (422/600 steps).',
                      history.readiness_text(failed, 600))
        over = [(rec(1, True, 933), 'fresh'), (rec(2, True, 517), 'fresh'), (rec(3, True, 591), 'fresh')]
        self.assertIn('not met: layout 1 succeeded only at step 933, beyond the budget of 800.', history.readiness_text(over, 800))
        same = [(rec(1, True, 500), 'fresh'), (rec(2, True, 500), 'fresh'), (rec(2, True, 480), 'unrecorded')]
        self.assertIn('not met: two of them are on the same layout.', history.readiness_text(same, 800))

    def test_fewer_than_three_fresh_attempts_and_replays_do_not_count(self):
        rows = [(rec(0, True, 500), 'fresh'), (rec(1, True, 500), 'replay'), (rec(1, True, 500), 'history')]
        text = history.readiness_text(rows, 800)
        self.assertIn('not met: 1 fresh attempt so far: layout 0 succeeded (500/800 steps).', text)
        self.assertTrue(text.endswith('\nEvery layout you attempted has at least one success.'), text)
        self.assertEqual(history.readiness_text([], 800).split('\n'), [
            history.readiness_text([], 800).split('\n')[0], 'No layout attempted yet.'])
        self.assertIn('not met: 0 fresh attempts so far.', history.readiness_text([], 800))
        failed_only = [(rec(2, False, 400), 'fresh'), (rec(2, False, 300), 'retry')]
        self.assertTrue(history.readiness_text(failed_only, 800).endswith('Layouts you attempted but never succeeded on: 2.'))

    def test_a_success_with_less_than_a_tenth_of_the_budget_to_spare_gets_a_note(self):
        rows = [(rec(5, True, 1050, 1200), 'fresh'), (rec(6, True, 1053, 1200), 'fresh'), (rec(7, True, 1141, 1200), 'fresh')]
        text = history.readiness_text(rows, 1200)
        self.assertIn('met: layout 5 succeeded (1050/1200 steps); layout 6 succeeded (1053/1200 steps); layout 7 succeeded '
                      '(1141/1200 steps). Note: layout 7 left only 59 steps; that is too close to the limit, so cut the steps before ending.\n', text)
        two = [(rec(1, True, 1189, 1200), 'fresh'), (rec(2, True, 700, 1200), 'fresh'), (rec(3, True, 1170, 1200), 'fresh')]
        self.assertIn('Note: layouts 1, 3 left only 11, 30 steps; that is too close to the limit, so cut the steps before ending.', history.readiness_text(two, 1200))
        self.assertNotIn('Note:', history.readiness_text([(rec(1, True, 1080, 1200), 'fresh')], 1200))  # exactly 90% is fine
        self.assertIn('not met: 1 fresh attempt so far: layout 1 succeeded (1150/1200 steps). Note: layout 1 left only 50 steps',
                      history.readiness_text([(rec(1, True, 1150, 1200), 'fresh')], 1200))
