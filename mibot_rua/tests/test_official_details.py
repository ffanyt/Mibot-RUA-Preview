"""RoboDojo's detailed instruction (Description and Scoring) in every session that shows the task: the actor reads it
from the observation, the task brief and the video analysis from the RoboDojo checkout's task file."""
import tempfile
import unittest
from pathlib import Path

from mibot_rua.knowledge.sessions import VideoAnalysis
from mibot_rua.knowledge.store import parse_brief
from mibot_rua.manager import Campaign
from mibot_rua.runtime import context
from mibot_rua.tasks import OFFICIAL_TASK_INSTRUCTIONS, official_details

DETAILS = ('## Description\n\nPress each button.\n\n## Scoring\n\n- 0: Not pressed.\n'
           '- 100: Pressed, and the robot returns to origin.')
TASK_FILE = '''import not_a_module


class PressCommon:
    def gen_instruction(self, env_idx):
        return ["Press it."]

    def gen_detailed_instruction(self, env_idx):
        return (
            "## Description\\n"
            "\\n"
            "Press each button.\\n"
            "\\n"
            "## Scoring\\n"
            "\\n"
            "- 0: Not pressed.\\n"
            "- 100: Pressed, and the robot returns to origin."
        )
'''
INDENTED = ['  ## Description', '  Press each button.', '  ## Scoring', '  - 0: Not pressed.',
            '  - 100: Pressed, and the robot returns to origin.']


def robodojo(root, task, source):
    path = Path(root) / 'task' / 'RoboDojo' / 'tasks' / f'{task}.py'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)
    return Path(root)


class OfficialDetailsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_the_text_is_read_from_the_task_file_without_importing_it(self):
        repo = robodojo(self.root / 'rd', 'press_by_number', TASK_FILE)
        self.assertEqual(official_details(repo, 'press_by_number'), DETAILS)

    def test_no_text_without_a_static_one(self):
        repo = robodojo(self.root / 'rd', 'press_by_number',
                        'def gen_detailed_instruction(self, env_idx):\n    return TEXT[env_idx]\n')
        self.assertIsNone(official_details(repo, 'press_by_number'))
        # A RoboDojo checkout from before the detailed instructions, and a missing task file.
        robodojo(repo, 'stack_bowls', 'def gen_instruction(self, env_idx):\n    return ["Stack the bowls."]\n')
        self.assertIsNone(official_details(repo, 'stack_bowls'))
        self.assertIsNone(official_details(repo, 'swap_T'))

    def test_the_actor_sees_it_after_the_instruction(self):
        episode = {'task': 'press_by_number', 'seed': 0, 'layout_id': 0, 'split': 'development', 'step_limit': None}
        lines = context.task_section(episode, 'Press it.', 'Cards are fixed.', DETAILS).splitlines()
        self.assertEqual(lines[:9], ['Task', '- Instruction: "Press it."', '- Official description and scoring:',
                                     *INDENTED, '- Authorized prior: Cards are fixed.'])
        self.assertNotIn('Official description', context.task_section(episode, 'Press it.', 'Cards are fixed.'))

    def test_the_brief_and_the_video_session_show_the_same_text(self):
        repo = robodojo(self.root / 'rd', 'press_by_number', TASK_FILE)
        campaign = Campaign(self.root / 'runs', 'pbn', 'press_by_number', {}, episode_defaults={'repo': str(repo)})
        campaign.ensure_brief()
        block = '\n'.join(['Official description and scoring:', *INDENTED])
        instruction = OFFICIAL_TASK_INSTRUCTIONS['press_by_number']
        brief = parse_brief(campaign.store().brief('press_by_number'))
        self.assertEqual(brief['Task instruction'], f'{instruction}\n{block}')
        video = VideoAnalysis(campaign.dir, 'press_by_number', {}, self.root / 'demo.mp4', instruction,
                              details=campaign.official_details())
        self.assertIn(f'The public task instruction is: "{instruction}"\n{block}\n', video.instructions())
        # Without a detailed instruction (an older RoboDojo checkout) both keep the instruction alone.
        older = Campaign(self.root / 'runs', 'old', 'press_by_number', {}, episode_defaults={'repo': str(self.root)})
        older.ensure_brief()
        self.assertEqual(parse_brief(older.store().brief('press_by_number'))['Task instruction'], instruction)
        video = VideoAnalysis(older.dir, 'press_by_number', {}, self.root / 'demo.mp4', instruction,
                              details=older.official_details())
        self.assertIn(f'The public task instruction is: "{instruction}"\nvideo.mp4 is in your workspace.',
                      video.instructions())


if __name__ == '__main__':
    unittest.main()
