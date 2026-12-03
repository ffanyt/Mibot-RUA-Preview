"""Reusing another campaign's video analysis in a new campaign (python -m mibot_rua.run import-video)."""
import json
from pathlib import Path
import tempfile
import unittest

from mibot_rua.knowledge.store import Knowledge, KnowledgeError, parse_brief, sha256_file
from mibot_rua.manager import Campaign

TASK = 'insert_tubes'


def png(tag):
    return b'\x89PNG\r\n\x1a\n' + tag.encode()


def source_campaign(runs, name='src'):
    """A campaign whose video session saved an analysis, two frames and the brief's video section."""
    campaign = Campaign(runs, name, TASK, {})
    campaign.ensure_brief()
    campaign.save(campaign.load())
    video = Knowledge(campaign.knowledge_dir, {'task': TASK, 'session': 'video'}, writable=True)
    video.save_video_analysis('# Demo\nThe left arm lifts the first tube cap-up.', 'analysis')
    video.save_video_frame('lift_0120', png('lift'), 1.2)
    video.save_video_frame('sheet', png('sheet'), '9.40-10.48')
    video.update_brief('From the demo video', 'Tubes go in one by one, cap up.', 'summary', video=True)
    with (campaign.dir / 'manager.jsonl').open('a') as stream:
        stream.write(json.dumps({'event': 'video_analysis', 'session': 'video_insert_tubes_1', 'status': 'completed'})
                     + '\n')
    return campaign


class VideoImportTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.runs = Path(self.temp.name) / 'runs'
        self.source = source_campaign(self.runs)

    def tearDown(self):
        self.temp.cleanup()

    def test_a_new_campaign_gets_the_analysis_frames_and_brief_section_with_their_source(self):
        target = Campaign(self.runs, 'new', TASK, {})
        result = target.import_video('src')
        self.assertEqual((result['status'], result['frames']), ('completed', 2))
        own, src = target.knowledge_dir / 'video' / TASK, self.source.knowledge_dir / 'video' / TASK
        self.assertEqual((own / 'analysis.md').read_bytes(), (src / 'analysis.md').read_bytes())
        for name in ('lift_0120.png', 'sheet.png'):
            self.assertEqual((own / 'frames' / name).read_bytes(), (src / 'frames' / name).read_bytes())
        times = {json.loads(line)['name']: json.loads(line)['t'] for line in (own / 'frames.jsonl').read_text().splitlines()}
        self.assertEqual(times, {'lift_0120.png': 1.2, 'sheet.png': '9.40-10.48'})
        brief = parse_brief(Knowledge(target.knowledge_dir).brief(TASK))
        self.assertEqual(brief['From the demo video'], 'Tubes go in one by one, cap up.')
        self.assertIn('fixed in place', brief['Authorized priors'])  # the developer sections come from priors.json
        changes = Knowledge(target.knowledge_dir).changelog()
        imported = [c for c in changes if c['op'] in ('video_analysis', 'video_frame', 'update_brief')]
        self.assertEqual(len(imported), 4)
        self.assertTrue(all(c['reason'] == 'imported from campaign src, session video_insert_tubes_1' for c in imported))
        last = {c['file']: c['after_sha256'] for c in changes}
        for relative in (f'video/{TASK}/analysis.md', f'task_briefs/{TASK}.md'):
            self.assertEqual(last[relative], sha256_file(target.knowledge_dir / relative))
        event = [json.loads(line) for line in (target.dir / 'manager.jsonl').read_text().splitlines()][-1]
        self.assertEqual((event['event'], event['source_campaign']), ('video_imported', 'src'))
        with self.assertRaises(KnowledgeError):  # once only
            target.import_video('src')

    def test_a_changed_source_file_is_refused_before_anything_is_written(self):
        frame = self.source.knowledge_dir / 'video' / TASK / 'frames' / 'sheet.png'
        frame.chmod(0o644)
        frame.write_bytes(png('edited'))
        target = Campaign(self.runs, 'new', TASK, {})
        with self.assertRaisesRegex(KnowledgeError, 'sheet.png does not match'):
            target.import_video('src')
        self.assertFalse((target.knowledge_dir / 'video').exists())
        analysis = self.source.knowledge_dir / 'video' / TASK / 'analysis.md'
        analysis.chmod(0o644)
        analysis.write_text('edited\n')
        with self.assertRaisesRegex(KnowledgeError, 'does not match its changelog'):
            Campaign(self.runs, 'new2', TASK, {}).import_video('src')

    def test_only_a_new_campaign_of_the_same_task_with_a_completed_analysis(self):
        target = Campaign(self.runs, 'used', TASK, {})
        target.ensure_brief()
        state = target.load()
        state['episodes'].append({'run_id': 'x'})
        target.save(state)
        with self.assertRaisesRegex(ValueError, 'only into a new campaign'):
            target.import_video('src')
        with self.assertRaisesRegex(ValueError, 'not another campaign'):
            Campaign(self.runs, 'other', 'build_tower', {}).import_video('src')
        with self.assertRaisesRegex(ValueError, 'not another campaign'):
            Campaign(self.runs, 'src', TASK, {}).import_video('src')
        empty = Campaign(self.runs, 'empty', TASK, {})
        empty.ensure_brief()
        empty.save(empty.load())
        with self.assertRaisesRegex(ValueError, 'no completed video analysis'):
            Campaign(self.runs, 'new3', TASK, {}).import_video('empty')


if __name__ == '__main__':
    unittest.main()
