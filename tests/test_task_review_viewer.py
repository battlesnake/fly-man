import copy
import unittest

from scripts.build_native_task_review import require_review, select_cases, summarize


class TaskReviewViewerTests(unittest.TestCase):
    def test_partial_foreign_or_teacher_review_refused(self):
        identity = dict(spec_sha256='s', cases_sha256='m', qualification_sha256='q', checkpoint_sha256='c')
        endpoint = dict(checkpoint_artifacts={'learner.pt': 'c'})
        report = dict(complete=True, completed_cases=700, target_cases=700, teacher_queries=0, identity=identity)
        def check(row, ident=identity):
            require_review(row, ident, endpoint, spec_sha='s', matrix_sha='m', qualification_sha='q')
        check(report)
        for key, value in [('complete', False), ('completed_cases', 699), ('target_cases', 500), ('teacher_queries', 1)]:
            with self.assertRaises(ValueError): check(dict(report, **{key: value}))
        for key in identity:
            changed = dict(identity, **{key: 'wrong'})
            with self.assertRaises(ValueError): check(dict(report, identity=changed), changed)

    def test_replay_selection_pairs_commands_and_keeps_invalid(self):
        rows = []
        for group in ('walk', 'stop', 'slow'):
            for index in range(3):
                reason = 'horizon' if group == 'stop' and index == 0 else 'physical_fall'
                invalid = group == 'slow' and index == 1
                if invalid: reason = 'invalid'
                rows.append(dict(case=dict(id=f'{group}-calm-{index:03}', original_case_id=f'calm-{index:03}',
                    task_group=group, condition='calm'), outcome=dict(time=30 if reason == 'horizon' else index+1,
                    event=reason != 'horizon', reason=reason), invalid={'error': 'fixture'} if invalid else None))
        selected = select_cases(rows)
        self.assertEqual(set(selected), {r['case']['id'] for r in rows})
        self.assertTrue(any('invalid' in s for s in selected['slow-calm-001']))
        self.assertTrue(any('survivor' in s for s in selected['stop-calm-000']))
        self.assertTrue(any('longest' in s for s in selected['walk-calm-002']))

    def test_summary_refuses_incomplete_duplicate_or_unbalanced_rows(self):
        with self.assertRaises(ValueError): summarize([])
        row = dict(case=dict(id='walk-calm-000', task_group='walk', condition='calm'))
        with self.assertRaises(ValueError): summarize([row] * 700)
        rows = [copy.deepcopy(row) for _ in range(700)]
        for i, r in enumerate(rows): r['case']['id'] = str(i)
        with self.assertRaises(ValueError): summarize(rows)


if __name__ == '__main__': unittest.main()
