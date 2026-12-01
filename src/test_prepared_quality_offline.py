import unittest

from maintain_prepared_quality import UNTRANSLATED_NAME, audit, position_checks, untranslated_name_candidates
from prepare_classifier_input import preprocessing_profile


class PositionChecksTest(unittest.TestCase):
    def test_untranslated_candidate_is_reviewed_inside_and_outside_tags(self):
        name = {'surface': 'Mira', 'start': 3, 'end': 7}
        task = {'task_id': 'task', 'game': 'sun_haven', 'dataset': 'dialogue',
                'english': '<b>Mira</b> is here. Meet Mira.', 'source_uids': ['row'],
                'spelling_hints': [], 'name_candidates': [name]}
        source = {'task_id': 'task', 'game': 'sun_haven', 'dataset': 'dialogue',
                  'english': task['english'], 'row_uid': 'row', 'source_id': 'line',
                  'route': 'TRANSLATE'}
        for ko in ('<b>Mira</b>가 왔어요. 미라를 만나세요.', '<b>미라</b>가 왔어요. Mira를 만나세요.'):
            rows, _, _ = audit([task], [source], [{**task, 'status': 'restored', 'korean': ko}])
            self.assertIn(UNTRANSLATED_NAME, rows[0]['warnings'])
            self.assertEqual(rows[0]['status'], 'CONTENT_REVIEW')

    def test_only_approved_english_spelling_exempts_the_candidate(self):
        name = {'surface': 'Mira', 'start': 0, 'end': 4}
        for kind, expected in [('APPROVED_SPELLING', []), ('PROVISIONAL_SPELLING', ['Mira'])]:
            task = {'spelling_hints': [{**name, 'kind': kind, 'ko': 'Mira'}],
                    'name_candidates': [name]}
            self.assertEqual(untranslated_name_candidates(task, 'Mira가 왔어요.', {}), expected)

    def check(self, source, target, *, name=False, policy=None):
        hints = []
        if name:
            start = source.index('Mira')
            hints.append({'start': start, 'end': start + 4, 'surface': 'Mira',
                          'ko': '\ubbf8\ub77c', 'kind': 'APPROVED_SPELLING'})
        profile = preprocessing_profile('sun_haven', [{'english': source}], {})
        return position_checks({'english': source, 'spelling_hints': hints}, target, profile, policy)

    def test_natural_reordering_keeps_emphasis(self):
        errors, warnings, _, _ = self.check(
            'Give {0} to <b>Mira</b>.', '<b>\ubbf8\ub77c</b>\uc5d0\uac8c {0}\uc744 \uc8fc\uc138\uc694.', name=True
        )
        self.assertEqual((errors, warnings), ([], []))

    def test_changed_emphasis_is_context_review(self):
        errors, warnings, _, _ = self.check(
            'Give {0} to <b>Mira</b>.', '\ubbf8\ub77c\uc5d0\uac8c <b>{0}</b>\uc744 \uc8fc\uc138\uc694.', name=True
        )
        self.assertFalse(errors)
        self.assertIn('spelling_outside_original_markup_review', warnings)

    def test_variable_crosses_dialogue_even_with_same_total(self):
        errors, _, _, _ = self.check('Give {0} to Mira.[]Wait.', 'Give it to Mira.[]Wait for {0}.')
        self.assertIn('protected_tokens_changed_within_segment', errors)
        self.assertNotIn('protected_token_inventory_mismatch', errors)

    def test_known_and_unknown_indexed_order(self):
        source, target = 'First {0}, then {1}.', 'First {1}, then {0}.'
        errors, warnings, _, _ = self.check(source, target)
        self.assertFalse(errors)
        self.assertIn('unverified_token_order_change_review', warnings)
        self.assertEqual(self.check(source, target, policy={'indexed_placeholders_reorderable': True})[:2],
                         ([], []))

    def test_alignment_uncertainty_does_not_assert_spelling_absence(self):
        errors, warnings, _, spelling = self.check('Mira is here.[]Wait.', '[]Wait.', name=True)
        self.assertFalse(errors)
        self.assertIn('dialogue_segment_alignment_uncertain', warnings)
        self.assertIsNone(spelling[0][1])

    def test_broken_boundary_does_not_assert_spelling_absence(self):
        errors, _, _, spelling = self.check('Mira is here.[]Wait.', 'Wait.', name=True)
        self.assertIn('layout_separator_sequence_mismatch', errors)
        self.assertNotIn('approved_spelling_missing_in_scope', errors)
        self.assertIsNone(spelling[0][1])

    def test_approval_needs_to_be_in_matching_dialogue(self):
        errors, _, _, _ = self.check('Mira is here.[]Wait.', 'Someone is here.[]\ubbf8\ub77c, wait.', name=True)
        self.assertIn('approved_spelling_missing_in_scope', errors)

    def audit_one(self, english, korean):
        task = {'task_id': 'task', 'game': 'sun_haven', 'dataset': 'dialogue',
                'english': english, 'source_uids': ['row'], 'spelling_hints': [{
                    'start': 0, 'end': 4, 'surface': 'Mira', 'ko': '\ubbf8\ub77c',
                    'kind': 'APPROVED_SPELLING',
                }]}
        source = {'task_id': 'task', 'game': 'sun_haven', 'dataset': 'dialogue',
                  'english': english, 'row_uid': 'row', 'source_id': 'line', 'route': 'TRANSLATE'}
        findings, _, spellings = audit([task], [source], [{**task, 'status': 'restored', 'korean': korean}])
        return findings[0], spellings[0]

    def test_order_warning_and_missing_approval_both_survive(self):
        finding, _ = self.audit_one('Mira gave {0}, then {1}.[]Wait.', 'Gave {1}, then {0}.[]Wait.')
        self.assertEqual(finding['status'], 'STRUCTURE_OR_APPROVAL_REVIEW')
        self.assertIn('unverified_token_order_change_review', finding['warnings'])
        self.assertIn('approved_spelling_missing_in_scope', finding['hard_errors'])

    def test_broken_boundary_still_checks_global_structure(self):
        finding, spelling = self.audit_one('Mira <b>waits</b> {0}.[]Go.', '<b></b>\u27e6P000\u27e7')
        self.assertEqual(finding['status'], 'STRUCTURE_OR_APPROVAL_REVIEW')
        self.assertTrue({'layout_separator_sequence_mismatch', 'protected_token_inventory_mismatch',
                         'unresolved_protection_marker', 'empty_markup_scope'} <= set(finding['hard_errors']))
        self.assertEqual(spelling['unresolved'], 1)
        self.assertEqual(spelling['absent'], 0)

    def test_broken_boundary_recovers_independently_matched_approval(self):
        errors, _, details, spelling = self.check(
            'First.[]Second.[]<b>Mira</b> is here.',
            'First and second.[]<b>Someone</b> is here.', name=True,
        )
        self.assertIn('layout_separator_sequence_mismatch', errors)
        self.assertIn('approved_spelling_missing_in_scope', errors)
        self.assertEqual(spelling[0][1:], (False, 3))
        recovered = next(row for row in details if row['check'] == 'independently_matched_segments')
        self.assertEqual(recovered['matches'], [{'source_segment': 3, 'target_segment': 2}])

    def test_recovered_segment_still_checks_emphasis(self):
        errors, warnings, _, spelling = self.check(
            'First.[]Second.[]<b>Mira</b> is here.',
            'First and second.[]\ubbf8\ub77c <b>is here</b>.', name=True,
        )
        self.assertNotIn('approved_spelling_missing_in_scope', errors)
        self.assertIn('spelling_outside_original_markup_review', warnings)
        self.assertEqual(spelling[0][1:], (True, 3))

    def test_single_token_does_not_confirm_alignment(self):
        errors, _, _, spelling = self.check(
            'First.[]Second.[]Mira has {0}.', 'First and second.[]Someone has {0}.', name=True,
        )
        self.assertNotIn('approved_spelling_missing_in_scope', errors)
        self.assertIsNone(spelling[0][1])


if __name__ == '__main__':
    unittest.main()
