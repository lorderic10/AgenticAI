"""Offline cohorts bind saved fake-client trajectories to exact indexed attempts."""

import json
import shutil
import unittest

from experiments.search_o1_api.database import connect_database, import_runs
from experiments.search_o1_api.evaluation import _role_usage
from experiments.search_o1_api.evidence_cohorts import cohort_markdown, evidence_cohorts, pair_call_checks
from experiments.search_o1_api.records import write_json
from experiments.search_o1_api.tests import test_ablation as fixtures


class EvidenceCohortTests(unittest.TestCase):
    def setUp(self):
        self.f = fixtures.TestRefinerAblation('runTest')
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.connection = connect_database(':memory:')
        self.addCleanup(self.connection.close)

    def prepare(self, *, no_search=False):
        f = self.f
        if no_search:
            left,_ = f.run_method(fixtures.run_search_o1,[fixtures.generation('\\boxed{B}')])
            right,_ = f.run_method(fixtures.run_search_o1_raw,[fixtures.generation('\\boxed{B}')])
        else:
            left,right,_,_ = f.run_pair()
        # Deliberately separate the actual selected branches into distinct runs.
        refined = f.paths.run_dir
        raw = refined.with_name('raw-separate')
        raw.mkdir()
        shutil.move(str(refined/'search_o1_raw'),str(raw/'search_o1_raw'))
        for directory,result in ((refined,left),(raw,right)):
            calls = [json.loads(line) for line in (directory/result.method/'calls.jsonl').read_text().splitlines()]
            write_json(directory/'record.json',f.q.record)
            write_json(directory/'manifest.json',{'run_id':directory.name,'started_at':calls[0]['ts'],
                'finished_at':calls[-1]['ts'],'config':f.cfg.public_dict(),
                'benchmark':{'dataset':f.q.dataset,'split':f.q.split,'id':f.q.qid,'task_type':f.q.task_type},
                'methods':{result.method:result.to_dict()}})
        import_runs(self.connection,f.root)
        stored = [dict(row) for row in self.connection.execute('SELECT * FROM benchmark_results_all')]
        usage = _role_usage(self.connection)
        self.checks = pair_call_checks(self.connection,stored,usage)
        self.rows = [{**row,'manifest':row['source_path'],'raw':json.loads(row['scores'])['raw'],
            'source_profile_sha256':row['profile_sha256'],'provider_usage_complete':True,'estimated_usage_calls':0,
            'final_available':bool(row['valid_final'])} for row in stored]
        self.frame = {(f.q.dataset,f.q.split,f.q.qid):f.q.record}
        self.directories = refined/'search_o1',raw/'search_o1_raw'
        return self.report()

    def report(self):
        return evidence_cohorts({'new_first_attempts':self.rows,'selected_first_valid':self.rows},
                                self.frame,self.checks,self.f.root)

    def test_exact_cross_run_selected_attempts_have_measured_refiner_and_differences(self):
        report = self.prepare()
        for group in report['groups']:
            self.assertEqual((group['controlled'],group['questions']),(1,1))
            self.assertEqual(group['score_difference'],{'n':1,'mean_search_minus_raw':0.0})
            self.assertEqual(group['input_difference'],{'n':1,'mean_search_minus_raw':10})
            self.assertEqual(group['output_difference'],{'n':1,'mean_search_minus_raw':5})
        pair = report['pairs'][0]
        self.assertNotEqual(pair['search_o1_attempt_uid'],pair['raw_attempt_uid'])
        self.assertEqual(len(pair['comparison_sha256']),64)
        self.assertNotIn('RAW_BODY_ONLY',json.dumps(report))
        self.assertNotIn('needed fact',json.dumps(report))
        markdown = '\n'.join(cohort_markdown({'refiner_evidence_cohorts':report}))
        self.assertEqual(markdown.count('| View | Benchmark / split |'),1)
        self.assertIn('First attempt',markdown)
        self.assertIn('Selected valid',markdown)
        self.assertIn('preclude a causal claim',markdown)

    def test_valid_wrong_scores_are_not_filtered_and_unknown_tokens_are_not_zero(self):
        self.prepare()
        metric = next(iter(self.rows[0]['raw']))
        for row in self.rows:
            row['raw'][metric] = float(row['method']=='search_o1_raw')
            if row['method']=='search_o1':
                row.update(provider_usage_complete=False,input_tokens=None)
        for group in self.report()['groups']:
            self.assertEqual(group['controlled'],1)
            self.assertEqual(group['score_difference'],{'n':1,'mean_search_minus_raw':-1.0})
            self.assertEqual(group['input_difference'],{'n':0,'mean_search_minus_raw':None})

    def test_different_queries_documents_or_order_do_not_establish_a_controlled_pair(self):
        self.prepare()
        path = self.directories[1]/'evidence.jsonl'
        step = json.loads(path.read_text())
        step['documents'][0]['context'] += ' A different observed source.'
        for key in ('evidence_sha256','documents_sha256'):step.pop(key)
        path.write_text(json.dumps(step)+'\n')
        report = self.report()
        self.assertTrue(all(group['different_paths_or_evidence']==1 and group['controlled']==0 for group in report['groups']))

    def test_both_without_requested_retrieval_are_a_separate_nonintervention_cohort(self):
        report = self.prepare(no_search=True)
        self.assertTrue(all(group['both_without_retrieval']==1 and group['controlled']==0 for group in report['groups']))
        self.assertTrue(all(group['score_difference']['n']==0 for group in report['groups']))

    def test_missing_metadata_or_unverified_actual_refiner_stays_insufficient(self):
        self.prepare()
        uid = next(row['attempt_uid'] for row in self.rows if row['method']=='search_o1')
        for field in ('completed_refiner_calls','refiner_before_final_main'):
            previous = self.checks[uid][field]
            self.checks[uid][field] = 0
            self.assertTrue(all(group['insufficient_data']==1 for group in self.report()['groups']))
            self.checks[uid][field] = previous
        self.assertTrue(all(group['controlled']==1 for group in self.report()['groups']))
        (self.directories[1]/'ablation.json').unlink()
        self.assertTrue(all(group['insufficient_data']==1 for group in self.report()['groups']))

    def test_first_prompt_hash_is_verified_against_actual_indexed_prompt(self):
        self.prepare()
        self.connection.execute("UPDATE calls SET prompt='changed prompt' WHERE role='main'")
        stored = [dict(row) for row in self.connection.execute('SELECT * FROM benchmark_results_all')]
        self.checks = pair_call_checks(self.connection,stored,_role_usage(self.connection))
        self.assertTrue(all(group['insufficient_data']==1 for group in self.report()['groups']))

    def test_unattempted_or_missing_counterpart_is_visible_in_the_full_denominator(self):
        self.prepare()
        self.rows = [row for row in self.rows if row['method']=='search_o1']
        self.assertTrue(all(group['questions']==group['insufficient_data']==1 for group in self.report()['groups']))


if __name__ == '__main__':
    unittest.main()
