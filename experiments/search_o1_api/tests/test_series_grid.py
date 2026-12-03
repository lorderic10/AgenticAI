"""Relational official grids use only temporary catalogs, runs and databases."""

import argparse
import copy
import io
import json
import sqlite3
import unittest
from contextlib import redirect_stdout

from experiments.search_o1_api.database import connect_database, import_runs
from experiments.search_o1_api.evaluation import _json_hash, add_parser, run_evaluation
from experiments.search_o1_api.series_grid import export_result_grid
from experiments.search_o1_api.tests import test_evaluation_batch as fixtures
from experiments.search_o1_api.tests import test_evaluation_grid as grid_fixtures
from experiments.search_o1_api.tests import test_complete_series as completion_fixtures


class SeriesGridTests(unittest.TestCase):
    def setUp(self):
        self.f = fixtures.BatchEvaluationTests('runTest')
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.database = self.f.root / 'index.db'
        self.connection = connect_database(self.database)
        self.addCleanup(self.connection.close)

    def prepare(self):
        f = self.f
        f.frozen['selection']['methods'] = ['direct','std_rag','agentic_rag','search_o1','search_o1_raw']
        f.frozen['sha256'] = _json_hash({key:f.frozen[key] for key in (
            'profile_sha256','selection','target_per_split','max_attempts_per_method')})
        (f.directory/'plan.json').write_text(json.dumps(f.frozen))
        first = f.manifest('test_0','first',{'search_o1':{'status':'missing_boxed','answer':''}})
        f.journal('test_0','first',['search_o1'],manifest=first)
        retry = f.manifest('test_0','retry',{'search_o1':'London'},start='2026-11-27T12:02:00Z')
        path = retry.parent/'search_o1/calls.jsonl'
        path.write_text(json.dumps({'ts':'2026-11-27T12:02:00Z','role':'refiner','turn':1,
            'response':{'text':'Source facts.','finish_reason':'stop',
                        'usage':{'prompt_tokens':5,'completion_tokens':3}}})+'\n'+path.read_text())
        f.journal('test_0','retry',['search_o1'],manifest=retry,start='2026-11-27T12:02:00Z')
        import_runs(self.connection,f.runs)
        return f.evaluate(database=self.database)

    def test_exact_five_method_grid_links_original_retry_refiner_and_null_slots(self):
        report = self.prepare()
        before = self.connection.execute('SELECT count(*) FROM calls').fetchone()[0]
        result = export_result_grid(self.connection,report)
        self.assertEqual(result['slots'],15)
        rows = [dict(row) for row in self.connection.execute('SELECT * FROM benchmark_series_results')]
        self.assertEqual(len(rows),len(report['result_grid']))
        chosen = next(row for row in rows if row['qid']=='test_0' and row['method']=='search_o1')
        self.assertEqual((chosen['answer'],chosen['score'],chosen['input_tokens'],chosen['output_tokens']),('London',0.0,7,4))
        self.assertEqual(chosen['id'],chosen['selected_attempt_id'])
        self.assertEqual(chosen['category'],'open_domain_qa')
        self.assertNotEqual(chosen['selected_attempt_uid'],chosen['original_attempt_uid'])
        self.assertEqual(chosen['original_outcome'],'missing_answer')
        self.assertEqual(json.loads(chosen['original_scores'])['raw']['em'],0.0)
        self.assertEqual(len(json.loads(chosen['ext_calls'])),1)
        unknown = next(row for row in rows if row['qid']=='test_2' and row['method']=='direct')
        self.assertTrue(all(unknown[key] is None for key in ('id','category','selected_attempt_uid','original_attempt_uid','score','answer','input_tokens','output_tokens')))
        self.assertTrue(unknown['question'])
        self.assertEqual(self.connection.execute('SELECT count(*) FROM calls').fetchone()[0],before)
        self.assertEqual(self.connection.execute('PRAGMA user_version').fetchone()[0],3)
        self.assertEqual(self.connection.execute('PRAGMA foreign_key_check').fetchall(),[])

    def test_idempotent_export_and_atomic_rejection_of_foreign_or_missing_links(self):
        report = self.prepare()
        first = export_result_grid(self.connection,report)
        changes = self.connection.total_changes
        self.assertFalse(export_result_grid(self.connection,report)['changed'])
        self.assertEqual(self.connection.total_changes,changes)
        chosen = next(index for index,row in enumerate(report['result_grid']) if row['final_available'])
        for field,value in (('attempt_uid','not-indexed'),('qid','test_1'),('method','direct')):
            invalid = copy.deepcopy(report)
            invalid['result_grid'][chosen][field] = value
            with self.assertRaises(ValueError):export_result_grid(self.connection,invalid)
            self.assertEqual(self.connection.execute('SELECT grid_sha256 FROM series_grid_exports').fetchone()[0],first['grid_sha256'])
            self.assertEqual(self.connection.execute('SELECT count(*) FROM series_grid_slots').fetchone()[0],15)
        bad_original = copy.deepcopy(report)
        bad_original['result_grid'][chosen]['original_attempt_uid'] = 'foreign-original'
        with self.assertRaises(ValueError):export_result_grid(self.connection,bad_original)

    def test_v1_view_upgrade_is_transactional_and_preserves_every_slot(self):
        self.prepare()
        path = self.f.manifest('test_1','missing-only',{'direct':{'status':'missing_boxed','answer':''}})
        self.f.journal('test_1','missing-only',['direct'],manifest=path)
        import_runs(self.connection,self.f.runs)
        report = self.f.evaluate(database=self.database)
        export_result_grid(self.connection,report)
        sql = self.connection.execute("SELECT sql FROM sqlite_master WHERE name='benchmark_series_results'").fetchone()[0]
        old_sql = sql.replace('COALESCE(chosen.category,original.category) AS category,','').replace('chosen.id AS id,','')
        self.connection.execute('DROP VIEW benchmark_series_results')
        self.connection.execute(old_sql)
        self.connection.execute('UPDATE series_grid_exports SET schema_version=1')
        self.connection.commit()
        before = [tuple(row) for row in self.connection.execute('SELECT rowid,* FROM series_grid_slots ORDER BY rowid')]
        digest = self.connection.execute('SELECT grid_sha256 FROM series_grid_exports').fetchone()[0]
        invalid = copy.deepcopy(report)
        next(row for row in invalid['result_grid'] if row['final_available'])['attempt_uid'] = 'missing'
        with self.assertRaises(ValueError):export_result_grid(self.connection,invalid)
        self.assertNotIn('category',{row[1] for row in self.connection.execute('PRAGMA table_info(benchmark_series_results)')})
        self.assertEqual(self.connection.execute('SELECT schema_version FROM series_grid_exports').fetchone()[0],1)
        self.assertFalse(export_result_grid(self.connection,report)['changed'])
        self.assertEqual([tuple(row) for row in self.connection.execute('SELECT rowid,* FROM series_grid_slots ORDER BY rowid')],before)
        self.assertEqual(self.connection.execute('SELECT schema_version,grid_sha256 FROM series_grid_exports').fetchone()[:],(3,digest))
        original_only = self.connection.execute("SELECT category,id,selected_attempt_id,score,original_score FROM benchmark_series_results WHERE qid='test_1' AND method='direct'").fetchone()
        self.assertEqual(original_only[:],('open_domain_qa',None,None,None,0))

    def test_frame_and_plan_cannot_be_rebound_or_exported_stale(self):
        report = self.prepare()
        export_result_grid(self.connection,report)
        missing = copy.deepcopy(report)
        missing['result_grid'].pop()
        with self.assertRaises(ValueError):export_result_grid(self.connection,missing)
        foreign_profile = copy.deepcopy(report)
        foreign_profile['profile_sha256'] = 'foreign'
        with self.assertRaises(ValueError):export_result_grid(self.connection,foreign_profile)
        self.f.frozen['max_attempts_per_method'] += 1
        self.f.frozen['sha256'] = _json_hash({key:self.f.frozen[key] for key in (
            'profile_sha256','selection','target_per_split','max_attempts_per_method')})
        (self.f.directory/'plan.json').write_text(json.dumps(self.f.frozen))
        worker_path = self.f.directory/'workers/toyqa__test.json'
        worker = json.loads(worker_path.read_text())
        worker['plan_sha256'] = self.f.frozen['sha256']
        worker_path.write_text(json.dumps(worker))
        with self.assertRaisesRegex(ValueError,'another plan/profile'):
            export_result_grid(self.connection,self.f.evaluate(database=self.database))

    def test_archived_mixed_profile_carry_in_uses_existing_attempt_relation(self):
        grid = grid_fixtures.EvaluationGridTests('runTest')
        grid.setUp()
        self.addCleanup(grid.doCleanups)
        grid.five_methods()
        source = grid.carry()
        report = grid.fx.evaluate()
        import_runs(self.connection,grid.fx.runs)
        selected = next(row for row in report['result_grid'] if row['final_available'])
        self.connection.execute('UPDATE runs SET archived=1 WHERE id=(SELECT run_uid FROM method_attempts WHERE id=?)',(selected['attempt_uid'],))
        self.connection.commit()
        export_result_grid(self.connection,report)
        saved = self.connection.execute("SELECT source_kind,archived,score,source_profile_sha256,profile_sha256 FROM benchmark_series_results WHERE selected_attempt_uid IS NOT NULL").fetchone()
        self.assertEqual(saved['source_kind'],'explicit_carry_in')
        self.assertEqual((saved['archived'],saved['score']),(1,0.0))
        self.assertNotEqual(saved['source_profile_sha256'],saved['profile_sha256'])

    def test_estimated_or_incomplete_usage_remains_descriptive_and_old_index_reopens(self):
        self.prepare()
        for path in self.f.runs.glob('*/retry/search_o1/calls.jsonl'):
            calls = [json.loads(line) for line in path.read_text().splitlines()]
            calls[0]['response']['usage']['estimated'] = True
            path.write_text(''.join(json.dumps(call)+'\n' for call in calls))
        import_runs(self.connection,self.f.runs)
        report = self.f.evaluate(database=self.database)
        export_result_grid(self.connection,report)
        chosen = self.connection.execute('SELECT * FROM benchmark_series_results WHERE selected_attempt_uid IS NOT NULL').fetchone()
        self.assertIsNone(chosen['input_tokens'])
        self.assertIsNone(chosen['output_tokens'])
        self.assertEqual(chosen['returned_input_tokens'],7)
        self.connection.execute('PRAGMA user_version=1')
        reopened = connect_database(self.database)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.execute('SELECT count(*) FROM benchmark_series_results').fetchone()[0],15)

    def test_regular_evaluation_is_read_only_until_export_is_explicit(self):
        self.prepare()
        parser = argparse.ArgumentParser()
        add_parser(parser.add_subparsers(dest='command',required=True))
        arguments = ['evaluate','--batch-series','series-001','--batch-root',str(self.f.batches),
            '--runs-root',str(self.f.runs),'--database',str(self.database),'--benchmarks-root',str(self.f.bench),
            '--output',str(self.f.root/'report.json')]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(run_evaluation(parser.parse_args(arguments)),0)
        self.assertFalse(self.connection.execute("SELECT 1 FROM sqlite_master WHERE name='series_grid_slots'").fetchone())
        with redirect_stdout(io.StringIO()):
            self.assertEqual(run_evaluation(parser.parse_args([*arguments,'--export-db-grid'])),0)
        self.assertEqual(self.connection.execute('SELECT count(*) FROM benchmark_series_results').fetchone()[0],15)
        report = json.loads((self.f.root/'report.json').read_text())
        self.assertEqual(report['database_grid_export']['view'],'benchmark_series_results')

    def test_terminal_campaign_exports_but_monitor_publisher_does_not(self):
        from experiments.search_o1_api.complete_series import publish_report
        campaign = completion_fixtures.TestCompletionSeries('runTest')
        campaign.setUp()
        self.addCleanup(campaign.doCleanups)
        campaign.prepare()
        db = connect_database(campaign.f.db)
        self.addCleanup(db.close)
        publish_report('offline-series',batch_root=campaign.f.batches,output=campaign.output)
        self.assertFalse(db.execute("SELECT 1 FROM sqlite_master WHERE name='series_grid_slots'").fetchone())
        self.assertEqual(campaign.run_campaign()[0],0)
        self.assertEqual(db.execute('SELECT count(*) FROM benchmark_series_results').fetchone()[0],10)


if __name__ == '__main__':
    unittest.main()
