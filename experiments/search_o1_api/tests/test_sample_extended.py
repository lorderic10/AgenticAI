"""Reviewed cohort extensions retain lineage without choosing outcomes."""

import copy
import contextlib
import hashlib
import io
import json
import unittest

from experiments.search_o1_api.sample import (
    EXTENDED_METHODS, _hash, build_extended_sample_plan, compatible_source_plan_shas,
    audit_sample_provenance, load_sample_plan, main, snapshot_mutable_history, write_sample_plan,
)
from experiments.search_o1_api.tests import test_sample as sample_tests


class ExtendedSampleTests(unittest.TestCase):
    def setUp(self):
        self.fixture = sample_tests.TestSamplePlan()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root = self.fixture.root
        self.parent = self.fixture.plan(quota=2)
        self.parent_path = self.fixture.save(self.parent)
        self.review_path = self.root/"review.json"
        self.review = {"schema_version":1,"status":"approved",
            "catalog_sha256":self.parent["catalog_sha256"],"approved":[
                {"dataset":dataset,"split":split,"id":record["id"],"record_sha256":_hash(record)}
                for (dataset,split),rows in self.fixture.rows.items() for record in rows],"rejected":[]}
        self.review_path.write_text(json.dumps(self.review))

    def plan(self, **kwargs):
        return build_extended_sample_plan(self.parent_path,quota=5,root=self.fixture.benchmarks,
            safety_review=kwargs.pop("safety_review",self.review_path),
            exclude_roots=[self.fixture.history],**kwargs)

    def test_five_methods_deterministic_parent_and_exposure_priority_without_outcomes(self):
        original_bytes = self.parent_path.read_bytes()
        old_ids = set(self.parent["benchmarks"][0]["ids"])
        extra = next(q["id"] for q in self.fixture.rows['gpqa','diamond'] if q['id'] not in old_ids)
        history = self.fixture.history/"older.json"
        history.write_text(json.dumps({"dataset":"gpqa","split":"diamond","id":extra,"em":0,"answer":"wrong"}))
        first = self.plan()
        history.write_text(json.dumps({"dataset":"gpqa","split":"diamond","id":extra,"em":1,"answer":"right"}))
        second = self.plan()
        self.assertEqual([e['ids'] for e in first['benchmarks']],[e['ids'] for e in second['benchmarks']])
        self.assertEqual(first['scope']['methods'],list(EXTENDED_METHODS))
        gpqa = first['benchmarks'][0]
        self.assertEqual(gpqa['ids'][:2],self.parent['benchmarks'][0]['ids'])
        self.assertEqual(next(q['selection_tier'] for q in gpqa['questions'] if q['id']==extra),'previously_exposed')
        self.assertEqual(self.parent_path.read_bytes(),original_bytes)
        output = self.root/'extended.json'
        write_sample_plan(first,output)
        self.assertEqual(load_sample_plan(output,root=self.fixture.benchmarks),first)
        self.assertEqual(load_sample_plan(self.parent_path,root=self.fixture.benchmarks),self.parent)

    def test_draft_is_not_runnable_and_safety_replaces_parent_without_lineage_reuse(self):
        draft = self.plan(safety_review=None)
        output = self.root/'draft.json'
        write_sample_plan(draft,output)
        with self.assertRaisesRegex(ValueError,'content-approved'):
            load_sample_plan(output,root=self.fixture.benchmarks)
        key = ('gpqa','diamond',self.parent['benchmarks'][0]['ids'][0])
        self.review['approved'] = [q for q in self.review['approved'] if (q['dataset'],q['split'],q['id'])!=key]
        self.review['rejected'] = [{'dataset':key[0],'split':key[1],'id':key[2],'reason':'Local content exclusion.'}]
        self.review_path.write_text(json.dumps(self.review))
        safe = self.plan()
        self.assertNotIn(key[2],safe['benchmarks'][0]['ids'])
        self.assertEqual(safe['benchmarks'][0]['selected_count'],5)
        retained = safe['lineage']['source_plans'][0]['retained']
        self.assertFalse(any((q['dataset'],q['split'],q['id'])==key for q in retained))

    def test_lineage_allowed_only_for_identical_retained_records(self):
        plan = self.plan()
        q = plan['benchmarks'][0]['questions'][0]
        self.assertEqual(compatible_source_plan_shas(plan,'gpqa','diamond',q['id'],q['record_sha256']),
                         [plan['sha256'],self.parent['sha256']])
        fresh = next(q for q in plan['benchmarks'][0]['questions'] if q['selection_tier']=='new_stratified')
        self.assertEqual(compatible_source_plan_shas(plan,'gpqa','diamond',fresh['id']),[plan['sha256']])
        with self.assertRaises(ValueError):
            compatible_source_plan_shas(plan,'gpqa','diamond',q['id'],'changed-record')
        changed = copy.deepcopy(plan)
        changed['lineage']['source_plans'][0]['retained'][0]['record_sha256']='fake'
        payload={k:v for k,v in changed.items() if k not in {'sha256','plan_id'}}
        changed['sha256']=_hash(payload);changed['plan_id']='sample_'+changed['sha256'][:16]
        path=self.root/'forged.json';write_sample_plan(changed,path)
        with self.assertRaisesRegex(ValueError,'different question/version'):
            load_sample_plan(path,root=self.fixture.benchmarks)

    def test_positive_review_binds_record_and_file_hash(self):
        plan=self.plan();path=self.root/'extended.json';write_sample_plan(plan,path)
        self.review['approved'][0]['record_sha256']='changed'
        self.review_path.write_text(json.dumps(self.review))
        with self.assertRaisesRegex(ValueError,'changed safety-approved'):
            self.plan()
        with self.assertRaisesRegex(ValueError,'checksum'):
            load_sample_plan(path,root=self.fixture.benchmarks)

    def test_nested_trash_history_retains_exposure_and_quota_shortfall_is_explicit(self):
        path=self.fixture.history/'_trash'/'gpqa'/'diamond_19'/'run'/'calls.jsonl'
        path.parent.mkdir(parents=True);path.write_text('interrupted-json')
        plan=self.plan()
        self.assertIn(['gpqa','diamond','diamond_19'],plan['history']['seen'])
        self.assertEqual(next(q['selection_tier'] for q in plan['benchmarks'][0]['questions'] if q['id']=='diamond_19'),
                         'previously_exposed')
        with self.assertRaisesRegex(ValueError,'quota'):
            build_extended_sample_plan(self.parent_path,quota=30,root=self.fixture.benchmarks,
                safety_review=self.review_path,exclude_roots=[self.fixture.history])

    def test_parent_record_cannot_disappear_without_a_content_decision(self):
        qid=self.parent['benchmarks'][0]['ids'][0]
        self.review['approved']=[q for q in self.review['approved'] if (q['dataset'],q['split'],q['id'])!=('gpqa','diamond',qid)]
        self.review_path.write_text(json.dumps(self.review))
        with self.assertRaisesRegex(ValueError,'explicit content approval'):
            self.plan()

    def test_mutable_history_snapshot_keeps_original_hash_auditable(self):
        source=self.root/'tests'/'_evaluation'/'historical.json'
        source.parent.mkdir(parents=True);source.write_text('old report')
        digest=hashlib.sha256(source.read_bytes()).hexdigest()
        plan={'plan_id':'frozen','history':{'sources':[{'path':str(source),'sha256':digest}]}}
        self.assertEqual(snapshot_mutable_history(plan,repo_root=self.root),1)
        source.write_text('updated report')
        audit=audit_sample_provenance(plan,repo_root=self.root)
        self.assertEqual(audit['verified_count'],1)
        self.assertEqual(audit['failures'],[])

    def test_extend_cli_writes_reviewed_five_method_plan(self):
        path=self.root/'cli-extended.json'
        with contextlib.redirect_stdout(io.StringIO()) as output:
            result=main(['extend','--parent-plan',str(self.parent_path),'--safety-review',str(self.review_path),
                         '--out',str(path),'--quota','5','--root',str(self.fixture.benchmarks),
                         '--exclude-root',str(self.fixture.history)])
        self.assertEqual(result,0)
        self.assertEqual(json.loads(output.getvalue())['questions'],10)
        self.assertEqual(load_sample_plan(path,root=self.fixture.benchmarks)['scope']['methods'],list(EXTENDED_METHODS))


if __name__=='__main__':unittest.main()
