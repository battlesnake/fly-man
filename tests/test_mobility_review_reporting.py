import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from human_fly.mobility_evaluation import PLAN
from human_fly.mobility_review_reporting import (source_estimate,summarize,mechanics_diagnostics,
    prepare_output,saved_and_remaining,save_case_receipt,completed_case)


def rows_fixture():
    cases=json.loads((PLAN/'cases.json').read_text())['cases']
    return cases,[dict(case=c,outcome=dict(time=30.,event=False),invalid=None,first_failure_time=None,
        mean_com_velocity_error_m_s=.1,mobility_metrics=dict(horizontal_displacement_error_m=.2,
        acquisition=dict(horizon_survivor=True,acquisition_success=True))) for c in cases]


def trace_fixture():
    t=np.arange(4)*.02;angles=np.pi/2+np.arange(4)*.1
    hip=.1*np.c_[np.cos(angles),np.sin(angles),np.zeros(4)]
    return dict(time=t,marker_names=np.array(['femur_r','femur_l']),
        model_markers=np.stack([-hip/2,hip/2],axis=1),linear_momentum=np.ones((4,3)),
        angular_momentum=np.zeros((4,3)),toe_heel_clearance=np.full((4,2,2),.01),
        foot_load=np.array([[0.,2.],[2.,2.],[2.,0.]]),foot_load_time=t[1:]-.002)


class MobilityReviewReportingTests(unittest.TestCase):
    def test_cluster_estimates_keep_missing_values_and_denominators_explicit(self):
        row=source_estimate([None,None,.2,.4],[40,40,41,41])
        self.assertEqual(row['source_clusters'],2);self.assertEqual(row['available_source_clusters'],1)
        self.assertEqual(row['available_cases'],2);self.assertAlmostEqual(row['mean'],.3)
        absent=source_estimate([None,None],[40,41]);self.assertIsNone(absent['mean']);self.assertIsNone(absent['cluster_percentile_95'])

    def test_family_gates_and_subgroups_use_the_sealed_denominators(self):
        cases,rows=rows_fixture();report=summarize(rows,cases)
        self.assertTrue(report['acquisition_gate_passed'])
        self.assertEqual(report['families']['forward']['source_clusters'],10)
        self.assertEqual(report['families']['forward']['subgroups']['0.35']['cases'],20)
        for row in rows[:20]:row['mobility_metrics']['acquisition']['acquisition_success']=False
        self.assertTrue(summarize(rows,cases)['families']['stop']['acquisition_gate_passed'])
        rows[20]['mobility_metrics']['acquisition']['acquisition_success']=False
        self.assertFalse(summarize(rows,cases)['families']['stop']['acquisition_gate_passed'])
        rows[100]['invalid']={'reason':'synthetic'};rows[100]['mean_com_velocity_error_m_s']=None
        rows[100]['mobility_metrics']['acquisition'].update(horizon_survivor=False,acquisition_success=False)
        rows[100]['outcome']=dict(time=0.,event=True)
        forward=summarize(rows,cases)['families']['forward']
        self.assertFalse(forward['acquisition_gate_passed']);self.assertEqual(forward['invalids'],1)
        self.assertEqual(forward['estimates']['velocity_error_m_s']['available_cases'],99)

    def test_partial_duplicate_and_changed_case_matrices_refuse(self):
        cases,rows=rows_fixture()
        with self.assertRaises(ValueError):summarize(rows[:-1],cases)
        with self.assertRaises(ValueError):summarize(rows[:-1]+rows[:1],cases)
        bad=copy.deepcopy(rows);bad[0]['case']['source_index']+=1
        with self.assertRaises(ValueError):summarize(bad,cases)

    def test_saved_mechanics_crop_at_outcome_and_preserve_load_timing(self):
        trace=trace_fixture();row=mechanics_diagnostics(trace,.04)
        self.assertAlmostEqual(row['hip_axis_heading_change_rad'],.2)
        self.assertEqual(row['foot_load_samples'],2);self.assertEqual(row['foot_load_changes'][0],[dict(time=.038,loaded=True)])
        self.assertEqual(row['foot_load_changes'][1],[])
        initial=mechanics_diagnostics(trace,0.);self.assertEqual(initial['foot_load_samples'],0)
        self.assertEqual(initial['load_fraction'],[None,None])
        trace['foot_load_time']+=.002
        with self.assertRaises(AssertionError):mechanics_diagnostics(trace,.04)

    def test_output_identity_and_case_resumption_never_delete_partial_shards(self):
        with tempfile.TemporaryDirectory(prefix='mobility-runner-') as tmp:
            root=Path(tmp);identity=dict(synthetic=True);prepare_output(root,identity)
            self.assertTrue((root/'segments').is_dir())
            with self.assertRaises(ValueError):prepare_output(root,dict(changed=True))
            cases=[dict(id='a'),dict(id='b')];folder=root/'cases/a';folder.mkdir(parents=True)
            (folder/'started.json').write_text('{}')
            with self.assertRaises(FileNotFoundError):saved_and_remaining(root,cases,identity)
            self.assertTrue((folder/'started.json').exists())
            with patch('human_fly.mobility_review_reporting.completed_case',return_value=dict(synthetic=True)) as complete:
                rows,todo=saved_and_remaining(root,cases,identity)
                self.assertEqual(len(rows),1);self.assertEqual(todo,[cases[1]]);complete.assert_called_once()
            (root/'report.json').write_text('{}')
            with self.assertRaises(ValueError):prepare_output(root,identity)

    def test_diagnostic_receipt_detects_postprocessing_changes(self):
        with tempfile.TemporaryDirectory(prefix='mobility-receipt-') as tmp:
            root=Path(tmp);np.savez_compressed(root/'traces.npz',**trace_fixture())
            (root/'mobility-metrics.json').write_text('{}');identity=dict(synthetic=True)
            row=dict(outcome=dict(time=.04));save_case_receipt(root,row,identity)
            with patch('human_fly.mobility_review_reporting.completed_mobility_case',return_value=row):
                self.assertEqual(completed_case(root,{},identity),row)
                (root/'mobility-diagnostics.json').write_text('{}')
                with self.assertRaises(ValueError):completed_case(root,{},identity)


if __name__=='__main__':unittest.main()
