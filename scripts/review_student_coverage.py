"""Unchanged physical gates routed to the fixed student-coverage endpoint."""
from scripts import review_intrinsic_graph_fit as review
from human_fly.student_coverage_fit import ROOT,VERSION,TARGET
from scripts.train_student_coverage import qualification,verify_runtime_result

if __name__=='__main__':
    review.ROOT=ROOT;review.VERSION=VERSION;review.TARGET=TARGET
    review.qualification=qualification;review.verify_runtime_result=verify_runtime_result
    review.main()
