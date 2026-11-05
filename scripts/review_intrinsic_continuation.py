"""Unchanged physical gates with validated interrupted-job continuation provenance."""
from scripts import review_intrinsic_graph_fit as review
from scripts.intrinsic_interruption_support import verify_runtime_result


if __name__=='__main__':
    review.verify_runtime_result=verify_runtime_result
    review.main()
