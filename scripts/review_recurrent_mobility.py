"""Route the complete recurrent endpoint through unchanged600-case evaluation.

No endpoint physics is admitted until the separate recurrent native evaluation
qualification exists and is verified. Reuse the existing case shards, metrics,
full-fall recording, software viewer and source-cluster statistics unchanged.
"""
from contextlib import contextmanager, ExitStack
from pathlib import Path
from unittest.mock import patch

from human_fly.recurrent_mobility_evaluation import load_complete_actor
from human_fly.recurrent_mobility_run import ROOT, load_spec
from scripts import review_mobility as base

NATIVE = Path('artifacts/verification/recurrent-mobility-evaluation-20261107')
SOURCES = ('scripts/review_recurrent_mobility.py',
           'human_fly/recurrent_mobility_evaluation.py',
           'tests/test_recurrent_review_routing.py')


@contextmanager
def recurrent_routing():
    """CLI-local routing; original qualified source bytes remain untouched."""
    sources = tuple(dict.fromkeys((*base.SOURCES, *SOURCES)))
    with ExitStack() as stack:
        for name, value in dict(ROOT=ROOT, load_spec=load_spec,
                load_complete_actor=load_complete_actor, NATIVE=NATIVE, SOURCES=sources).items():
            stack.enter_context(patch.object(base, name, value))
        yield


def main():
    with recurrent_routing():
        # base.main checks the new NATIVE report before loading an actor/world.
        # The routed loader rejects engineering, partial and failed endpoints.
        return base.main()


if __name__ == '__main__': main()
