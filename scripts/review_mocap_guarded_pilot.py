"""Apply unchanged physical gates with the guarded qualification provenance."""
import scripts.review_mocap_repertoire as review
from scripts.train_mocap_repertoire_guarded import QUAL


def main():
    review.QUAL=QUAL
    review.main()


if __name__=='__main__':main()
