"""Existing short-motion gates, with broad-exploration provenance and endpoint."""
from human_fly.free_mocap import MotionEnv
from scripts.train_broad_mocap import QUAL, STEPS, VERSION
import scripts.review_mocap_repertoire as review


def main():
    review.MotionEnv, review.VERSION, review.QUAL, review.STEPS = MotionEnv, VERSION, QUAL, STEPS
    review.main()


if __name__ == '__main__':
    main()
