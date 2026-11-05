"""Unchanged short-motion admission gates with quaternion-root provenance."""
from human_fly.free_mocap import MotionEnv, VERSION
from scripts.train_free_mocap import QUAL
import scripts.review_mocap_repertoire as review


def configure():
    review.MotionEnv=MotionEnv;review.VERSION=VERSION;review.QUAL=QUAL


def main():
    configure()
    review.main()


if __name__=='__main__':main()
