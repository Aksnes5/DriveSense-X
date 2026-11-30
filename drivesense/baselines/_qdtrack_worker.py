"""Run the upstream QDTrack CLI with explicit video-boundary resets."""

import runpy
import sys
from functools import wraps


def reset_at_video_boundaries(model_type):
    upstream_simple_test = model_type.simple_test

    @wraps(upstream_simple_test)
    def simple_test(model, image, metadata, rescale=False):
        if metadata[0].get("frame_id") == 0:
            model.init_tracker()
        return upstream_simple_test(model, image, metadata, rescale=rescale)

    model_type.simple_test = simple_test


def main():
    from qdtrack.models.mot.qdtrack import QDTrack

    reset_at_video_boundaries(QDTrack)
    sys.argv.pop(0)
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
