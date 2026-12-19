"""Example 5 — custom fingertips, settings changed while running, and states.

Shows how an application would:
  * choose its own four fingertips (here: both thumbs and both pinkies),
  * tune smoothing and quadrilateral validation,
  * react to the tracking state (TrackingState) instead of raw coordinates,
  * change settings live with engine.update_config (keys 1/2), without reloading
    the model.

Keys: 1 = thumbs + pinkies, 2 = thumbs + index fingers, Q = quit.

Run from the project folder:
    .venv/bin/python examples/05_custom_settings.py
"""

from __future__ import annotations

import dataclasses

import cv2

from hand_tracking import (
    CameraConfig,
    CameraManager,
    EngineConfig,
    FingertipId,
    HandTrackingEngine,
    QuadrilateralConfig,
    RenderConfig,
    Renderer,
    SmoothingConfig,
    TrackingState,
)

THUMBS_AND_PINKIES = (FingertipId.LEFT_THUMB, FingertipId.LEFT_PINKY,
                      FingertipId.RIGHT_THUMB, FingertipId.RIGHT_PINKY)
THUMBS_AND_INDEX = (FingertipId.LEFT_THUMB, FingertipId.LEFT_INDEX,
                    FingertipId.RIGHT_THUMB, FingertipId.RIGHT_INDEX)


def main() -> None:
    config = EngineConfig(
        quadrilateral=QuadrilateralConfig(
            fingertips=THUMBS_AND_PINKIES,   # any 4 different fingertips
            min_area_fraction=0.02,          # at least 2% of the image
            allow_out_of_bounds=False,
        ),
        smoothing=SmoothingConfig(min_cutoff=0.5, beta=40.0, hold_frames=5),  # hold a lost hand a bit longer
    )
    renderer = Renderer(RenderConfig(mirror_display=True, fingertip_labels=True))
    last_state = None

    with HandTrackingEngine(config) as engine, CameraManager(CameraConfig()) as camera:
        for frame, result in engine.stream(camera):
            state = result.status.state
            if state != last_state:  # react to changes, not every frame
                if state is TrackingState.QUADRILATERAL_VALID:
                    area = result.quadrilateral.area
                    print(f"Selection ready ({area:,.0f} px²)")
                elif state is TrackingState.QUADRILATERAL_INVALID:
                    print(f"Selection not usable: {result.quadrilateral.message}")
                elif state is TrackingState.TRACKING_LOST:
                    print("Lost a hand - keep both hands in view")
                else:
                    print(result.status.message)
                last_state = state

            cv2.imshow("Example 5 - 1/2 change fingertips, Q quit", renderer.render(frame, result))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("1"), ord("2")):
                tips = THUMBS_AND_PINKIES if key == ord("1") else THUMBS_AND_INDEX
                quad = dataclasses.replace(engine.config.quadrilateral, fingertips=tips)
                engine.update_config(quadrilateral=quad)  # applies from the next frame
                print("Now using: " + ", ".join(t.name.lower() for t in tips))
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
