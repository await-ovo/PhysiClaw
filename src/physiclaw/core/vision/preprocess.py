"""Shared frame preprocessing — grayscale/HSV/blur/resize/crop stages.

Every vision module used to re-implement these conversions inline; this
is the one home, so a camera- or codec-level change is a one-place
edit. Parameters deliberately stay per-caller — detection thresholds
elsewhere (change-diff noise floors, blur gates) are tuned against the
exact kernel and size their caller passes, so this module deduplicates
the code, never the tuning. The one exception is `crop_to_phone_screen`'s
view cap, which defaults to ``CONFIG.compact.max_image_edge_px``: that
number is a global LLM-payload budget, not per-caller algorithm tuning.

Two resize flavors exist because their callers normalize different
dimensions: `resize_to_max_edge` caps the long edge (vision-token cap on
cropped views), `resize_to_width` pins the width (sharpness scores are
only comparable at one working width).
"""

import math

import cv2
import numpy as np

from physiclaw.common.config import CONFIG


def grayscale(frame: np.ndarray) -> np.ndarray:
    """BGR → single-channel gray; frames already gray pass through."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame


def to_hsv(frame: np.ndarray) -> np.ndarray:
    """BGR → HSV."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)


def gaussian_blur(frame: np.ndarray, ksize: int) -> np.ndarray:
    """Square Gaussian blur with auto sigma — kills sensor noise and
    sub-pixel wobble before differencing. Callers pass their tuned
    kernel size; there is no shared default on purpose."""
    return cv2.GaussianBlur(frame, (ksize, ksize), 0)


def resize_to_max_edge(frame: np.ndarray, max_edge: int) -> np.ndarray:
    """Downscale so the long edge is at most ``max_edge`` (aspect kept,
    INTER_AREA); smaller frames pass through untouched."""
    if max_edge <= 0:
        raise ValueError("max_edge must be positive")
    long_edge = max(frame.shape[:2])
    if long_edge <= max_edge:
        return frame
    new_size = (
        max(1, frame.shape[1] * max_edge // long_edge),
        max(1, frame.shape[0] * max_edge // long_edge),
    )
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)


def resize_to_width(frame: np.ndarray, width: int) -> np.ndarray:
    """Downscale so the width is at most ``width`` (aspect kept,
    INTER_AREA); narrower frames pass through untouched — upscaling
    would interpolation-smooth genuinely sharp pixels into false blur."""
    if width <= 0:
        raise ValueError("width must be positive")
    h, w = frame.shape[:2]
    if w <= width:
        return frame
    return cv2.resize(
        frame, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA
    )


def phone_screen_crop_box(
    frame: np.ndarray, transforms
) -> tuple[int, int, int, int] | None:
    """Camera pixel rectangle (left, top, right, bottom) enclosing the phone screen.

    Returns None if calibration is missing or the rectangle degenerates
    after clamping to frame bounds.
    """
    if transforms is None:
        return None
    (x0, y0), (x1, y1) = transforms.bbox_to_pixel_rect([0.0, 0.0, 1.0, 1.0])
    h, w = frame.shape[:2]
    left, right = max(0, min(x0, x1)), min(w, max(x0, x1))
    top, bottom = max(0, min(y0, y1)), min(h, max(y0, y1))
    if right <= left or bottom <= top:
        return None
    return (left, top, right, bottom)


def _rectify_phone_screen(
    frame: np.ndarray, pct_to_cam: np.ndarray, max_long_edge: int
) -> np.ndarray | None:
    """Warp the calibrated screen plane into upright logical screen coordinates.

    Output pixel ``(x, y)`` samples ``pct_to_cam(x / out_w, y / out_h)`` in the
    camera frame, so downstream 0-1 detections match ``pct_to_grbl`` even when
    the camera is rotated or sheared relative to the phone. Returns None if
    ``pct_to_cam`` is not a usable 2×3 invertible affine.
    """
    matrix = np.asarray(pct_to_cam, dtype=np.float64)
    if (
        matrix.shape != (2, 3)
        or not np.isfinite(matrix).all()
        or abs(float(np.linalg.det(matrix[:, :2]))) < 1e-8
    ):
        return None
    frame_h, frame_w = frame.shape[:2]
    nat_w = math.hypot(matrix[0, 0] * frame_w, matrix[1, 0] * frame_h)
    nat_h = math.hypot(matrix[0, 1] * frame_w, matrix[1, 1] * frame_h)
    long_edge = max(nat_w, nat_h)
    if long_edge <= 0:
        return None
    scale = min(1.0, max_long_edge / long_edge)
    out_w = max(1, round(nat_w * scale))
    out_h = max(1, round(nat_h * scale))
    warp = matrix.copy()
    warp[0] *= frame_w
    warp[1] *= frame_h
    warp[:, 0] /= out_w
    warp[:, 1] /= out_h
    return cv2.warpAffine(
        frame,
        warp,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
    )


def crop_to_phone_screen(
    frame: np.ndarray, transforms, max_long_edge: int | None = None
) -> np.ndarray:
    """Crop/rectify to the phone-screen region and downscale to cap vision tokens.

    ``max_long_edge`` defaults to ``CONFIG.compact.max_image_edge_px`` —
    the single knob for how large an image the LLM sees. When ``transforms``
    carries a calibrated ``pct_to_cam`` affine, the screen plane is warped into
    upright screen coordinates so normalized 0-1 boxes align with ``pct_to_grbl``
    even when the camera is tilted.

    Returns the frame untouched if calibration is missing. Raises ValueError
    if a calibrated screen does not overlap the frame.
    """
    if max_long_edge is None:
        max_long_edge = CONFIG.compact.max_image_edge_px
    if max_long_edge <= 0:
        raise ValueError("max_long_edge must be positive")
    if transforms is None:
        return frame
    box = phone_screen_crop_box(frame, transforms)
    if box is None:
        raise ValueError("Calibrated phone screen does not overlap the camera frame")
    pct_to_cam = getattr(transforms, "pct_to_cam", None)
    if pct_to_cam is not None:
        rectified = _rectify_phone_screen(frame, pct_to_cam, max_long_edge)
        if rectified is not None:
            return rectified
    left, top, right, bottom = box
    return resize_to_max_edge(frame[top:bottom, left:right], max_long_edge)
