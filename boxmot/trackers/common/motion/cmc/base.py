# Mikel Broström 🔥 BoxMOT 🧾 Apache-2.0 license
# Full license text: https://github.com/mikel-brostrom/boxmot/blob/master/LICENSES/Apache-2.0.txt

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Tuple, Union

import cv2
import numpy as np

Scale = Union[float, Tuple[int, int], None]
_OBB_GEOMETRY_COLUMNS = 5


class BaseCMC(ABC):
    """
    Base class for camera motion compensation (CMC) modules.

    Contract:
      - `apply(img, dets)` returns an affine warp matrix (2x3) or homography (3x3),
        depending on the method and configuration.
      - `reset()` clears all state that links one frame to the next.
      - `dets` contains geometry in original image scale: AABB ``xyxy`` rows
        (4 columns) or OBB ``xywha`` rows (5 columns).
    """

    grayscale: bool = True
    scale: Scale = 0.15
    target_width: int | None = None
    resize_before_grayscale: bool = False
    requires_frame_pixels: bool = True

    def configure_preprocessing(self, scale: float | None, target_width: int | None) -> None:
        """Set an explicit scale or a resolution-independent working width."""
        if target_width is not None and (
            isinstance(target_width, bool) or not isinstance(target_width, int) or target_width <= 0
        ):
            raise ValueError("target_width must be a positive integer pixel width or None.")
        self.scale = 0.15 if scale is None and target_width is None else (None if scale is None else float(scale))
        self.target_width = target_width

    @abstractmethod
    def apply(self, img: np.ndarray, dets: Optional[np.ndarray] = None) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def reset(self) -> None:
        """Clear all frame-to-frame estimator state."""
        raise NotImplementedError

    def preprocess(self, img: np.ndarray) -> np.ndarray:
        """
        Convert BGR->GRAY (optional) and resize (optional).

        ``resize_before_grayscale`` avoids converting full-resolution pixels
        that downsampling discards. The alternate order can change uint8
        rounding, so estimators opt in explicitly and are evaluated with it.
        Supports:
          - scale as float (fx, fy)
          - scale as (W, H) target size
          - None => downsample to target_width, if set; otherwise no resize
        """
        if img is None or not hasattr(img, "shape"):
            raise ValueError("Expected img to be a valid numpy array.")

        out = img
        original_h, original_w = out.shape[:2]
        if original_h == 0 or original_w == 0:
            raise ValueError("Expected a non-empty image.")
        # Even equal working sizes cannot share history if the input coordinate
        # system changed (for example switching a 1080p stream to 4K).
        image_shape = (original_h, original_w)
        if getattr(self, "_image_shape", image_shape) != image_shape:
            self.reset()
        self._image_shape = image_shape
        grayscale = getattr(self, "grayscale", True)
        resize_first = self.resize_before_grayscale
        if grayscale and not resize_first and out.ndim == 3:
            # assume BGR input
            out = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)

        sc = getattr(self, "scale", None)
        if sc is None and self.target_width is not None:
            sc = min(1.0, self.target_width / original_w)
        if isinstance(sc, (int, float)):
            if sc <= 0:
                raise ValueError(f"scale must be > 0, got {sc}")
            size = (max(1, round(original_w * sc)), max(1, round(original_h * sc)))
            if size != (original_w, original_h):
                out = cv2.resize(out, size, interpolation=cv2.INTER_LINEAR)
        elif sc is not None:
            # treat as explicit size (W, H)
            w, h = int(sc[0]), int(sc[1])
            if w <= 0 or h <= 0:
                raise ValueError(f"Invalid target size for scale: {(w, h)}")
            out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)

        self._preprocess_scale = (out.shape[1] / original_w, out.shape[0] / original_h)
        if grayscale and resize_first and out.ndim == 3:
            out = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        return out

    def restore_transform_scale(self, transform: np.ndarray) -> np.ndarray:
        """Map a transform estimated on a resized image back to image coordinates.

        If preprocessing maps image points with ``p_scaled = S @ p_image``, a
        transform estimated in scaled coordinates must be conjugated as
        ``S^-1 @ H_scaled @ S``. This is required for homographies and for
        non-uniform resize factors; scaling only the translation terms is not
        generally correct.
        """
        matrix = np.asarray(transform)
        original_shape = matrix.shape
        if original_shape not in ((2, 3), (3, 3)):
            raise ValueError(f"Expected a 2x3 affine or 3x3 homography, got {original_shape}")

        scale_x, scale_y = getattr(self, "_preprocess_scale", (1.0, 1.0))
        if not np.isfinite((scale_x, scale_y)).all() or scale_x <= 0.0 or scale_y <= 0.0:
            raise ValueError(f"Invalid preprocessing scale {(scale_x, scale_y)}")

        scales = np.asarray([scale_x, scale_y, 1.0], dtype=matrix.dtype)
        inverse_scales = np.ones_like(scales) / scales
        restored = inverse_scales[: matrix.shape[0], None] * matrix * scales[None, :]
        return restored.astype(matrix.dtype, copy=False)

    @staticmethod
    def is_valid_transform(
        transform: np.ndarray,
        *,
        min_abs_determinant: float = 1e-6,
        max_abs_determinant: float = 1e6,
    ) -> bool:
        """Return whether an affine/homography is finite and non-degenerate."""
        matrix = np.asarray(transform, dtype=np.float64)
        if matrix.shape == (2, 3):
            determinant = float(np.linalg.det(matrix[:, :2]))
        elif matrix.shape == (3, 3):
            determinant = float(np.linalg.det(matrix))
        else:
            return False
        abs_determinant = abs(determinant)
        return bool(
            np.isfinite(matrix).all()
            and np.isfinite(determinant)
            and min_abs_determinant <= abs_determinant <= max_abs_determinant
        )

    @staticmethod
    def has_enough_inliers(
        inliers: Optional[np.ndarray],
        match_count: int,
        *,
        min_inliers: int,
        min_inlier_ratio: float,
    ) -> bool:
        """Validate a RANSAC mask against absolute and relative thresholds."""
        if inliers is None or match_count <= 0:
            return False
        inlier_count = int(np.count_nonzero(inliers))
        return inlier_count >= min_inliers and inlier_count / match_count >= min_inlier_ratio

    def generate_mask(self, img_gray: np.ndarray, dets: Optional[np.ndarray]) -> np.ndarray:
        """
        Create a mask that:
          - keeps a central safe region
          - removes detected dynamic objects (dets)
        `img_gray` must be a 2D grayscale image returned by `preprocess`.
        """
        if img_gray.ndim != 2:
            raise ValueError("generate_mask expects a 2D grayscale image.")

        h, w = img_gray.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)

        # Keep most of the image, drop extreme borders (often noisy for motion estimation).
        y1, y2 = int(0.02 * h), int(0.98 * h)
        x1, x2 = int(0.02 * w), int(0.98 * w)
        mask[y1:y2, x1:x2] = 255

        if dets is None:
            return mask

        dets = np.asarray(dets)
        if dets.size == 0:
            return mask

        scale_x, scale_y = self._preprocess_scale

        # Boxes are either AABB ``xyxy`` rows or OBB ``xywha`` rows in the
        # original image scale. Mask the actual oriented polygon for OBBs so
        # static background inside an enclosing AABB remains available to CMC.
        if dets.shape[1] < 4:
            return mask

        if dets.shape[1] == _OBB_GEOMETRY_COLUMNS:
            geometry = np.asarray(dets[:, :5], dtype=np.float64)
            sizes = np.maximum(geometry[:, 2:4], 1e-4)
            angles = np.degrees(geometry[:, 4])
            # boxPoints has no batch binding. Retain its float32 corner
            # construction so rounding masks to pixels remains unchanged.
            polygons = np.asarray(
                [
                    cv2.boxPoints((tuple(center), tuple(size), float(angle)))
                    for center, size, angle in zip(geometry[:, :2], sizes, angles)
                ]
            )
            polygons *= np.asarray([scale_x, scale_y], dtype=np.float32)
            polygons = np.rint(polygons).astype(np.int32)
            # Filling all contours together applies an even-odd rule at
            # overlaps; individual convex fills preserve the union of masks.
            for polygon in polygons:
                cv2.fillConvexPoly(mask, polygon, 0)
            return mask

        # Copy before scaling: detections may be views used later in matching.
        boxes = np.array(dets[:, :4], dtype=np.float32, copy=True)
        boxes *= np.asarray([scale_x, scale_y, scale_x, scale_y], dtype=np.float32)
        bounds = boxes.astype(int)
        np.clip(bounds, 0, [w, h, w, h], out=bounds)
        valid = np.all(bounds[:, 2:] > bounds[:, :2], axis=1)
        # Each slice is already a compiled fill. A boxes x pixels broadcast
        # would allocate substantially more memory without changing the work.
        for x1b, y1b, x2b, y2b in bounds[valid]:
            mask[y1b:y2b, x1b:x2b] = 0

        return mask
