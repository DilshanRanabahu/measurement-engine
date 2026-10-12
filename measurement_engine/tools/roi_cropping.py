"""
Unified ROI cropping utilities for multiple garment types.

This module consolidates ROI cropping functions for jackets, upper garments
(shirts/t-shirts), panties, and trousers into a single, modular file. Each
function is named using the pattern `{garment_type}_{roi_purpose}` for clarity,
and includes a concise docstring describing inputs, outputs, and behavior.

The ROICropper class provides instance methods for all ROI cropping operations:
- jacket_full_roi(image, jacket_mask, jacket_bbox)
- upper_collar_placket_roi(image, mask, bodybbox, center)
- upper_placket_roi(image, placket_bbox)
- upper_left_arm_roi(image, mask, bodybbox, collar_points)
- upper_right_arm_roi(image, mask, bodybbox, collar_points)
- upper_logo_roi(image, collar_points)
- panty_bottom_midpoint(bbox)
- panty_upper_midpoint(bbox)
- panty_left_roi(image, bbox)
- panty_right_roi(image, bbox)
- panty_gusset_roi(image, bbox, type="front")
- trouser_waist_roi(image, waist_keypoint1, waist_keypoint2)

Notes:
- All methods guard against out-of-bounds indices and return `None` pairs
  when a valid ROI cannot be produced.
- Bounding boxes follow the tuple format `(x, y, w, h)` unless otherwise noted.
"""

from typing import Tuple, Optional, List
import numpy as np
import cv2


class ROICropper:
	"""Unified ROI cropping utility class for multiple garment types."""
	
	def __init__(self):
		"""Initialize the ROI cropper."""
		pass

	# ----------------------------- Jacket ROI -----------------------------
	def jacket_full_roi(
		self,
		image: np.ndarray,
		jacket_mask: np.ndarray,
		jacket_bbox: Tuple[int, int, int, int],
	) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int]], Optional[Tuple[int, int, int, int]]]:
		"""Crop the primary jacket ROI using its mask and bounding box.

		Parameters:
		- image: Full input image (H x W x C or H x W).
		- jacket_mask: Binary mask (H x W) with jacket region marked as 255.
		- jacket_bbox: Bounding box of jacket `(x, y, w, h)`.

		Returns:
		- roi: Cropped ROI as `np.ndarray`, or `None` if invalid.
		- roi_origin: Top-left origin `(x, y)` of the ROI, or `None`.
		- roi_bbox: ROI bounding box `(x, y, width, height)`, or `None`.

		Method:
		- Validates image/mask size equality.
		- Computes the median of the highest 600 contour points from the mask
		  to determine a stable center.
		- Crops a 16:9 ROI with height proportional to jacket height.
		"""
		if image is None or jacket_mask is None or jacket_bbox is None:
			return None, None, None

		image_height, image_width = image.shape[:2]
		mask_height, mask_width = jacket_mask.shape[:2]

		if (image_height, image_width) != (mask_height, mask_width):
			raise ValueError("Image and mask are not the same size")

		contour_points = np.column_stack(np.where(jacket_mask == 255))
		if contour_points.size == 0:
			return None, None, None

		# Sort by row (y), take highest (top-most) points then compute median
		sorted_points = contour_points[np.argsort(contour_points[:, 0])]
		highest_600_points = sorted_points[:600]

		if highest_600_points.size > 0:
			median_point = np.median(highest_600_points, axis=0).tolist()  # [row, col]
			median_point.reverse()  # -> [x, y]
		else:
			return None, None, None

		x, y, w, h = jacket_bbox
		if w <= 0 or h <= 0:
			return None, None, None
		roi_height = max(1, h // 3)
		roi_width = int(roi_height * (16 / 9))

		roi_origin_x = max(0, int(median_point[0] - roi_width // 2))
		roi_origin_y = max(0, int(median_point[1] - roi_height // 8))
		roi_end_x = min(image.shape[1], roi_origin_x + roi_width)
		roi_end_y = min(image.shape[0], roi_origin_y + roi_height)

		if roi_origin_x >= roi_end_x or roi_origin_y >= roi_end_y:
			return None, None, None

		roi = image[roi_origin_y:roi_end_y, roi_origin_x:roi_end_x]
		if roi.size == 0:
			return None, None, None
		roi_bbox = (
			roi_origin_x,
			roi_origin_y,
			roi_end_x - roi_origin_x,
			roi_end_y - roi_origin_y,
		)
		roi_origin = (roi_origin_x, roi_origin_y)
		return roi, roi_origin, roi_bbox


	# ----------------------- Upper Garment (Shirt/Tee) -----------------------
	def upper_collar_placket_roi(
		self,
		image: np.ndarray,
		mask: np.ndarray,
		bodybbox: Tuple[int, int, int, int],
		center: Tuple[int, int],
	) -> Tuple[np.ndarray, Tuple[int, int], Tuple[int, int]]:
		"""Crop ROI around the collar/placket based on mask column's highest point.

		Parameters:
		- image: Full input image.
		- mask: Binary mask of the garment (H x W), non-zero indicates garment.
		- bodybbox: Body bounding box `(x, y, w, h)` (w is used to scale ROI).
		- center: Approximate horizontal center `(x_center, y_center)`.

		Returns:
		- roi: Cropped collar/placket ROI.
		- roi_origin: Top-left origin `(x, y)` of ROI.
		- highest_point: Detected highest mask point in the provided column `(x, y)`.
		"""
		x_center, _ = center
		if x_center < 0 or x_center >= mask.shape[1]:
			raise ValueError("Center x-coordinate is out of mask bounds.")

		column = mask[:, x_center]
		y_indices = np.where(column > 0)[0]
		highest_y = y_indices.min() if len(y_indices) > 0 else 0
		highest_point = (x_center, int(highest_y))

		x, y, w, h = bodybbox
		roi_width = int(w // 1.7)
		roi_height = int(roi_width * (16 / 16))

		roi_origin_x = max(0, int(highest_point[0] - roi_width // 2))
		roi_origin_y = max(0, int(highest_point[1] - roi_height // 10))
		roi_end_x = min(image.shape[1], roi_origin_x + roi_width)
		roi_end_y = min(image.shape[0], roi_origin_y + roi_height)

		roi = image[roi_origin_y:roi_end_y, roi_origin_x:roi_end_x]
		roi_origin = (roi_origin_x, roi_origin_y)
		return roi, roi_origin, highest_point


	def upper_placket_roi(
		self,
		image: np.ndarray,
		placket_bbox: Tuple[int, int, int, int],
	) -> Tuple[np.ndarray, Tuple[int, int]]:
		"""Crop ROI directly from a provided placket bounding box.

		Parameters:
		- image: Full input image.
		- placket_bbox: Bounding box `(x1, y1, x2, y2)` (absolute corners).

		Returns:
		- roi: Cropped ROI.
		- roi_origin: Top-left origin `(x1, y1)`.
		"""
		if placket_bbox is None:
			raise ValueError("Placket bounding box is None. Cannot crop ROI.")

		x1, y1, x2, y2 = map(int, placket_bbox)
		x1 = max(0, x1); y1 = max(0, y1)
		x2 = min(image.shape[1], x2); y2 = min(image.shape[0], y2)
		if x1 >= x2 or y1 >= y2:
			return np.zeros((0, 0, *([] if image.ndim == 2 else [image.shape[2]])), dtype=image.dtype), (x1, y1)

		cropped_roi = image[y1:y2, x1:x2]
		roi_origin = (x1, y1)
		return cropped_roi, roi_origin


	def upper_left_arm_roi(
		self,
		image: np.ndarray,
		mask: np.ndarray,
		bodybbox: Tuple[int, int, int, int],
		collar_points: Tuple[Tuple[int, int], Tuple[int, int]],
		width_units: float = 1.5,
		height_units: float = 2.0,
	) -> Tuple[np.ndarray, Tuple[int, int]]:
		"""Crop ROI for the left arm using collar width as the base unit.

		Parameters:
		- image: Full input image.
		- mask: Garment mask (unused for cropping, kept for API symmetry).
		- bodybbox: Body bounding box `(x, y, w, h)`.
		- collar_points: Tuple of left/right collar points `((x_l, y_l), (x_r, y_r))`.
		- width_units: ROI width as a multiple of the collar width.
		- height_units: ROI height as a multiple of the collar width.

		Returns:
		- roi: Left arm ROI.
		- roi_origin: Top-left origin `(x, y)` of ROI.
		"""
		left_collar_point, right_collar_point = collar_points
		collar_width = abs(right_collar_point[0] - left_collar_point[0])
		base_unit = collar_width

		roi_width = int(width_units * base_unit)
		roi_height = int(height_units * base_unit)
		vertical_offset = int(0.1 * base_unit)

		roi_origin_y = max(0, int(left_collar_point[1] - vertical_offset))
		roi_end_x = int(left_collar_point[0])
		roi_origin_x = max(0, roi_end_x - roi_width)
		roi_end_y = min(image.shape[0], roi_origin_y + roi_height)

		roi = image[roi_origin_y:roi_end_y, roi_origin_x:roi_end_x]
		roi_origin = (roi_origin_x, roi_origin_y)
		return roi, roi_origin


	def upper_right_arm_roi(
		self,
		image: np.ndarray,
		mask: np.ndarray,
		bodybbox: Tuple[int, int, int, int],
		collar_points: Tuple[Tuple[int, int], Tuple[int, int]],
		width_units: float = 1.5,
		height_units: float = 2.0,
	) -> Tuple[np.ndarray, Tuple[int, int]]:
		"""Crop ROI for the right arm using collar width as the base unit.

		Parameters:
		- image: Full input image.
		- mask: Garment mask (unused for cropping, kept for API symmetry).
		- bodybbox: Body bounding box `(x, y, w, h)`.
		- collar_points: Tuple of left/right collar points `((x_l, y_l), (x_r, y_r))`.
		- width_units: ROI width as a multiple of the collar width.
		- height_units: ROI height as a multiple of the collar width.

		Returns:
		- roi: Right arm ROI.
		- roi_origin: Top-left origin `(x, y)` of ROI.
		"""
		left_collar_point, right_collar_point = collar_points
		collar_width = abs(right_collar_point[0] - left_collar_point[0])
		base_unit = collar_width

		roi_width = int(width_units * base_unit)
		roi_height = int(height_units * base_unit)
		vertical_offset = int(0.1 * base_unit)

		roi_origin_x = int(right_collar_point[0])
		roi_origin_y = max(0, int(right_collar_point[1] - vertical_offset))
		roi_end_x = min(image.shape[1], roi_origin_x + roi_width)
		roi_end_y = min(image.shape[0], roi_origin_y + roi_height)

		roi = image[roi_origin_y:roi_end_y, roi_origin_x:roi_end_x]
		roi_origin = (roi_origin_x, roi_origin_y)
		return roi, roi_origin


	def upper_logo_roi(
		self,
		image: np.ndarray,
		collar_points: Tuple[Tuple[int, int], Tuple[int, int]],
	) -> Tuple[np.ndarray, Tuple[int, int]]:
		"""Crop ROI for logo detection using collar points as reference.

		Parameters:
		- image: Full input image.
		- collar_points: Tuple of left/right collar points `((x_l, y_l), (x_r, y_r))`.

		Returns:
		- roi: Logo ROI centered below/around the collar.
		- roi_origin: Top-left origin `(x, y)` of ROI.
		"""
		left_collar_point, right_collar_point = collar_points
		collar_width = abs(right_collar_point[0] - left_collar_point[0])

		roi_width = int(2 * collar_width)
		roi_height = int(2 * collar_width)

		roi_origin_x = int(left_collar_point[0] + (collar_width * 0.5))
		roi_origin_y = int(left_collar_point[1])

		roi_end_x = min(image.shape[1], roi_origin_x + roi_width)
		roi_end_y = min(image.shape[0], roi_origin_y + roi_height)

		roi = image[roi_origin_y:roi_end_y, roi_origin_x:roi_end_x]
		roi_origin = (roi_origin_x, roi_origin_y)
		return roi, roi_origin


	# ------------------------------ Panty ROI ------------------------------
	def panty_bottom_midpoint(self, bbox: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
		"""Compute bottom midpoint and dimensions from a panty bounding box.

		Parameters:
		- bbox: Bounding box `(x, y, width, height)`.

		Returns:
		- (height, width, bottom_x, bottom_y): Height/width and bottom midpoint.
		"""
		x, y, width, height = bbox
		return height, width, x + int(width / 2), y + height


	def panty_upper_midpoint(self, bbox: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
		"""Compute upper midpoint based on bottom midpoint for panty ROI.

		Parameters:
		- bbox: Bounding box `(x, y, width, height)`.

		Returns:
		- (height, width, upper_x, upper_y): Height/width and upper midpoint.
		"""
		height, width, bottom_x, bottom_y = self.panty_bottom_midpoint(bbox)
		return height, width, bottom_x, bottom_y - int(height * 0.8)


	def panty_left_roi(
		self,
		image: np.ndarray,
		bbox: Tuple[int, int, int, int],
	) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int]]]:
		"""Crop the left side ROI for panties using the upper midpoint.

		Parameters:
		- image: Full input image.
		- bbox: Panty bounding box `(x, y, width, height)`.

		Returns:
		- left_roi: Cropped left ROI, or `None`.
		- origin: Top-left origin `(x, y)` of ROI, or `None`.
		"""
		height, width, upper_x, upper_y = self.panty_upper_midpoint(bbox)
		rec_height = int(height * 1.5)
		rec_width = int((rec_height / 4) * 3)

		rec_x_min = max(0, int(upper_x - rec_width))
		rec_y_min = max(0, int(upper_y))
		rec_x_max = min(image.shape[1], int(upper_x))
		rec_y_max = min(image.shape[0], int(upper_y + rec_height))

		if rec_x_min < rec_x_max and rec_y_min < rec_y_max:
			left_roi = image[rec_y_min:rec_y_max, rec_x_min:rec_x_max]
			return left_roi, (rec_x_min, rec_y_min)
		return None, None


	def panty_right_roi(
		self,
		image: np.ndarray,
		bbox: Tuple[int, int, int, int],
	) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int]]]:
		"""Crop the right side ROI for panties using the upper midpoint.

		Parameters:
		- image: Full input image.
		- bbox: Panty bounding box `(x, y, width, height)`.

		Returns:
		- right_roi: Cropped right ROI, or `None`.
		- origin: Top-left origin `(x, y)` of ROI, or `None`.
		"""
		height, width, upper_x, upper_y = self.panty_upper_midpoint(bbox)
		rec_height = int(height * 1.5)
		rec_width = int((rec_height / 4) * 3)

		rec_x_min = max(0, int(upper_x))
		rec_y_min = max(0, int(upper_y))
		rec_x_max = min(image.shape[1], int(upper_x + rec_width))
		rec_y_max = min(image.shape[0], int(upper_y + rec_height))

		if rec_x_min < rec_x_max and rec_y_min < rec_y_max:
			right_roi = image[rec_y_min:rec_y_max, rec_x_min:rec_x_max]
			return right_roi, (rec_x_min, rec_y_min)
		return None, None


	def panty_gusset_roi(
		self,
		image: np.ndarray,
		bbox: Tuple[int, int, int, int],
		type: str = "front",
	) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int]]]:
		"""Crop the gusset ROI for panties (front or back).

		Parameters:
		- image: Full input image.
		- bbox: Panty bounding box `(x, y, width, height)`.
		- type: Either "front" or "back" to select ROI geometry.

		Returns:
		- gusset_roi: Cropped gusset ROI, or `None`.
		- origin: Top-left origin `(x, y)` of ROI, or `None`.
		"""
		if not isinstance(type, str):
			raise ValueError("type must be a string: 'front' or 'back'")
		type = type.lower()
		if type not in ("front", "back"):
			raise ValueError("type must be either 'front' or 'back'")

		height, width, bottom_x, bottom_y = self.panty_bottom_midpoint(bbox)

		# Legacy-compatible geometry: bottom-anchored gusset crop for both sides.
		rec_height = int(height * 0.4)
		rec_width = int(rec_height * 1.5)
		rec_y_min = max(0, int(bottom_y - rec_height))
		rec_y_max = min(image.shape[0], int(bottom_y))

		# Center horizontally around bottom midpoint
		rec_x_min = max(0, int(bottom_x - rec_width / 2))
		rec_x_max = min(image.shape[1], int(bottom_x + rec_width / 2))

		# Perform cropping and return ROI with origin
		if rec_x_min < rec_x_max and rec_y_min < rec_y_max:
			gusset_roi = image[rec_y_min:rec_y_max, rec_x_min:rec_x_max]
			return gusset_roi, (rec_x_min, rec_y_min)
		return None, None


	# ----------------------------- Trouser ROI -----------------------------
	def trouser_waist_roi(
		self,
		image: np.ndarray,
		waist_keypoint1: Tuple[int, int],
		waist_keypoint2: Tuple[int, int],
		top_margin_frac: float = 0.1,
	) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int]], Optional[Tuple[int, int, int, int]]]:
		"""Crop trouser ROI using two waist keypoints, maintaining 5:7 aspect.

		Parameters:
		- image: Full input image.
		- waist_keypoint1: First waist keypoint `(x, y)`.
		- waist_keypoint2: Second waist keypoint `(x, y)`.
		- top_margin_frac: Share of the ROI height kept above the waist top, so
		  the waistband edge and the top of the fly (c5) are not cut.

		Returns:
		- roi: Cropped trouser ROI (ensured to be 3-channel BGR), or `None`.
		- roi_origin: Top-left origin `(x, y)` of ROI, or `None`.
		- roi_bbox: ROI bounding box `(x1, y1, x2, y2)`, or `None`.

		Notes:
		- Width is the horizontal distance between the two keypoints.
		- Height is computed as `width * 7 / 5` to maintain 5:7 aspect.
		- The ROI hangs down from the waist top. It used to be centred on the
		  waist line, which left the top half as background and only 0.7x the
		  waist width of trouser below the waist, so on long-rise garments the
		  fly bottom (c4) fell outside the crop and the crotch model missed it.
		"""
		if image is None or waist_keypoint1 is None or waist_keypoint2 is None:
			return None, None, None

		img_h, img_w = image.shape[:2]
		west_width = abs(int(waist_keypoint2[0]) - int(waist_keypoint1[0]))
		if west_width <= 0:
			return None, None, None
		height = int(west_width * 7 / 5)

		x = min(int(waist_keypoint1[0]), int(waist_keypoint2[0]))
		waist_top = min(int(waist_keypoint1[1]), int(waist_keypoint2[1]))
		y = waist_top - int(height * top_margin_frac)

		# Slide the window back inside the image instead of truncating it, so the
		# model keeps seeing a 5:7 crop; only shrink when the image is smaller.
		w = min(west_width, img_w)
		h = min(height, img_h)
		x = min(max(0, x), img_w - w)
		y = min(max(0, y), img_h - h)

		roi = image[y:y + h, x:x + w]
		if roi.size == 0:
			return None, None, None

		# Ensure ROI has 3 channels (convert grayscale to BGR if needed)
		if roi.ndim == 2:
			roi = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)

		roi_origin = (x, y)
		roi_bbox = (x, y, x + w, y + h)
		return roi, roi_origin, roi_bbox

