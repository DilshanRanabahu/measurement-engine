import cv2
import numpy as np
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor, wait

from ..logger import get_logger

logger = get_logger(__name__)


# Debug images (masks, ROIs, overlays, keypoint views) are written here, off the
# scan request: each full-resolution JPEG costs ~0.1 s, and panty wrote ~7 per
# scan before replying. One worker keeps writes in submission order.
_DEBUG_WRITER = ThreadPoolExecutor(max_workers=1, thread_name_prefix='debug-image-writer')
_PENDING = set()
_PENDING_LOCK = threading.Lock()

# `annotated_*` files that are debug views rather than the step's result image.
_DEBUG_ANNOTATED_PREFIXES = (
    'annotated_roi_', 'annotated_semantic_keypoints_', 'annotated_detected_points_',
    'annotated_keypoints_',
)


def _is_result_image(name):
    """annotated_<step>.jpg is what the scan response points at (and app.py waits
    for), so it is written before save_image returns; everything else is debug."""
    return name.startswith('annotated_') and not name.startswith(_DEBUG_ANNOTATED_PREFIXES)


def _write_image(image, filepath, params):
    ext = os.path.splitext(filepath)[1]
    tmp_path = filepath + '.tmp' + ext
    cv2.imwrite(tmp_path, image, params if params else None)
    os.replace(tmp_path, filepath)


def _write_debug_image(image, filepath, params):
    try:
        _write_image(image, filepath, params)
    except Exception as e:
        logger.exception(f"[image] Failed to write debug image {filepath}: {e}")


def _forget(future):
    with _PENDING_LOCK:
        _PENDING.discard(future)


def flush_pending_writes(timeout=None):
    """Wait for queued debug-image writes. Returns True when none are left."""
    with _PENDING_LOCK:
        pending = list(_PENDING)
    if not pending:
        return True
    _, not_done = wait(pending, timeout=timeout)
    return not not_done


class ImageProcessor:
    def __init__(self, out_width=1920, process_scale=3):
        # Check if out_width is divisible by process_scale
        if out_width % process_scale != 0:
            raise ValueError("Output width must be divisible by process scale.")
        
        self.output_width = out_width
        self.process_width = out_width // process_scale
        self.process_scale = process_scale

    
    def read_image(self, image_path=None, resize=True):
        """
        Reads an image from the specified file path.

        Parameters:
        - image_path (str, optional): The path to the image file.

        Returns:
        - numpy.ndarray or None: The loaded image, or None if the path is invalid or image cannot be read.
        """
        if isinstance(image_path, np.ndarray):
            image = image_path
            if resize:
                image = self.resize_image(image, self.output_width)
            return image

        if image_path and os.path.isfile(image_path):
            image = cv2.imread(image_path)
            if image is not None:
                if resize:
                    image = self.resize_image(image, self.output_width)
                return image
        
        logger.error(f"Error: Invalid image path or failed to read image: {image_path}")
        return None
    

    def show_image(self, image, width=640):
        """
        Displays an image, resizing it to the specified width while maintaining aspect ratio.
        The image can either be a file path or an OpenCV image (NumPy array).

        Parameters:
        - image (str or numpy.ndarray): Path to the image file or a NumPy array representing the image.
        - width (int): The desired width to resize the image to before displaying. Defaults to 640.
        """
        if isinstance(image, str):
            image = cv2.imread(image)
            if image is None:
                raise ValueError(f"Could not load image from path: {image}")
        
        if isinstance(image, np.ndarray):
            original_height, original_width = image.shape[:2]
            height = int((width / original_width) * original_height)
            resized_image = cv2.resize(image, (width, height))
            
            cv2.imshow('Image', resized_image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        else:
            raise ValueError("The provided input is neither a valid image path nor an OpenCV image.")
        

    def save_image(self, image, filename="output_image.png", dir=None, jpeg_quality=None):
        """
        Saves an image to the specified directory.

        Parameters:
        - image (numpy.ndarray): The image to be saved.
        - filename (str): The name of the file to save the image as. Defaults to "output_image.png".
        - dir (str): The directory where the image should be saved. Defaults to the current directory.
        - jpeg_quality (int, optional): JPEG quality 0-100. None uses OpenCV default (~95).

        Returns:
        - str: The full path of the saved image.
        """
        if dir is None:
            dir = os.getcwd()

        os.makedirs(dir, exist_ok=True)
        filepath = os.path.join(dir, filename)

        name = str(filename).lower()
        save_intermediate = os.environ.get('SAVE_INTERMEDIATE_IMAGES', 'False').strip().lower() in ('1', 'true', 'yes', 'on')
        save_mask = os.environ.get('SAVE_MASK', 'False').strip().lower() in ('1', 'true', 'yes', 'on')
        save_preprocessed = os.environ.get('SAVE_PREPROCESSED_IMAGE', 'False').strip().lower() in ('1', 'true', 'yes', 'on')

        if not name.startswith('annotated_'):
            if name.startswith('mask_') and not save_mask:
                return filepath
            if name.startswith('preprocessed_image_') and not save_preprocessed:
                return filepath
            if not name.startswith('mask_') and not name.startswith('preprocessed_image_') and not save_intermediate:
                return filepath

        if isinstance(image, np.ndarray):
            params = []
            if jpeg_quality is not None and filepath.lower().endswith(('.jpg', '.jpeg')):
                params = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)]
            if _is_result_image(name):
                _write_image(image, filepath, params)
            else:
                # Copy: callers keep drawing on / reusing their arrays after this returns.
                future = _DEBUG_WRITER.submit(_write_debug_image, image.copy(), filepath, params)
                with _PENDING_LOCK:
                    _PENDING.add(future)
                future.add_done_callback(_forget)
        else:
            raise ValueError("The provided input is not a valid OpenCV image (NumPy array).")

        return filepath


    def to_rgb_and_gray(self, image):
        """
        Converts an image to grayscale and RGB formats.

        Parameters:
        - image (numpy.ndarray): Input image, either grayscale or BGR.

        Returns:
        - rgb_image (numpy.ndarray): RGB format.
        - gray_image (numpy.ndarray): Grayscale format.
        """

        if len(image.shape) == 3 and image.shape[2] == 3:
            gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray_image = image
        rgb_image = cv2.cvtColor(gray_image, cv2.COLOR_GRAY2BGR)
        return rgb_image, gray_image
    

    def resize_image(self, image, width):
        """
        Resize image maintaining aspect ratio.
        
        Parameters:
        - image (numpy.ndarray): Input image.
        - width (int): New width for resizing.

        Returns:
        - resized_image (numpy.ndarray): Resized image.
        """
        aspect_ratio = width / float(image.shape[1])
        height = int(image.shape[0] * aspect_ratio)
        dimensions = (width, height)
        resized_image = cv2.resize(image, dimensions, interpolation=cv2.INTER_AREA)
        return resized_image
    

    def segmentor(self, j_image, thresh = 2.5, resolution=None):
        _, j_image = self.to_rgb_and_gray(j_image)
        img_main = j_image.copy()
        gray_image = self.resize_image(j_image, 640)

        thresh_mean_inv = cv2.adaptiveThreshold(gray_image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 501, 2)
        thresh_gaussian_inv = cv2.adaptiveThreshold(gray_image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
        combined_result = cv2.bitwise_and(thresh_mean_inv, thresh_gaussian_inv)
        cleaned_result = cv2.medianBlur(combined_result, 3)
        closed_result = cv2.morphologyEx(cleaned_result, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

        contours, _ = cv2.findContours(closed_result, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            max_contour = max(contours, key=cv2.contourArea)
            mask = np.zeros_like(gray_image)
            cv2.drawContours(mask, [max_contour], -1, 255, thickness=cv2.FILLED)

            inside_avg_intensity = np.mean(gray_image[mask == 255])
            outside_avg_intensity = np.mean(gray_image[mask == 0])
            intensity_difference = abs(outside_avg_intensity - inside_avg_intensity)
            thresh = intensity_difference / thresh
            threshold_value = int(min(outside_avg_intensity, inside_avg_intensity) + thresh)

            _, binary_outside = cv2.threshold(img_main, threshold_value, 255, cv2.THRESH_BINARY_INV)

            border_pixels = np.concatenate([
                binary_outside[:10, :].flatten(),   # Top border
                binary_outside[-10:, :].flatten(),  # Bottom border
                binary_outside[:, :10].flatten(),   # Left border
                binary_outside[:, -10:].flatten()   # Right border
            ])

            most_common_color = np.bincount(border_pixels).argmax()
            if most_common_color == 255:
                binary_outside = cv2.bitwise_not(binary_outside)

            closed_binary_outside = cv2.morphologyEx(binary_outside, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            closed_binary_outside[:5, :] = closed_binary_outside[-5:, :] = 0
            closed_binary_outside[:, :5] = closed_binary_outside[:, -5:] = 0

            contours_outside, _ = cv2.findContours(closed_binary_outside, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours_outside:
                largest_contour_outside = max(contours_outside, key=cv2.contourArea)

                # final_mask is initially at the same resolution as img_main (original image)
                mask_full = np.zeros_like(img_main)
                largest_contour_full = largest_contour_outside.copy()
                final_mask = np.zeros_like(mask_full)
                cv2.drawContours(final_mask, [largest_contour_full], -1, 255, thickness=1)

                # If a target resolution was provided, scale mask, contour and bbox to that resolution.
                if resolution is not None:
                    # Accept resolution as (height, width)
                    try:
                        target_h, target_w = resolution
                    except Exception:
                        # If resolution not iterable, fallback to original image shape
                        target_h, target_w = img_main.shape[:2]

                    src_h, src_w = final_mask.shape[:2]
                    if (src_h, src_w) != (target_h, target_w) and src_w > 0 and src_h > 0:
                        scale_x = float(target_w) / float(src_w)
                        scale_y = float(target_h) / float(src_h)

                        # Resize the mask (nearest to keep binary)
                        final_mask_resized = cv2.resize(final_mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)

                        # Scale contour points
                        scaled_contour = largest_contour_full.astype(np.float32).copy()
                        scaled_contour[:, 0, 0] = scaled_contour[:, 0, 0] * scale_x
                        scaled_contour[:, 0, 1] = scaled_contour[:, 0, 1] * scale_y
                        scaled_contour = scaled_contour.astype(np.int32)

                        bbox = cv2.boundingRect(scaled_contour)
                        return final_mask_resized, bbox, [scaled_contour]

                # Default: return mask at original image resolution
                bbox = cv2.boundingRect(largest_contour_full)
                return final_mask, bbox, [largest_contour_full]

        # No contour found: return empty mask matching either requested resolution or input image
        if resolution is not None:
            try:
                target_h, target_w = resolution
                return np.zeros((target_h, target_w), dtype=np.uint8), None, []
            except Exception:
                pass

        # Fallback to input image size if available
        if j_image is not None:
            h, w = j_image.shape[:2]
            return np.zeros((h, w), dtype=np.uint8), None, []

        return np.zeros((1080, 1920), dtype=np.uint8), None, []
    
    def detect_corner_points(self, mask, angle_threshold=(20, 150, 220, 340), epsilon_factor=0.003, return_image=False):
        """
        Detects corner points on a garment contour based on angle thresholds.
        Uses contour approximation to find points where the contour changes direction significantly.

        Args:
            mask (np.ndarray): The binary mask image of the garment.
            angle_threshold (tuple): Tuple containing angle thresholds (min1, max1, min2, max2) for identifying corner points.
                                     Points with angles in ranges [min1, max1] or [min2, max2] are considered corners.
            epsilon_factor (float): Factor to determine the precision of contour approximation. Smaller = more precise.
            return_image (bool): If True, returns the image with marked corner points.

        Returns:
            list or tuple: If return_image=False, returns list of corner points (tuples).
                          If return_image=True, returns (corner_points, marked_image).
        """
        # Function to calculate the angle between three points
        def calculate_angle(p1, p2, p3):
            vec1 = np.array(p1) - np.array(p2)
            vec2 = np.array(p3) - np.array(p2)
            angle = np.arctan2(vec2[1], vec2[0]) - np.arctan2(vec1[1], vec1[0])
            angle = np.degrees(angle) % 360
            return angle

        # Threshold and find contours
        _, binary = cv2.threshold(mask, 170, 255, cv2.THRESH_BINARY)
        contours = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not contours:
            return ([], None) if return_image else []

        # Approximate the largest contour
        largest_contour = max(contours, key=cv2.contourArea)
        epsilon = epsilon_factor * cv2.arcLength(largest_contour, True)
        approx_contour = cv2.approxPolyDP(largest_contour, epsilon, True)

        # Calculate angles and find corners
        angles = []
        for i in range(len(approx_contour)):
            p1 = approx_contour[i - 1][0]
            p2 = approx_contour[i][0]
            p3 = approx_contour[(i + 1) % len(approx_contour)][0]
            angle = calculate_angle(p1, p2, p3)
            angles.append(angle)

        # Identify corners based on the angle thresholds
        corner_points = [
            tuple(approx_contour[i][0])
            for i, angle in enumerate(angles)
            if angle_threshold[0] <= angle <= angle_threshold[1] or angle_threshold[2] <= angle <= angle_threshold[3]
        ]

        if return_image:
            marked_image = mask.copy()
            if corner_points:
                for point in corner_points:
                    cv2.circle(marked_image, (int(point[0]), int(point[1])), 20, (255, 255, 255), 2)
            return corner_points, marked_image

        return corner_points    