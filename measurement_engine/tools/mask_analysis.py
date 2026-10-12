import cv2
import numpy as np
import math
import warnings

from ..logger import get_logger

logger = get_logger(__name__)


# First search radius for the windowed nearest-pixel searches below, grown 4x
# per round. Most hits are a few pixels to a few hundred pixels away.
_WINDOW_START_RADIUS = 64


def _search_windows(shape, x, y):
    """Yield (y0, y1, x0, x1, r) windows of growing radius r around (x, y), clipped
    to the image, until one covers the whole image (that last one is not yielded:
    the caller then falls back to the full scan)."""
    h, w = shape[:2]
    r = _WINDOW_START_RADIUS
    while True:
        x0, x1 = max(0, int(np.floor(x - r))), min(w, int(np.ceil(x + r)) + 1)
        y0, y1 = max(0, int(np.floor(y - r))), min(h, int(np.ceil(y + r)) + 1)
        if x0 == 0 and y0 == 0 and x1 == w and y1 == h:
            return
        yield y0, y1, x0, x1, r
        r *= 4


class MaskAnalyzer:
    def __init__(self):
        pass

    def derive_bottom_side_points(self, binary_mask):
        """
        Derive bottom-most left/right hem points from the garment mask.

        Strategy: split the garment contour into left and right halves (by centroid x),
        then pick the bottom-most (highest y) contour point from each half. For a flat
        t-shirt the hem corners are always the lowest points on their respective sides,
        regardless of garment tilt.

        Returns:
        - tuple: (body_r_02, body_l_02)
          body_r_02 = bottom-left hem point  (left side of garment)
          body_l_02 = bottom-right hem point (right side of garment)
        """
        if binary_mask is None:
            return None, None

        mask_u8 = binary_mask if binary_mask.dtype == np.uint8 else binary_mask.astype(np.uint8)
        if mask_u8.max() <= 1:
            mask_u8 = (mask_u8 * 255).astype(np.uint8)

        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return None, None
        contour = max(contours, key=cv2.contourArea)
        pts = contour.reshape(-1, 2)
        if pts.shape[0] < 4:
            return None, None

        cx = float(np.mean(pts[:, 0]))

        left_pts = pts[pts[:, 0] < cx]
        right_pts = pts[pts[:, 0] >= cx]

        if left_pts.shape[0] == 0 or right_pts.shape[0] == 0:
            return None, None

        # Bottom-most point = highest y value
        left_candidate = tuple(map(int, left_pts[np.argmax(left_pts[:, 1])]))
        right_candidate = tuple(map(int, right_pts[np.argmax(right_pts[:, 1])]))

        left_boundary = self.find_closest_boundary_point(mask_u8, left_candidate)
        right_boundary = self.find_closest_boundary_point(mask_u8, right_candidate)

        body_r_02 = (
            int(left_boundary[0]), int(left_boundary[1])
        ) if left_boundary is not None else left_candidate
        body_l_02 = (
            int(right_boundary[0]), int(right_boundary[1])
        ) if right_boundary is not None else right_candidate

        return body_r_02, body_l_02

    def find_closest_boundary_point(self, binary_mask, coordinate):
        """
        Finds the closest non-zero (relevant) coordinate to the given input coordinate in a binary image.

        :param binary_mask: A binary image (2D NumPy array) where relevant features are marked with 1.
        :param coordinate: A tuple (x, y) representing the input coordinate.
        :return: A tuple (x, y) representing the closest relevant coordinate.
        """
        x, y = coordinate
        if binary_mask[y, x] == 1:
            return x, y

        # Search a window around the point before the whole frame: np.where over a
        # full-resolution mask was ~70 ms per call. Any pixel outside a radius-r
        # window is more than r away, so a hit at distance <= r is the global
        # nearest. Windows are scanned row-major like the full frame, so argmin
        # breaks ties on the same pixel.
        for y0, y1, x0, x1, r in _search_windows(binary_mask.shape, x, y):
            win_y, win_x = np.where(binary_mask[y0:y1, x0:x1] == 255)
            if win_y.size == 0:
                continue
            win_x = win_x + x0
            win_y = win_y + y0
            distances = np.sqrt((win_x - x) ** 2 + (win_y - y) ** 2)
            i = np.argmin(distances)
            if distances[i] <= r:
                return (win_x[i], win_y[i])

        boundary_y, boundary_x = np.where(binary_mask == 255)
        distances = np.sqrt((boundary_x - x) ** 2 + (boundary_y - y) ** 2)
        min_distance_index = np.argmin(distances)
        closest_relevant_coordinate = (boundary_x[min_distance_index], boundary_y[min_distance_index])

        return closest_relevant_coordinate
    

    def find_point_at_angle(self, binary_image, start_coordinate, angle):
        if start_coordinate is None:
            logger.warning("find_point_at_angle: start_coordinate is None!")
            return None
        """
        Finds the closest white pixel (nearest intercept) in a binary image that is located at the specified angle
        from the given start coordinate.

        :param binary_image: A binary image (2D NumPy array) where relevant features are marked with 1 or 255.
        :param start_coordinate: A tuple (x, y) representing the input coordinate from which to start the search.
        :param angle: The angle (in degrees) at which to search for the white pixel.
        :return: A tuple (x, y) representing the found coordinate, or None if no such point exists within the image bounds.
        """
        x_start, y_start = start_coordinate

        target_value = 1 if binary_image.max() <= 1 else 255

        # Same window search as find_closest_boundary_point: a cone pixel found at
        # distance <= r inside a radius-r window is the nearest cone pixel anywhere.
        for y0, y1, x0, x1, r in _search_windows(binary_image.shape, x_start, y_start):
            hit = self._closest_at_angle(binary_image[y0:y1, x0:x1], target_value,
                                         x_start, y_start, angle, x0, y0)
            if hit is not None and hit[1] <= r:
                return hit[0]

        hit = self._closest_at_angle(binary_image, target_value, x_start, y_start, angle, 0, 0)
        return hit[0] if hit is not None else None

    @staticmethod
    def _closest_at_angle(region, target_value, x_start, y_start, angle, x0, y0):
        """Nearest `target_value` pixel of `region` (offset by x0, y0) within 1 degree
        of `angle` from the start point, as ((x, y), distance), or None."""
        y_coords, x_coords = np.where(region == target_value)
        if x_coords.size == 0:
            return None
        coords = np.stack((x_coords + x0, y_coords + y0), axis=-1)

        angles_deg = np.degrees(np.arctan2(coords[:, 1] - y_start, coords[:, 0] - x_start))
        angle_differences = (angles_deg - angle + 180) % 360 - 180

        # Find indices where angle difference is close to zero
        angle_threshold = 1  # Adjust this if precision is too tight
        indices_at_angle = np.where(np.abs(angle_differences) < angle_threshold)[0]

        if indices_at_angle.size > 0:
            # Find the closest point among those that match the angle
            distances = np.linalg.norm(coords[indices_at_angle] - np.array([x_start, y_start]), axis=1)
            best = np.argmin(distances)
            return tuple(coords[indices_at_angle[best]]), distances[best]
        return None


    def find_line_intersections(self, binary_mask, line_coord):
        """
        Finds the intersection of a line with white pixels in a binary mask.

        Calculates the angle of the line defined by two points and returns the closest white pixel along 
        that direction using the `find_point_at_angle` method.

        :param binary_mask: 2D NumPy array where white pixels (1s) represent relevant features.
        :param line_coord: Tuple of two (x, y) points defining the line's direction.
        :return: (x, y) coordinates of the closest intersection in the binary mask.
        """
        x1, y1 = line_coord[0]
        x2, y2 = line_coord[1]
        angle_deg = np.degrees(np.arctan2(y2 - y1, x2 - x1))

        return self.find_point_at_angle(binary_mask, line_coord[0], angle_deg)


    def find_extreme_points(self, binary_mask, directions):
        """
        Finds the extreme points (leftmost, rightmost, topmost, bottommost) in a binary mask.

        Parameters:
        - binary_mask: 2D NumPy array where white pixels (255) represent relevant features.
        - directions: List of directions ('left', 'right', 'up', 'down') to find the extreme points.

        Returns:
        - dict: A dictionary with the extreme points for the specified directions. 
                Returns an empty dictionary if the list is empty or directions are invalid.
        """
        y_coords, x_coords = np.where(binary_mask == 255)
        coordinate_list = np.stack((x_coords, y_coords), axis=-1)

        if not coordinate_list.any():
            return {}

        extreme_points = {}

        # Vectorised; the old Python min()/max() with a lambda walked every mask
        # pixel. Same picks: the topmost pixel of the extreme column, and for
        # up/down the first match in row-major order (what min/max returned).
        if 'left' in directions:
            column = np.flatnonzero(x_coords == x_coords.min())
            extreme_points['left'] = tuple(coordinate_list[column[np.argmin(y_coords[column])]])

        if 'right' in directions:
            column = np.flatnonzero(x_coords == x_coords.max())
            extreme_points['right'] = tuple(coordinate_list[column[np.argmin(y_coords[column])]])

        if 'up' in directions:
            extreme_points['up'] = tuple(coordinate_list[np.argmin(y_coords)])

        if 'down' in directions:
            extreme_points['down'] = tuple(coordinate_list[np.argmax(y_coords)])

        return extreme_points


    def air_length(self, point1, point2):
        """
        Calculates the Euclidean distance (air length) between two points in 2D space.

        Parameters:
        - point1: Tuple (x1, y1) representing the coordinates of the first point.
        - point2: Tuple (x2, y2) representing the coordinates of the second point.

        Returns:
        - float: The Euclidean distance between the two points.
        """
        x1, y1 = point1
        x2, y2 = point2
        return np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
    

    def contour_length(self, binary_mask, point1, point2, return_img=False, mode='shortest'):
        """
        Calculates the total length of the contour between two specified boundary points on a binary mask.

        Supports returning either the shortest or the longest path along the contour between the
        two boundary points via the `mode` parameter.

        Parameters:
        - binary_mask: 2D NumPy array where white pixels (255) represent the object's boundary.
        - point1: Tuple (x, y) representing the first boundary point.
        - point2: Tuple (x, y) representing the second boundary point.
        - return_img: Boolean flag to determine if the RGB image with the contour highlighted should be returned.
        - mode: 'shortest' or 'longest' to select which contour segment to return (default: 'shortest').

        Returns:
        - total_length: The total length of the contour between the two points.
        - points_between: NumPy array of contour points between the two specified boundary points.
        - rgb_image: RGB image with the contour drawn between the points if `return_img` is True; otherwise, None.
            
        Raises:
        - ValueError: If either point1 or point2 is not on the boundary of the object in the binary mask.
        """
        if mode not in ('shortest', 'longest'):
            raise ValueError("mode must be 'shortest' or 'longest'")

        if not (binary_mask[point1[1], point1[0]] == 255 and binary_mask[point2[1], point2[0]] == 255):
            warnings.warn("Points are not on the boundary of the object in the binary image.", UserWarning)
        
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        all_points = np.vstack(contours).squeeze()

        if all_points.size == 0:
            raise ValueError("No contour points found in the binary mask.")

        distances_to_point1 = np.sqrt((all_points[:, 0] - point1[0]) ** 2 + (all_points[:, 1] - point1[1]) ** 2)
        distances_to_point2 = np.sqrt((all_points[:, 0] - point2[0]) ** 2 + (all_points[:, 1] - point2[1]) ** 2)
        p1_index = np.argmin(distances_to_point1)
        p2_index = np.argmin(distances_to_point2)

        # Build the two possible paths along the (closed) contour between the two indices.
        if p1_index <= p2_index:
            path_a = all_points[p1_index:p2_index + 1]
            path_b = np.concatenate((all_points[p2_index:], all_points[:p1_index + 1]))
        else:
            path_a = np.concatenate((all_points[p1_index:], all_points[:p2_index + 1]))
            path_b = all_points[p2_index:p1_index + 1]

        def path_length(path):
            if len(path) < 2:
                return 0.0
            diffs = np.diff(path, axis=0)
            dists = np.sqrt(diffs[:, 0] ** 2 + diffs[:, 1] ** 2)
            return float(np.sum(dists))

        len_a = path_length(path_a)
        len_b = path_length(path_b)

        if mode == 'shortest':
            points_between = path_a if len_a <= len_b else path_b
            total_length = min(len_a, len_b)
        else:  # mode == 'longest'
            points_between = path_a if len_a >= len_b else path_b
            total_length = max(len_a, len_b)

        rgb_image = cv2.cvtColor(binary_mask.copy(), cv2.COLOR_GRAY2RGB) if return_img else None
        if return_img and points_between is not None:
            for i in range(len(points_between) - 1):
                start_point = tuple(points_between[i])
                end_point = tuple(points_between[i + 1])
                cv2.line(rgb_image, start_point, end_point, (0, 255, 0), thickness=5)

        return total_length, points_between, rgb_image
    

    def find_centroid(self, mask):
        # Find the coordinates of pixels where the mask value is 255
        y_coords, x_coords = np.where(mask == 255)
        coordinate_list = np.stack((x_coords, y_coords), axis=-1)
        # If there are no coordinates, return None
        if len(coordinate_list) == 0:
            return None
        
        # Calculate the centroid as the mean of the coordinates
        centroid_x = np.mean(x_coords)
        centroid_y = np.mean(y_coords)
        centroid = (round(centroid_x), round(centroid_y))
        
        return centroid

    def find_first_white_pixel_horizontal(self, binary_mask, start_point, direction='right'):
        """
        Finds the first white pixel by scanning horizontally from a start point.
        
        :param binary_mask: A binary image (2D NumPy array) where white pixels are 255.
        :param start_point: A tuple (x, y) representing the starting coordinate.
        :param direction: 'right' to scan rightward (0°), 'left' to scan leftward (180°).
        :return: A tuple (x, y) representing the first white pixel found, or None if not found.
        """
        x_start, y_start = int(start_point[0]), int(start_point[1])
        h, w = binary_mask.shape[:2]
        
        # Validate start point is within bounds
        if not (0 <= y_start < h):
            return None
        
        if direction == 'right':
            # Scan from start_point to the right edge
            for x in range(x_start, w):
                if 0 <= x < w and binary_mask[y_start, x] > 0:
                    return (x, y_start)
        elif direction == 'left':
            # Scan from start_point to the left edge
            for x in range(x_start, -1, -1):
                if 0 <= x < w and binary_mask[y_start, x] > 0:
                    return (x, y_start)
        
        return None

    