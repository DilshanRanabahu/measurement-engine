from .image_processing import ImageProcessor
from .drawings import DrawTool
from .coordinate_analysis import CoordinateAnalyzer
from .mask_analysis import MaskAnalyzer
import cv2
import numpy as np
import math

class OrientationHandler:
    def __init__(self):
        self.body_centroid = None
        self.orientation_deg = None
        self.orientation_rad = None
        self.closest_point_left = None
        self.closest_point_right = None
        self.center = None
        
        # Initialize tool instances
        self.image_processor = ImageProcessor()
        self.draw_tool = DrawTool()
        self.coordinate_analyzer = CoordinateAnalyzer()
        self.mask_analyzer = MaskAnalyzer() 

    
    def __centroid(self, contour):
        M = cv2.moments(contour)
        if M['m00'] != 0:
            cx = int(M['m10'] / M['m00'])
            cy = int(M['m01'] / M['m00'])
        else:
            cx, cy = 0, 0
        return (cx, cy)


    def find_orientation(self, mask, contour, method='corners'):
        if method == 'pca':
            return self.find_orientation_pca(mask, contour)

        centroid = self.__centroid(contour)
        b_p1 = self.mask_analyzer.find_point_at_angle(mask, centroid, 90)
        corners = self.image_processor.detect_corner_points(mask)
        botom_points = self.coordinate_analyzer.nearest_bisection_search(corners, b_p1)
        botom_points = sorted(botom_points, key=lambda p: p[0])

        mask = self.draw_tool.draw_points(mask, botom_points, large_radius=10)
        
        delta = np.array(botom_points[0]) - np.array(botom_points[1])
        angle_radians = np.arctan2(delta[1], delta[0])
        angle_degrees = np.degrees(angle_radians)
        
        if angle_degrees > 90:
            angle_degrees -= 180
        elif angle_degrees < -90:
            angle_degrees += 180

        x1, y1 = botom_points[0]
        x2, y2 = botom_points[1]
        b_center = (int((x1 + x2) // 2), int((y1 + y2) // 2))

        return centroid, angle_degrees, b_center

    def __pca_axis(self, points):
        pts = np.asarray(points, dtype=np.float32)
        if pts.ndim == 3 and pts.shape[1:] == (1, 2):
            pts = pts.reshape(-1, 2)
        if pts.shape[0] < 3:
            return None, None, None
        mean = np.mean(pts, axis=0)
        centered = pts - mean
        cov = np.cov(centered, rowvar=False)
        vals, vecs = np.linalg.eigh(cov)
        order = np.argsort(vals)[::-1]
        vals = vals[order]
        vecs = vecs[:, order]
        major = vecs[:, 0]
        minor = vecs[:, 1]
        major = major / (np.linalg.norm(major) + 1e-8)
        minor = minor / (np.linalg.norm(minor) + 1e-8)
        return mean, major, minor

    def __normalize_angle_90(self, a):
        if a > 90:
            a -= 180
        elif a < -90:
            a += 180
        return a

    def __bottom_band_orientation(self, mask, band_ratio=0.15):
        h, w = mask.shape[:2]
        y_coords, x_coords = np.where(mask == 255)
        if y_coords.size == 0:
            return None, None, None
        y_max = int(np.max(y_coords))
        band_h = max(5, int(h * band_ratio))
        y_min_band = max(0, y_max - band_h)
        band_indices = (y_coords >= y_min_band)
        band_pts = np.stack((x_coords[band_indices], y_coords[band_indices]), axis=-1)
        if band_pts.shape[0] < 10:
            return None, None, None
        mean, major, minor = self.__pca_axis(band_pts)
        if mean is None:
            return None, None, None
        ang_major = math.degrees(math.atan2(major[1], major[0]))
        ang_major = self.__normalize_angle_90(ang_major)
        # Compute a robust bottom center using the row with maximum width in the band
        widths = {}
        for y in range(y_min_band, y_max + 1):
            xs = np.where(mask[y, :] == 255)[0]
            if xs.size >= 2:
                widths[y] = xs[-1] - xs[0]
        if widths:
            y_best = max(widths, key=lambda yy: widths[yy])
            xs_best = np.where(mask[y_best, :] == 255)[0]
            b_center = (int((xs_best[0] + xs_best[-1]) // 2), int(y_best))
        else:
            b_center = (int(round(mean[0])), int(round(mean[1])))
        return ang_major, major, b_center

    def __bottom_cross_section_center(self, mask, centroid, axis_for_hem):
        h, w = mask.shape[:2]
        u = np.asarray(axis_for_hem, dtype=np.float32)
        if u[1] < 0:
            u = -u
        y_coords, x_coords = np.where(mask == 255)
        if len(x_coords) == 0:
            return (int(centroid[0]), int(centroid[1]))
        pts = np.stack((x_coords, y_coords), axis=-1).astype(np.float32)
        c = np.asarray(centroid, dtype=np.float32)
        t = (pts - c) @ u
        idx = int(np.argmax(t))
        p_bottom = pts[idx]
        v_perp = np.array([-u[1], u[0]], dtype=np.float32)
        angle_perp = float(np.degrees(np.arctan2(v_perp[1], v_perp[0])))
        start = p_bottom - 10.0 * u
        start = (max(0, min(w - 1, int(round(start[0])))), max(0, min(h - 1, int(round(start[1])))))
        p_left = self.mask_analyzer.find_point_at_angle(mask, start, angle_perp)
        p_right = self.mask_analyzer.find_point_at_angle(mask, start, angle_perp + 180.0)
        if p_left is not None and p_right is not None:
            return (int((p_left[0] + p_right[0]) // 2), int((p_left[1] + p_right[1]) // 2))
        y = int(p_bottom[1])
        if 0 <= y < h:
            xs = np.where(mask[y, :] == 255)[0]
            if xs.size >= 2:
                return (int((xs[0] + xs[-1]) // 2), y)
        return (int(centroid[0]), int(centroid[1]))

    def find_orientation_pca(self, mask, contour=None):
        y_coords, x_coords = np.where(mask == 255)
        pts = np.stack((x_coords, y_coords), axis=-1)
        if pts.shape[0] < 5 and contour is not None:
            pts = contour.reshape(-1, 2)
        if pts.shape[0] < 5:
            return (0, 0), 0.0, (mask.shape[1] // 2, mask.shape[0] // 2)
        mean, major, minor = self.__pca_axis(pts)
        if mean is None:
            return (0, 0), 0.0, (mask.shape[1] // 2, mask.shape[0] // 2)
        # Compute angles for both eigenvectors and normalize
        ang_major = self.__normalize_angle_90(math.degrees(math.atan2(major[1], major[0])))
        ang_minor = self.__normalize_angle_90(math.degrees(math.atan2(minor[1], minor[0])))
        # Prefer axis closest to horizontal
        if abs(ang_major) <= abs(ang_minor):
            hem_axis = major
            angle_degrees = ang_major
        else:
            hem_axis = minor
            angle_degrees = ang_minor
        # Refine using bottom band if available
        band_angle, band_axis, band_center = self.__bottom_band_orientation(mask)
        if band_angle is not None:
            # If the band suggests a more horizontal orientation, use it
            if abs(band_angle) <= abs(angle_degrees):
                angle_degrees = band_angle
                hem_axis = band_axis if band_axis is not None else hem_axis
        centroid = (int(round(mean[0])), int(round(mean[1])))
        # Prefer band-derived bottom center if computed
        if band_center is not None:
            b_center = band_center
        else:
            b_center = self.__bottom_cross_section_center(mask, centroid, hem_axis)
        return centroid, angle_degrees, b_center


    def rotate_image(self, image, angle, center):
        if angle is None:
            return image
        center = (float(center[0]), float(center[1]))
        (h, w) = image.shape[:2]
        rotation_matrix = cv2.getRotationMatrix2D(center, -angle, 1.0)
        rotated_image = cv2.warpAffine(image, rotation_matrix, (w, h))
        return rotated_image