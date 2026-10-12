"""
core/tools/world_mapping.py

Utility functions for mapping pixel coordinates to real-world positions
using camera intrinsics and extrinsic pose obtained from ArUco marker
detection at runtime.
"""

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# ArUco dictionary helpers
# ---------------------------------------------------------------------------

_ARUCO_DICT_MAP = {
    'DICT_4X4_50':       cv2.aruco.DICT_4X4_50,
    'DICT_4X4_100':      cv2.aruco.DICT_4X4_100,
    'DICT_4X4_250':      cv2.aruco.DICT_4X4_250,
    'DICT_4X4_1000':     cv2.aruco.DICT_4X4_1000,
    'DICT_5X5_50':       cv2.aruco.DICT_5X5_50,
    'DICT_5X5_100':      cv2.aruco.DICT_5X5_100,
    'DICT_5X5_250':      cv2.aruco.DICT_5X5_250,
    'DICT_5X5_1000':     cv2.aruco.DICT_5X5_1000,
    'DICT_6X6_50':       cv2.aruco.DICT_6X6_50,
    'DICT_6X6_100':      cv2.aruco.DICT_6X6_100,
    'DICT_6X6_250':      cv2.aruco.DICT_6X6_250,
    'DICT_6X6_1000':     cv2.aruco.DICT_6X6_1000,
    'DICT_7X7_50':       cv2.aruco.DICT_7X7_50,
    'DICT_7X7_100':      cv2.aruco.DICT_7X7_100,
    'DICT_7X7_250':      cv2.aruco.DICT_7X7_250,
    'DICT_7X7_1000':     cv2.aruco.DICT_7X7_1000,
    'DICT_ARUCO_ORIGINAL': cv2.aruco.DICT_ARUCO_ORIGINAL,
}


def aruco_dict_from_name(name: str):
    """Return a cv2.aruco dictionary object from a string name like 'DICT_4X4_50'."""
    key = name.upper().strip()
    if key not in _ARUCO_DICT_MAP:
        raise ValueError(
            f"Unknown ArUco dictionary: {name!r}.  "
            f"Valid options: {sorted(_ARUCO_DICT_MAP.keys())}"
        )
    return cv2.aruco.getPredefinedDictionary(_ARUCO_DICT_MAP[key])


# ---------------------------------------------------------------------------
# Marker grid object points
# ---------------------------------------------------------------------------

def build_marker_grid_object_points(marker_pose_config: dict) -> dict:
    """
    Compute 3D world-space corner coordinates for each marker in a rectangular grid.

    Grid layout (row-major, y increases downward in world space):
        marker_id = start_id + row * grid_cols + col
        Marker top-left = (col * spacing_x_mm,  row * spacing_y_mm,  0)

    Corner order follows the ArUco convention:
        0: top-left  →  1: top-right  →  2: bottom-right  →  3: bottom-left

    Args:
        marker_pose_config: dict with keys:
            grid_rows (int)          — number of marker rows
            grid_cols (int)          — number of marker columns
            spacing_x_mm (float)     — horizontal distance between marker top-left corners
            spacing_y_mm (float)     — vertical distance between marker top-left corners
            start_id (int)           — ID assigned to the first marker (row=0, col=0)
            marker_length_mm (float) — physical side length of each marker square

    Returns:
        dict {marker_id (int): np.ndarray shape (4, 3) dtype float32}
    """
    grid_rows  = int(marker_pose_config.get('grid_rows',       2))
    grid_cols  = int(marker_pose_config.get('grid_cols',       4))
    spacing_x  = float(marker_pose_config.get('spacing_x_mm', 300.0))
    spacing_y  = float(marker_pose_config.get('spacing_y_mm', 300.0))
    start_id   = int(marker_pose_config.get('start_id',        0))
    marker_len = float(marker_pose_config.get('marker_length_mm', 40.0))

    obj_pts = {}
    for row in range(grid_rows):
        for col in range(grid_cols):
            marker_id = start_id + row * grid_cols + col
            tl_x = col * spacing_x
            tl_y = row * spacing_y
            corners = np.array([
                [tl_x,              tl_y,              0.0],  # top-left
                [tl_x + marker_len, tl_y,              0.0],  # top-right
                [tl_x + marker_len, tl_y + marker_len, 0.0],  # bottom-right
                [tl_x,              tl_y + marker_len, 0.0],  # bottom-left
            ], dtype=np.float32)
            obj_pts[marker_id] = corners
    return obj_pts


# ---------------------------------------------------------------------------
# Pose estimation from ArUco markers
# ---------------------------------------------------------------------------

def estimate_pose_from_markers(detected_corners, detected_ids,
                                marker_object_points: dict,
                                camera_matrix, dist_coeffs=None):
    """
    Estimate camera pose (R, T) from a set of detected ArUco markers whose
    3D world positions are known, using cv2.solvePnP (ITERATIVE method).

    Args:
        detected_corners:      List of corner arrays returned by
                               ArucoDetector.detectMarkers — each element
                               has shape (1, 4, 2) or (4, 2).
        detected_ids:          Corresponding marker IDs, shape (N, 1) or (N,).
        marker_object_points:  dict {marker_id: np.ndarray (4, 3)} mapping
                               known IDs to their 3D world-space corners.
        camera_matrix:         3×3 intrinsic matrix (float64).
        dist_coeffs:           Distortion coefficients.  Pass None or zeros
                               for an already-undistorted image.

    Returns:
        (R, T, reprojection_error):
            R                  — 3×3 rotation matrix (world→camera), float64
            T                  — (3, 1) translation vector in mm, float64
            reprojection_error — mean reprojection error in pixels (float)
        Returns (None, None, None) if insufficient matched marker data.
    """
    if detected_ids is None or len(detected_ids) == 0:
        return None, None, None

    K    = np.array(camera_matrix, dtype=np.float64)
    dist = (np.zeros(5, dtype=np.float64)
            if dist_coeffs is None
            else np.array(dist_coeffs, dtype=np.float64).ravel())

    ids_flat = detected_ids.flatten()
    obj_pts_list = []
    img_pts_list = []

    for i, marker_id in enumerate(ids_flat):
        mid = int(marker_id)
        if mid in marker_object_points:
            obj_pts_list.append(marker_object_points[mid])
            img_pts_list.append(detected_corners[i].reshape(4, 2))

    if not obj_pts_list:
        return None, None, None

    obj_arr = np.vstack(obj_pts_list).astype(np.float64)   # (N*4, 3)
    img_arr = np.vstack(img_pts_list).astype(np.float64)   # (N*4, 2)

    if len(obj_arr) < 4:
        return None, None, None

    success, rvec, tvec = cv2.solvePnP(
        obj_arr, img_arr, K, dist,
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not success:
        return None, None, None

    R, _ = cv2.Rodrigues(rvec)
    T    = tvec.reshape(3, 1)

    proj_pts, _ = cv2.projectPoints(obj_arr, rvec, tvec, K, dist)
    errors = np.linalg.norm(img_arr - proj_pts.reshape(-1, 2), axis=1)
    reprojection_error = float(np.mean(errors))

    return R.astype(np.float64), T.astype(np.float64), reprojection_error


# ---------------------------------------------------------------------------
# Pixel ↔ world mapping
# ---------------------------------------------------------------------------

def pixel_to_world_on_plane(u: float, v: float,
                             camera_matrix,
                             dist_coeffs,
                             R, T,
                             z_plane: float = 0.0):
    """
    Map a pixel (u, v) to its real-world position (x_mm, y_mm) on the
    plane  z = z_plane  via ray–plane intersection.

    Steps:
      1. Undistort the pixel to normalised camera coordinates.
      2. Build the camera-space ray: ray_c = [xn, yn, 1].
      3. Transform to world space using R^T (the inverse rotation).
      4. Intersect with the horizontal plane z = z_plane.

    Args:
        u, v:          Pixel coordinates (in the same image used for
                       calibration — typically the undistorted frame).
        camera_matrix: 3×3 intrinsic matrix (K_new for an undistorted image).
        dist_coeffs:   Distortion coefficients.  Pass None or zeros when the
                       image has already been undistorted.
        R:             3×3 rotation matrix (world→camera), float64.
        T:             Translation vector in mm (world→camera), shape (3,1)
                       or (3,).
        z_plane:       Z-coordinate of the target plane in mm.
                       0 = table surface; use garment thickness for the top
                       face of the fabric.

    Returns:
        (x_mm, y_mm) as floats, or None if the ray is parallel to the plane.
    """
    K    = np.array(camera_matrix, dtype=np.float64)
    dist = (np.zeros(5, dtype=np.float64)
            if dist_coeffs is None
            else np.array(dist_coeffs, dtype=np.float64).ravel())
    R    = np.array(R, dtype=np.float64).reshape(3, 3)
    T    = np.array(T, dtype=np.float64).reshape(3, 1)

    # 1. Undistort pixel → normalised coordinates (K removed internally)
    pts        = np.array([[[float(u), float(v)]]], dtype=np.float64)
    pts_undist = cv2.undistortPoints(pts, K, dist)   # shape (1, 1, 2)
    xn = float(pts_undist[0, 0, 0])
    yn = float(pts_undist[0, 0, 1])

    # 2. Camera-space ray direction
    ray_c = np.array([[xn], [yn], [1.0]], dtype=np.float64)

    # 3. World-space ray origin (camera centre) and direction
    R_inv = R.T                     # R orthogonal  →  R^-1 == R^T
    C_w   = -R_inv @ T              # optical centre in world coords  (3, 1)
    d_w   =  R_inv @ ray_c          # ray direction in world coords   (3, 1)

    # 4. Ray–plane intersection at z = z_plane
    dz = float(d_w[2])
    if abs(dz) < 1e-9:              # ray nearly parallel to the plane
        return None

    t        = (z_plane - float(C_w[2])) / dz
    world_pt = C_w + t * d_w        # (3, 1)

    return (float(world_pt[0]), float(world_pt[1]))


def pixels_to_world_on_plane(uv,
                             camera_matrix,
                             dist_coeffs,
                             R, T,
                             z_plane: float = 0.0):
    """Vectorized :func:`pixel_to_world_on_plane` for an array of pixels.

    Mathematically identical to calling ``pixel_to_world_on_plane`` per point, but
    runs a single ``cv2.undistortPoints`` and one set of matrix ops over all points
    — far cheaper than thousands of per-point calls (e.g. leghole curve lengths).

    Args:
        uv: array-like of shape (N, 2) pixel coordinates.

    Returns:
        np.ndarray of shape (N, 2) world (x_mm, y_mm). Points whose ray is parallel
        to the plane are returned as NaN.
    """
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    if uv.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64)

    K = np.array(camera_matrix, dtype=np.float64)
    dist = (np.zeros(5, dtype=np.float64)
            if dist_coeffs is None
            else np.array(dist_coeffs, dtype=np.float64).ravel())
    R = np.array(R, dtype=np.float64).reshape(3, 3)
    T = np.array(T, dtype=np.float64).reshape(3, 1)

    pts = uv.reshape(-1, 1, 2)
    pts_undist = cv2.undistortPoints(pts, K, dist).reshape(-1, 2)  # (N, 2)

    # Camera-space rays [xn, yn, 1] as columns -> (3, N)
    rays = np.vstack([pts_undist[:, 0], pts_undist[:, 1], np.ones(pts_undist.shape[0])])

    R_inv = R.T
    C_w = -R_inv @ T                 # (3, 1) optical centre
    d_w = R_inv @ rays               # (3, N) ray directions

    dz = d_w[2]
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (z_plane - C_w[2, 0]) / dz
    world = C_w + t * d_w            # (3, N) via broadcasting
    out = np.stack([world[0], world[1]], axis=1)  # (N, 2)
    out[np.abs(dz) < 1e-9] = np.nan
    return out


def world_to_pixel(x_w: float, y_w: float,
                   camera_matrix, R, T,
                   z_plane: float = 0.0):
    """
    Project a world point (x_w, y_w, z_plane) back to pixel coordinates.

    Assumes the image has already been undistorted (no re-distortion applied).

    Args:
        x_w, y_w:      World coordinates in mm.
        camera_matrix: 3×3 intrinsic matrix for the undistorted image.
        R:             3×3 rotation matrix (world→camera).
        T:             Translation vector in mm (world→camera), shape (3,1)
                       or (3,).
        z_plane:       Z-coordinate of the world point in mm.

    Returns:
        (u, v) pixel coordinates as floats, or None if behind the camera.
    """
    K = np.array(camera_matrix, dtype=np.float64)
    R = np.array(R,             dtype=np.float64).reshape(3, 3)
    T = np.array(T,             dtype=np.float64).reshape(3, 1)

    world_pt = np.array([[x_w], [y_w], [z_plane]], dtype=np.float64)
    cam_pt   = R @ world_pt + T             # (3, 1) in camera coords

    if abs(float(cam_pt[2])) < 1e-9:
        return None

    proj = K @ (cam_pt / float(cam_pt[2]))  # (3, 1)
    return (float(proj[0]), float(proj[1]))
