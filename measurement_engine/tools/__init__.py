from .coordinate_analysis import CoordinateAnalyzer
from .image_processing import ImageProcessor
from .mask_analysis import MaskAnalyzer
from .drawings import DrawTool
from .orientation_correction import OrientationHandler
from .roi_cropping import ROICropper
from .annotate import (
    Annotation,
    ANNOTATION_MAX_WIDTH,
    ANNOTATION_JPEG_QUALITY,
    annotation_scale,
    downscale_for_annotation,
    normalize_annotation_style,
    render_annotation_preview,
    scale_point,
    scale_points,
)
from .world_mapping import (
    aruco_dict_from_name,
    build_marker_grid_object_points,
    estimate_pose_from_markers,
    pixel_to_world_on_plane,
    world_to_pixel,
)

# Create instances with descriptive names
coordinate_analyzer = CoordinateAnalyzer()
image_processor = ImageProcessor()
mask_analyzer = MaskAnalyzer()
draw_tool = DrawTool()
orientation_handler = OrientationHandler()
roi_cropper = ROICropper()
annotator = Annotation()

# Add classes and instances to __all__
__all__ = [
    'CoordinateAnalyzer',
    'ImageProcessor',
    'MaskAnalyzer',
    'DrawTool',
    'OrientationHandler',
    'ROICropper',
    'Annotation',
    'ANNOTATION_MAX_WIDTH',
    'ANNOTATION_JPEG_QUALITY',
    'annotation_scale',
    'downscale_for_annotation',
    'normalize_annotation_style',
    'render_annotation_preview',
    'scale_point',
    'scale_points',
    'aruco_dict_from_name',
    'build_marker_grid_object_points',
    'estimate_pose_from_markers',
    'pixel_to_world_on_plane',
    'world_to_pixel',
    'coordinate_analyzer',
    'image_processor',
    'mask_analyzer',
    'draw_tool',
    'orientation_handler',
    'roi_cropper',
    'annotator',
]
