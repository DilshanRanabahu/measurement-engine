import concurrent.futures
import cv2
import numpy as np
from scipy.interpolate import Rbf
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, List, Sequence
import supervision as sv
import time
from PIL import Image
import os
import torch
import threading

from .mask_analysis import MaskAnalyzer

from ..logger import get_logger

logger = get_logger(__name__)

mask_analyzer = MaskAnalyzer()

def _configure_nnpack_backend(announce: bool = False) -> None:
    """Enable NNPACK only on supported hardware to avoid repeated fallback warnings."""
    nnpack_backend = getattr(torch.backends, "nnpack", None)
    if nnpack_backend is None:
        return

    try:
        is_supported = bool(nnpack_backend.is_available())
    except Exception:
        is_supported = False

    try:
        nnpack_backend.enabled = is_supported
    except Exception:
        # Some builds may expose read-only backend flags.
        return

    if announce and not is_supported:
        logger.info("[Torch] NNPACK disabled (unsupported hardware)")


_configure_nnpack_backend(announce=True)

from ultralytics import YOLO
from rfdetr import RFDETRSegPreview

# Maps the per-model "rfdetr_variant" config string to the RF-DETR class.
# Built dynamically so the module still imports on older rfdetr installs that
# lack some variants. RFDETRSegNano requires rfdetr>=1.4.0. Add a new variant by
# adding one (name, import) entry below.
_RFDETR_VARIANTS = {"preview": RFDETRSegPreview}

try:
    from rfdetr import RFDETRSegNano
    _RFDETR_VARIANTS["nano"] = RFDETRSegNano
except ImportError:
    logger.warning("[RF-DETR] RFDETRSegNano unavailable (needs rfdetr>=1.4.0); 'nano' variant disabled")

try:
    from rfdetr import RFDETRSeg2XLarge
    _RFDETR_VARIANTS["2xlarge"] = RFDETRSeg2XLarge
except ImportError:
    logger.info("[RF-DETR] RFDETRSeg2XLarge unavailable (needs rfdetr>=1.8.0); '2xlarge' variant disabled")

try:
    from rfdetr import RFDETRSegMedium
    _RFDETR_VARIANTS["medium"] = RFDETRSegMedium
except ImportError:
    logger.info("[RF-DETR] RFDETRSegMedium unavailable (needs rfdetr>=1.8.0); 'medium' variant disabled")


def _resolve_rfdetr_class(variant: str):
    """Return the RF-DETR class for a variant, with a clear error if unavailable."""
    cls = _RFDETR_VARIANTS.get(variant)
    if cls is None:
        raise ValueError(
            f"RF-DETR variant '{variant}' is not available. "
            f"Installed variants: {sorted(_RFDETR_VARIANTS)}. "
            f"If you need 'nano', upgrade rfdetr (pip install 'rfdetr>=1.4.0')."
        )
    return cls

def _resolve_inference_device(device: Optional[str] = None) -> str:
    resolved = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if resolved == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        return "cpu"
    return resolved


# Fallbacks for the per-model tuning fields in model_config.json ('imgsz',
# 'warmup', 'warmup_imgsz'). Used when a model entry omits them.
DEFAULT_YOLO_IMGSZ = 640
DEFAULT_YOLO_WARMUP_IMGSZ = 640
MIN_YOLO_IMGSZ = 320
MAX_YOLO_IMGSZ = 1280


def _clamp_imgsz(value, default: int) -> int:
    """Coerce a configured image size to a sane int, falling back on garbage."""
    try:
        return max(MIN_YOLO_IMGSZ, min(int(value), MAX_YOLO_IMGSZ))
    except (TypeError, ValueError):
        return default


def _build_yolo_predict_kwargs(device: str, imgsz: Optional[int] = None) -> dict:
    predict_kwargs = {
        "save": False,
        "save_txt": False,
        "save_conf": False,
        "save_crop": False,
        "verbose": False,
        "show": False,
        "device": device,
    }
    if device == "cuda":
        predict_kwargs["half"] = True

    predict_kwargs["imgsz"] = _clamp_imgsz(
        DEFAULT_YOLO_IMGSZ if imgsz is None else imgsz, DEFAULT_YOLO_IMGSZ
    )

    return predict_kwargs


class BaseModelBackend(ABC):
    def __init__(self, device: Optional[str] = None, warmup: bool = True):
        self.device = _resolve_inference_device(device)
        self._model = None
        self._warmup_enabled = warmup

    @property
    def model(self):
        if self._model is None:
            self._model = self._load_model()
        return self._model

    @abstractmethod
    def _load_model(self):
        pass

    @abstractmethod
    def infer(self, image):
        pass

    def warmup(self):
        return None


class YOLOBackend(BaseModelBackend):
    def __init__(self, model_path: str, conf_threshold: float = 0.5,
                 device: Optional[str] = None, warmup: bool = True,
                 task: Optional[str] = None, imgsz: Optional[int] = None,
                 warmup_imgsz: Optional[int] = None):
        self.source_model_path = model_path
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        # ONNX files can't always self-describe their task; a pose model
        # mis-guessed as 'detect' silently loses keypoints, so pass it through.
        self.task = task
        self._warmup_imgsz = _clamp_imgsz(
            DEFAULT_YOLO_WARMUP_IMGSZ if warmup_imgsz is None else warmup_imgsz,
            DEFAULT_YOLO_WARMUP_IMGSZ,
        )
        super().__init__(device=device, warmup=warmup)

        self.predict_kwargs = _build_yolo_predict_kwargs(self.device, imgsz)
        runtime_name = os.path.basename(self.model_path.rstrip("/\\"))
        source_name = os.path.basename(self.source_model_path)
        runtime_kind = "ONNXRuntime" if self.model_path.lower().endswith(".onnx") else "PyTorch"
        logger.info(f"[YOLOBackend] Loading {source_name} via {runtime_kind} ({runtime_name}) on {self.device}")
        _ = self.model
        if self._warmup_enabled:
            self.warmup()

    def _load_model(self):
        if self.task:
            return YOLO(self.model_path, task=self.task)
        return YOLO(self.model_path)

    def infer(self, image):
        return self.model.predict(image, conf=self.conf_threshold, **self.predict_kwargs)

    def warmup(self):
        warmup_size = self._warmup_imgsz
        dummy_image = np.zeros((warmup_size, warmup_size, 3), dtype=np.uint8)
        try:
            start_time = time.time()
            _ = self.infer(dummy_image)
            duration_ms = (time.time() - start_time) * 1000
            logger.info(f"[YOLOBackend] Warmed {os.path.basename(self.model_path)} in {duration_ms:.1f} ms")
        except Exception as e:
            logger.warning(f"[YOLOBackend] Warning: warmup failed for {os.path.basename(self.model_path)}: {e}")

class RFDETRModels:
    def __init__(self, model_path: str, classes: Dict[int, str],
                 device: str = "cuda" if torch.cuda.is_available() else "cpu",
                 conf_threshold: float = 0.5,
                 inference_size: Optional[Tuple[int, int]] = None,
                 max_memory_usage: float = 0.7,
                 batch_size: int = 1,
                 variant: str = "preview",
                 model_init_kwargs: Optional[dict] = None):
        """
        Initializes the RFDETRModels class for segmentation inference.

        Args:
            model_path (str): Path to the RF-DETR segmentation model weights.
            classes (Dict[int, str]): Mapping of class IDs to class names.
            device (str): Device to run inference on ("cpu" or "cuda").
            conf_threshold (float): Confidence threshold for detections.
            inference_size (Optional[Tuple[int, int]]): Optional size (width, height) to resize
                                                      input images for faster inference.
            max_memory_usage (float): Kept for signature compatibility; no longer applied.
            batch_size (int): Batch size for inference
            variant (str): RF-DETR class variant ("preview" or "nano"); selects the model class.
            model_init_kwargs (dict): Extra kwargs forwarded to the RF-DETR class (e.g. resolution, num_queries).
        """
        self.model_path = model_path
        self.classes = classes
        self.device = device
        self.conf_threshold = conf_threshold
        self.inference_size = inference_size
        self.max_memory_usage = max_memory_usage
        self.batch_size = batch_size
        self.variant = (variant or "preview").lower()
        self.model_init_kwargs = model_init_kwargs or {}

        # Check CUDA availability
        if self.device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA not available, falling back to CPU")
            self.device = "cpu"

        logger.info(f"📦 RF-DETR ({self.variant}) initializing on device: {self.device}")
        
        # Load model
        self.model = self._load_model()
        
        # Warm up the model
        self._warmup()

    def _load_model(self):
        """Load the configured RF-DETR variant and optimize it for inference."""
        try:
            logger.info(f"Loading model from: {self.model_path}")

            # Resolve the class from the variant factory (RF-DETR handles device internally)
            model_cls = _resolve_rfdetr_class(self.variant)
            model = model_cls(
                pretrain_weights=self.model_path,
                device=self.device,
                **self.model_init_kwargs,
            )

            # Optimize for inference
            logger.info("Optimizing model for inference...")
            model.optimize_for_inference()

            # Let cuDNN auto-tune the fastest kernels for our fixed input shape
            if self.device == "cuda":
                torch.backends.cudnn.benchmark = True

            # RF-DETR classes may not expose eval(); set it where available
            if hasattr(model, 'model') and hasattr(model.model, 'eval'):
                model.model.eval()
            if hasattr(model, 'training'):
                model.training = False

            logger.info(f"Model loaded successfully on {self.device}")
            return model

        except Exception as e:
            logger.exception(f"Error loading model: {e}")
            raise

    def _warmup(self, warmup_size=(640, 640)):
        """Warm up the model with a dummy inference."""
        try:
            logger.info("Warming up model...")
            dummy_image = Image.new('RGB', warmup_size)
            with torch.no_grad():
                _ = self.model.predict(dummy_image, threshold=self.conf_threshold)
            logger.info("Warmup complete")
        except Exception as e:
            logger.warning(f"Warmup failed (non-critical): {e}")

    def infer(self, image: Image.Image) -> sv.Detections:
        """Run inference at native resolution; optionally resize to a fixed working size.

        By default the full-resolution image is passed straight to the model, which
        resizes internally to its trained resolution. If ``inference_size`` is set, the
        image is resized to it and the detections are rescaled back to native size.
        """
        resize_to = self.inference_size
        if resize_to and tuple(resize_to) != image.size:
            input_image = image.resize(resize_to, Image.Resampling.LANCZOS)
        else:
            input_image = image
            resize_to = None

        with torch.no_grad():
            detections = self.model.predict(input_image, threshold=self.conf_threshold)

        if resize_to:
            detections = self._rescale_detections(detections, resize_to, image.size)
        return detections

    def cleanup_gpu_memory(self):
        """Release GPU memory after a measurement session — call once per scan, not per inference.

        No gc.collect(): a full collection cost 0.2-3.5 s per scan with the models
        loaded and freed nothing; refcounting already drops the per-scan tensors.
        """
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    def _rescale_detections(self, detections: sv.Detections, old_wh: Tuple[int, int], new_wh: Tuple[int, int]) -> sv.Detections:
        """Rescale bounding boxes, masks, and polygons from old size to new size."""
        old_w, old_h = old_wh
        new_w, new_h = new_wh
        
        scale_x = new_w / old_w
        scale_y = new_h / old_h

        # Rescale Bounding Boxes (xyxy)
        if detections.xyxy is not None and len(detections.xyxy) > 0:
            detections.xyxy[:, [0, 2]] *= scale_x
            detections.xyxy[:, [1, 3]] *= scale_y

        # Rescale Polygons
        if 'polygon' in detections.data and detections.data['polygon'] is not None:
            new_polygons = []
            for poly in detections.data['polygon']:
                if poly is not None and len(poly) > 0:
                    poly = poly.astype(float)
                    poly[:, 0] *= scale_x
                    poly[:, 1] *= scale_y
                    new_polygons.append(poly.astype(np.int32))
                else:
                    new_polygons.append(poly)
            detections.data['polygon'] = new_polygons

        # Rescale Masks if present and no polygons
        if detections.mask is not None and 'polygon' not in detections.data:
            resized_masks = []
            for mask in detections.mask:
                if mask is not None:
                    mask_uint8 = (mask.astype(np.uint8) * 255)
                    mask_resized = cv2.resize(mask_uint8, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
                    resized_masks.append(mask_resized.astype(bool))
            if resized_masks:
                detections.mask = np.array(resized_masks)

        return detections

    def infer_with_timing(self, image: Image.Image):
        """Run inference and return detections + elapsed time."""
        start = time.time()
        detections = self.infer(image)
        elapsed = time.time() - start
        return detections, elapsed

    def generate_binary_masks(self, detections: sv.Detections, image_size: tuple[int, int]) -> Dict[str, np.ndarray]:
        """Generate per-class binary masks."""
        width, height = image_size
        
        # Initialize masks for each class
        class_masks: Dict[str, np.ndarray] = {
            name: np.zeros((height, width), dtype=np.uint8) 
            for name in self.classes.values()
        }

        if len(detections) == 0:
            return class_masks

        has_masks = detections.mask is not None
        has_polygons = 'polygon' in detections.data and detections.data['polygon'] is not None

        # Process detections
        for i in range(len(detections)):
            try:
                class_id = int(detections.class_id[i])
                
                if class_id not in self.classes:
                    continue
                
                class_name = self.classes[class_id]

                # Strategy 1: Use masks if available
                if has_masks and detections.mask is not None and i < len(detections.mask):
                    mask = detections.mask[i]
                    if mask is not None:
                        # Ensure mask is uint8
                        if mask.dtype == bool:
                            mask_uint8 = (mask * 255).astype(np.uint8)
                        else:
                            mask_uint8 = mask.astype(np.uint8)
                        
                        # Resize if needed
                        if mask_uint8.shape[:2] != (height, width):
                            mask_uint8 = cv2.resize(mask_uint8, (width, height), interpolation=cv2.INTER_NEAREST)
                        
                        class_masks[class_name] = cv2.bitwise_or(class_masks[class_name], mask_uint8)
                
                # Strategy 2: Use polygons if masks not available
                elif has_polygons and detections.data['polygon'] is not None and i < len(detections.data['polygon']):
                    poly = detections.data['polygon'][i]
                    if poly is not None and len(poly) > 0:
                        # Rescale polygon to original image size if needed
                        if np.max(poly[:, 0]) != width or np.max(poly[:, 1]) != height:
                            scale_x = width / np.max(poly[:, 0])
                            scale_y = height / np.max(poly[:, 1])
                            poly_rescaled = poly.copy()
                            poly_rescaled[:, 0] = (poly[:, 0] * scale_x).astype(np.int32)
                            poly_rescaled[:, 1] = (poly[:, 1] * scale_y).astype(np.int32)
                            pts = np.array([poly_rescaled], dtype=np.int32)
                        else:
                            pts = np.array([poly], dtype=np.int32)
                        
                        cv2.fillPoly(class_masks[class_name], pts, 255)
            
            except Exception as e:
                logger.warning(f"Error processing detection {i}: {e}")
                continue

        return class_masks

    def detect_legholes(self, image: Image.Image, save_dir: Optional[str] = None, prefix: str = "leghole"):
        """Detect leghole masks (class_1) and return left/right contours and masks."""
        try:
            detections = self.infer(image)
            masks = self.generate_binary_masks(detections, image.size)
            
            # Get leghole mask (class_1)
            leghole_mask = masks.get("class_1")
            if leghole_mask is None:
                leghole_mask = masks.get("1")
            
            if leghole_mask is None:
                return None, None, None
            
            # Find contours
            contours, _ = cv2.findContours(leghole_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours or len(contours) < 2:
                return leghole_mask, None, None
            
            # Sort contours by area (largest first)
            contours = sorted(contours, key=cv2.contourArea, reverse=True)
            
            # Separate left and right (assuming first two largest are left and right)
            left_contour = None
            right_contour = None
            
            if len(contours) >= 2:
                # Get centroids to determine left/right
                centroids = []
                for cnt in contours[:2]:
                    M = cv2.moments(cnt)
                    if M["m00"] != 0:
                        cx = int(M["m10"] / M["m00"])
                        centroids.append((cx, cnt))
                    else:
                        centroids.append((0, cnt))
                
                # Sort by x-coordinate
                centroids.sort(key=lambda x: x[0])
                if len(centroids) >= 2:
                    left_contour = centroids[0][1]
                    right_contour = centroids[1][1]
            
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
                cv2.imwrite(os.path.join(save_dir, f"{prefix}_mask.png"), leghole_mask)
                
                if left_contour is not None and right_contour is not None:
                    mask_vis = cv2.cvtColor(leghole_mask, cv2.COLOR_GRAY2BGR)
                    cv2.drawContours(mask_vis, [left_contour], -1, (0,255,0), 2)
                    cv2.drawContours(mask_vis, [right_contour], -1, (0,0,255), 2)
                    cv2.imwrite(os.path.join(save_dir, f"{prefix}_contours.png"), mask_vis)
            return leghole_mask, left_contour, right_contour
            
        except Exception as e:
            logger.warning(f"Error in detect_legholes: {e}")
            return None, None, None

    def detect_panty(self, image: Image.Image, save_dir: Optional[str] = None, prefix: str = "panty"):
        """Detect panty mask (class_2) and return mask and largest contour."""
        try:
            detections = self.infer(image)
            masks = self.generate_binary_masks(detections, image.size)
            
            # Get panty mask (class_2)
            panty_mask = masks.get("class_2")
            if panty_mask is None:
                panty_mask = masks.get("2")
            
            if panty_mask is None:
                return None, None
            
            contours, _ = cv2.findContours(panty_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            largest_contour = max(contours, key=cv2.contourArea) if contours else None
            
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
                cv2.imwrite(os.path.join(save_dir, f"{prefix}_mask.png"), panty_mask)
                if largest_contour is not None:
                    mask_vis = cv2.cvtColor(panty_mask, cv2.COLOR_GRAY2BGR)
                    cv2.drawContours(mask_vis, [largest_contour], -1, (255,0,0), 2)
                    cv2.imwrite(os.path.join(save_dir, f"{prefix}_contour.png"), mask_vis)
            
            return panty_mask, largest_contour
            
        except Exception as e:
            logger.warning(f"Error in detect_panty: {e}")
            return None, None
        
    # For compatibility with wrapper: provide detect_legholes as alias for detect_leghole
    def detect_leghole(self, image, roi_origin, mask=None, direction='right', return_keypoints=True):
            """
            Compatibility method for wrapper: returns left or right leghole contour as keypoints.
            """
            leghole_mask, left_contour, right_contour = self.detect_legholes(image)
            if leghole_mask is None or left_contour is None or right_contour is None:
                return None
            contour = left_contour if direction == 'left' else right_contour
            keypoints = [tuple(pt[0]) for pt in contour]
            large_keypoints = [(x + roi_origin[0], y + roi_origin[1]) for (x, y) in keypoints]
            return None, large_keypoints, large_keypoints, keypoints

class RFDETRBackend(RFDETRModels):
    pass


# ---------------------------------------------------------------------------
# Accelerated RF-DETR seg runtimes (ONNX Runtime / OpenVINO IR / TensorRT engine)
#
# These are drop-in replacements for RFDETRBackend for the combined panty model:
# same infer()->sv.Detections surface and the inherited generate_binary_masks(),
# so PantyModelWrapper / panty_measure consume them unchanged. They decode the
# exported graph outputs (dets/labels/masks) identically to the quantization
# workspace's common_postprocess.py.
# ---------------------------------------------------------------------------

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _preprocess_seg_input(pil_image, size_wh):
    """RGB -> BILINEAR resize -> /255 -> ImageNet norm -> NCHW float32 (1,3,H,W).

    Must match rfdetr's ONNX input contract exactly (rfdetr/export/_onnx/inference.py).
    """
    w, h = size_wh
    pil = pil_image.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    arr = (arr - _IMAGENET_MEAN) / _IMAGENET_STD
    arr = arr.transpose(2, 0, 1)[np.newaxis]
    return np.ascontiguousarray(arr, dtype=np.float32)


def _sigmoid_np(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -88, 88)))


# --- Mask refinement: GrabCut + morphology + contour smoothing ----------------
# Refines coarse RF-DETR segmentation masks by:
#   1. GrabCut: snaps boundary to real image edges
#   2. Morphology: smooths, fills holes, keeps largest region
#   3. Contour smoothing: Gaussian blur on closed curve -> clean native-res boundary
# Applied per instance on crop at work_size (~900) for speed, then mapped to original.
@dataclass
class RefineConfig:
    work_size: int = 900
    mask_thresh: float = 0.5
    box_margin: int = 20
    use_grabcut: bool = True
    grabcut_iters: int = 1
    grabcut_margin: int = 8
    min_area_ratio: float = 0.3
    smooth_kernel: int = 5
    contour_smooth_sigma: float = 3.0


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    if contours:
        cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
    return filled


def _largest_component(mask: np.ndarray) -> np.ndarray:
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num <= 1:
        return mask
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == largest, 255, 0).astype(np.uint8)


class MaskRefiner(ABC):
    def refine(self, mask: np.ndarray, image: Optional[np.ndarray] = None) -> np.ndarray:
        raise NotImplementedError


class MorphologicalRefiner(MaskRefiner):
    def __init__(self, kernel_size: int = 5):
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    def refine(self, mask, image=None):
        m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.kernel)
        m = _fill_holes(m)
        return _largest_component(m)


class GrabCutRefiner(MaskRefiner):
    def __init__(self, iters: int = 1, min_area_ratio: float = 0.3, margin: int = 8):
        self.iters = iters
        self.min_area_ratio = min_area_ratio
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin, margin))

    def refine(self, mask, image=None):
        if image is None or mask.max() == 0:
            return mask
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image.shape[2] == 3 else image
        inner = cv2.erode(mask, self.kernel, iterations=2)
        outer = cv2.dilate(mask, self.kernel, iterations=2)
        gc = np.full(mask.shape, cv2.GC_PR_BGD, np.uint8)
        gc[mask > 0] = cv2.GC_PR_FGD
        gc[inner > 0] = cv2.GC_FGD
        gc[outer == 0] = cv2.GC_BGD
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(bgr, gc, None, bgd_model, fgd_model, self.iters, cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            return mask
        refined = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        if refined.sum() < self.min_area_ratio * mask.sum():
            return mask
        return refined


class RefinementPipeline(MaskRefiner):
    def __init__(self, refiners: list):
        self.refiners = refiners

    def refine(self, mask, image=None):
        for refiner in self.refiners:
            mask = refiner.refine(mask, image)
        return mask


def _smooth_and_map_to_original(mask_work: np.ndarray, orig_size, smooth_sigma: float = 3.0) -> np.ndarray:
    """Smooth contours with closed-curve Gaussian, scale to original, redraw filled."""
    orig_W, orig_H = orig_size
    h, w = mask_work.shape
    sx, sy = orig_W / w, orig_H / h
    contours, _ = cv2.findContours(mask_work, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros((orig_H, orig_W), np.uint8)
    for c in contours:
        pts = c[:, 0, :].astype(np.float32)
        n = len(pts)
        if n >= 8 and smooth_sigma > 0:
            radius = int(round(3 * smooth_sigma))
            kernel = cv2.getGaussianKernel(2 * radius + 1, smooth_sigma).flatten()
            padded = np.concatenate([pts[-radius:], pts, pts[:radius]], axis=0)
            xs = np.convolve(padded[:, 0], kernel, mode="same")[radius:-radius]
            ys = np.convolve(padded[:, 1], kernel, mode="same")[radius:-radius]
            pts = np.stack([xs, ys], axis=1)
        pts[:, 0] *= sx
        pts[:, 1] *= sy
        cv2.fillPoly(out, [pts.round().astype(np.int32)], 255)
    return out


class SegmentationRefiner:
    """Refines coarse masks via GrabCut + morphology + contour smoothing."""

    def __init__(self, config: Optional[RefineConfig] = None):
        self.cfg = config or RefineConfig()
        refiners: list = []
        if self.cfg.use_grabcut:
            refiners.append(GrabCutRefiner(self.cfg.grabcut_iters, self.cfg.min_area_ratio, self.cfg.grabcut_margin))
        refiners.append(MorphologicalRefiner(self.cfg.smooth_kernel))
        self.pipeline = RefinementPipeline(refiners)

    def refine(self, soft_masks: Sequence[np.ndarray], boxes: Sequence[Sequence[int]],
               image_rgb: np.ndarray, return_coarse: bool = False):
        """Refine list of soft masks at work resolution, return binary masks at original resolution."""
        orig_H, orig_W = image_rgb.shape[:2]
        ws = self.cfg.work_size
        work_rgb = cv2.resize(image_rgb, (ws, ws))
        out_masks: List[np.ndarray] = []
        coarse_masks: List[np.ndarray] = []
        for soft, box in zip(soft_masks, boxes):
            coarse_work, refined_work = self._refine_one(soft, box, work_rgb)
            final = _smooth_and_map_to_original(refined_work, (orig_W, orig_H), self.cfg.contour_smooth_sigma)
            out_masks.append(final)
            if return_coarse:
                coarse_up = cv2.resize(coarse_work, (orig_W, orig_H), interpolation=cv2.INTER_NEAREST)
                coarse_masks.append(coarse_up)
        return (out_masks, coarse_masks) if return_coarse else out_masks

    def _refine_one(self, soft_full, box, work_rgb):
        """Threshold soft mask, run pipeline on padded crop, paste back (work resolution)."""
        ws = self.cfg.work_size
        m = self.cfg.box_margin
        if soft_full.shape[:2] != (ws, ws):
            soft_full = cv2.resize(soft_full, (ws, ws), interpolation=cv2.INTER_LINEAR)
        x1 = max(0, int(box[0]) - m); y1 = max(0, int(box[1]) - m)
        x2 = min(ws, int(box[2]) + m); y2 = min(ws, int(box[3]) + m)
        coarse = np.zeros((ws, ws), np.uint8)
        coarse[soft_full >= self.cfg.mask_thresh] = 255
        if x2 <= x1 or y2 <= y1:
            return coarse, coarse
        crop_img = np.ascontiguousarray(work_rgb[y1:y2, x1:x2])
        crop_mask = np.ascontiguousarray(coarse[y1:y2, x1:x2])
        refined_crop = self.pipeline.refine(crop_mask, crop_img)
        refined = np.zeros((ws, ws), np.uint8)
        refined[y1:y2, x1:x2] = refined_crop
        return coarse, refined


def _decode_seg_outputs(dets, labels, masks, native_wh, classes,
                        conf_threshold=0.5, mask_threshold=0.5,
                        image_rgb=None, refiner=None):
    """Decode raw (dets, labels, masks) tensors into an sv.Detections with
    native-resolution boolean masks via SegmentationRefiner if available.

    dets   : (N,4) normalized cxcywh in [0,1]
    labels : (N,C+1) logits (trailing no-object column dropped)
    masks  : (N,mh,mw) per-query mask logits
    """
    ow, oh = native_wh
    dets = np.asarray(dets)
    logits = np.asarray(labels)[:, :-1]
    masks = np.asarray(masks)

    scores_all = _sigmoid_np(logits)
    scores = scores_all.max(axis=-1)
    cls = scores_all.argmax(axis=-1)
    keep = np.where(scores > conf_threshold)[0]

    # Collect all valid detections (above conf threshold, valid class)
    candidates = []
    for i in keep:
        cid = int(cls[i])
        if cid not in classes:
            continue
        cx, cy, bw, bh = [float(v) for v in dets[i]]
        box = [(cx - bw / 2) * ow, (cy - bh / 2) * oh,
               (cx + bw / 2) * ow, (cy + bh / 2) * oh]
        candidates.append({
            'idx': i, 'cid': cid, 'score': float(scores[i]),
            'box': box, 'soft_mask': _sigmoid_np(masks[i])
        })

    if not candidates:
        return sv.Detections.empty()

    # Apply refinement if available
    if refiner is not None and image_rgb is not None:
        try:
            soft_masks = [c['soft_mask'] for c in candidates]
            # Scale boxes from native resolution to work resolution
            work_size = refiner.cfg.work_size
            scale_x, scale_y = work_size / ow, work_size / oh
            boxes = [[int(c['box'][0] * scale_x), int(c['box'][1] * scale_y),
                      int(c['box'][2] * scale_x), int(c['box'][3] * scale_y)]
                     for c in candidates]
            refined_masks = refiner.refine(soft_masks, boxes, image_rgb)
            for c, refined in zip(candidates, refined_masks):
                c['mask'] = (refined > mask_threshold).astype(bool)
        except Exception as e:
            logger.warning(f"Refinement failed ({e}); falling back to basic thresholding")
            for c in candidates:
                m = cv2.resize(c['soft_mask'], (ow, oh), interpolation=cv2.INTER_LINEAR)
                c['mask'] = (m > mask_threshold).astype(bool)
    else:
        # Basic thresholding without refinement
        for c in candidates:
            m = cv2.resize(c['soft_mask'], (ow, oh), interpolation=cv2.INTER_LINEAR)
            c['mask'] = (m > mask_threshold).astype(bool)

    # Filter out empty masks and build output
    xyxy, confs, cids, mlist = [], [], [], []
    for c in candidates:
        if not c['mask'].any():
            continue
        xyxy.append(c['box'])
        confs.append(c['score'])
        cids.append(c['cid'])
        mlist.append(c['mask'])

    if not mlist:
        return sv.Detections.empty()

    return sv.Detections(
        xyxy=np.asarray(xyxy, dtype=np.float32),
        mask=np.asarray(mlist, dtype=bool),
        confidence=np.asarray(confs, dtype=np.float32),
        class_id=np.asarray(cids, dtype=int),
    )


_OV_CORE = None
_OV_CORE_LOCK = threading.Lock()
# Compiled OpenVINO blobs. Outside the install tree so package upgrades leave it
# alone; safe to delete (rebuilt on the next load). OpenVINO invalidates entries
# itself when the model, CPU or OpenVINO version changes.
OV_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "rms-app", "openvino")


def _get_ov_core():
    """One shared ov.Core with the compiled-model cache enabled.

    Compiling the INT8 RF-DETR IR took 7.7 s on a dev CPU and 2.3 s from the
    cache, and it was paid again on every garment switch. A cache that cannot be
    set up only costs speed: fall back to an uncached Core.
    """
    global _OV_CORE
    with _OV_CORE_LOCK:
        if _OV_CORE is None:
            import openvino as ov
            core = ov.Core()
            try:
                os.makedirs(OV_CACHE_DIR, exist_ok=True)
                core.set_property({"CACHE_DIR": OV_CACHE_DIR})
            except Exception as e:
                logger.info(f"[OpenVINO] Model cache disabled ({e})")
            _OV_CORE = core
        return _OV_CORE


class OpenVINOSegBackend(RFDETRModels):
    """Combined RF-DETR seg model served by an OpenVINO IR.

    Inherits generate_binary_masks/infer_with_timing from RFDETRModels; overrides
    loading + infer. RFDETRModels.__init__ is intentionally bypassed (it would load
    a torch rfdetr model).
    """

    def __init__(self, model_path, classes, inference_size=(768, 768),
                 device="CPU", conf_threshold=0.5, mask_threshold=0.5, warmup=True,
                 refine_masks=False, refine_params=None):
        import openvino as ov  # imported lazily so the app runs without openvino installed

        if isinstance(inference_size, int):
            inference_size = (inference_size, inference_size)
        self.model_path = model_path
        self.classes = classes
        self.conf_threshold = conf_threshold
        self.mask_threshold = mask_threshold
        self.inference_size = tuple(inference_size)
        # GrabCut + morphology + contour smoothing mask refinement (None = off).
        cfg = RefineConfig(**(refine_params or {})) if refine_masks else None
        self.refiner = SegmentationRefiner(cfg) if cfg else None
        # App-facing device label stays "cpu"/"cuda" semantics; OV target is separate.
        self.device = "cpu"
        self._ov_device = device

        logger.info(f"[OpenVINOSegBackend] Loading {os.path.basename(model_path)} on OpenVINO {device}")
        self._core = _get_ov_core()
        # Single-image latency: use all physical cores for one request and pin
        # threads to cores (better cache locality). CPU-only properties are guarded.
        cfg = {"PERFORMANCE_HINT": "LATENCY"}
        if str(device).upper().startswith("CPU"):
            cfg["ENABLE_CPU_PINNING"] = True
        try:
            self._compiled = self._core.compile_model(model_path, device, cfg)
        except Exception as e:
            logger.warning(f"[OpenVINOSegBackend] compile with tuning failed ({e}); using defaults")
            self._compiled = self._core.compile_model(model_path, device)
        self._input_port = self._compiled.inputs[0]
        # A port can carry several tensor names (e.g. masks is also the producing
        # Einsum's output name), and get_any_name() may return the wrong one — so
        # match against the full name set, falling back to ONNX output order
        # (0=dets, 1=labels, 2=masks).
        outs = list(self._compiled.outputs)

        def _find_port(name, default_idx):
            for p in outs:
                try:
                    if name in p.get_names():
                        return p
                except Exception:
                    pass
            if default_idx < len(outs):
                return outs[default_idx]
            raise ValueError(f"OpenVINO IR missing output '{name}'")

        self._port_dets = _find_port("dets", 0)
        self._port_labels = _find_port("labels", 1)
        self._port_masks = _find_port("masks", 2)
        if warmup:
            self._warmup()

    def _warmup(self):
        try:
            start = time.time()
            _ = self.infer(Image.new("RGB", self.inference_size))
            logger.info(f"[OpenVINOSegBackend] Warmed in {(time.time()-start)*1000:.1f} ms")
        except Exception as e:
            logger.warning(f"[OpenVINOSegBackend] Warning: warmup failed: {e}")

    def infer(self, image):
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        native_wh = image.size
        x = _preprocess_seg_input(image, self.inference_size)
        res = self._compiled({self._input_port: x})
        dets = res[self._port_dets][0]
        labels = res[self._port_labels][0]
        masks = res[self._port_masks][0]
        image_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8) if self.refiner else None
        return _decode_seg_outputs(
            dets, labels, masks, native_wh, self.classes,
            conf_threshold=self.conf_threshold, mask_threshold=self.mask_threshold,
            image_rgb=image_rgb, refiner=self.refiner,
        )

    def cleanup_gpu_memory(self):
        # Nothing to release per scan: the runtime keeps its own buffers, and a
        # forced gc.collect() here cost 0.2-3.5 s per scan (see RFDETRModels).
        pass


class ONNXSegBackend(RFDETRModels):
    """Combined RF-DETR seg model served by an ONNX graph via onnxruntime.

    Same surface as OpenVINOSegBackend (and the same dets/labels/masks decode).
    Selected when a model config sets `onnx_path`; meant for models with no
    quantized IR, where the FP32 graph is the only accelerated runtime.
    RFDETRModels.__init__ is intentionally
    bypassed (it would load a torch rfdetr model).
    """

    def __init__(self, model_path, classes, inference_size=(768, 768),
                 conf_threshold=0.5, mask_threshold=0.5, warmup=True,
                 refine_masks=False, refine_params=None, providers=None):
        import onnxruntime as ort  # lazy: the app runs without onnxruntime installed

        if isinstance(inference_size, int):
            inference_size = (inference_size, inference_size)
        self.model_path = model_path
        self.classes = classes
        self.conf_threshold = conf_threshold
        self.mask_threshold = mask_threshold
        self.inference_size = tuple(inference_size)
        cfg = RefineConfig(**(refine_params or {})) if refine_masks else None
        self.refiner = SegmentationRefiner(cfg) if cfg else None

        available = ort.get_available_providers()
        if providers:
            providers = [p for p in providers if p in available]
        if not providers:
            providers = (["CUDAExecutionProvider"] if "CUDAExecutionProvider" in available else []) \
                + ["CPUExecutionProvider"]
        self.device = "cuda" if providers[0] == "CUDAExecutionProvider" else "cpu"

        so = ort.SessionOptions()
        # Single image at a time: full graph optimization, one inference stream.
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        logger.info(f"[ONNXSegBackend] Loading {os.path.basename(model_path)} on {providers[0]}")
        self._session = ort.InferenceSession(model_path, sess_options=so, providers=providers)
        self._input_name = self._session.get_inputs()[0].name
        # Bind outputs by name where the export provides them, else by graph order
        # (0=dets, 1=labels, 2=masks) to match the ONNX output contract.
        out_names = [o.name for o in self._session.get_outputs()]
        self._out_names = [
            next((n for n in out_names if n == want), out_names[idx] if idx < len(out_names) else None)
            for idx, want in enumerate(("dets", "labels", "masks"))
        ]
        if any(n is None for n in self._out_names):
            raise ValueError(f"ONNX model missing seg outputs; got {out_names}")
        if warmup:
            self._warmup()

    def _warmup(self):
        try:
            start = time.time()
            _ = self.infer(Image.new("RGB", self.inference_size))
            logger.info(f"[ONNXSegBackend] Warmed in {(time.time()-start)*1000:.1f} ms")
        except Exception as e:
            logger.warning(f"[ONNXSegBackend] Warning: warmup failed: {e}")

    def infer(self, image):
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        native_wh = image.size
        x = _preprocess_seg_input(image, self.inference_size)
        dets, labels, masks = self._session.run(self._out_names, {self._input_name: x})
        image_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8) if self.refiner else None
        return _decode_seg_outputs(
            dets[0], labels[0], masks[0], native_wh, self.classes,
            conf_threshold=self.conf_threshold, mask_threshold=self.mask_threshold,
            image_rgb=image_rgb, refiner=self.refiner,
        )

    def cleanup_gpu_memory(self):
        # Nothing to release per scan: the runtime keeps its own buffers, and a
        # forced gc.collect() here cost 0.2-3.5 s per scan (see RFDETRModels).
        pass


class TensorRTSegBackend(RFDETRModels):
    """Combined RF-DETR seg model served by a TensorRT engine (FP16).

    Same surface as OpenVINOSegBackend. Requires `tensorrt` + `pycuda` and a CUDA
    GPU; the engine is built by tensorrt/build_trt.bat on the target host. Untested
    on CPU-only machines — instantiated only when CUDA + an engine file are present.
    """

    def __init__(self, model_path, classes, inference_size=(768, 768),
                 conf_threshold=0.5, mask_threshold=0.5, warmup=True,
                 refine_masks=False, refine_params=None):
        import tensorrt as trt  # noqa: F401  (lazy)
        import pycuda.driver as cuda
        import pycuda.autoinit  # noqa: F401  (initializes CUDA context)

        if isinstance(inference_size, int):
            inference_size = (inference_size, inference_size)
        self.model_path = model_path
        self.classes = classes
        self.conf_threshold = conf_threshold
        self.mask_threshold = mask_threshold
        self.inference_size = tuple(inference_size)
        self.device = "cuda"
        cfg = RefineConfig(**(refine_params or {})) if refine_masks else None
        self.refiner = SegmentationRefiner(cfg) if cfg else None

        trt_logger = trt.Logger(trt.Logger.WARNING)
        with open(model_path, "rb") as f, trt.Runtime(trt_logger) as rt:
            self._engine = rt.deserialize_cuda_engine(f.read())
        self._context = self._engine.create_execution_context()
        self._trt = trt
        self._cuda = cuda
        self._stream = cuda.Stream()
        # Bind tensor names -> host/device buffers (lazily sized on first infer).
        self._io = [self._engine.get_tensor_name(i) for i in range(self._engine.num_io_tensors)]
        self._dev = {}
        self._host = {}
        if warmup:
            try:
                self.infer(Image.new("RGB", self.inference_size))
            except Exception as e:
                logger.warning(f"[TensorRTSegBackend] Warning: warmup failed: {e}")

    def infer(self, image):
        trt, cuda = self._trt, self._cuda
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        native_wh = image.size
        x = _preprocess_seg_input(image, self.inference_size)

        in_name = next(n for n in self._io
                       if self._engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self._context.set_input_shape(in_name, x.shape)
        outputs = {}
        for name in self._io:
            shape = tuple(self._context.get_tensor_shape(name))
            dtype = trt.nptype(self._engine.get_tensor_dtype(name))
            nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
            if name not in self._dev or self._host.get(name) is None or self._host[name].nbytes != nbytes:
                self._dev[name] = cuda.mem_alloc(nbytes)
                self._host[name] = cuda.pagelocked_empty(int(np.prod(shape)), dtype)
            self._context.set_tensor_address(name, int(self._dev[name]))
            if self._engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                outputs[name] = (shape, dtype)

        host_in = np.ascontiguousarray(x.ravel(), dtype=trt.nptype(self._engine.get_tensor_dtype(in_name)))
        cuda.memcpy_htod_async(self._dev[in_name], host_in, self._stream)
        self._context.execute_async_v3(self._stream.handle)
        decoded = {}
        for name, (shape, dtype) in outputs.items():
            cuda.memcpy_dtoh_async(self._host[name], self._dev[name], self._stream)
        self._stream.synchronize()
        for name, (shape, dtype) in outputs.items():
            decoded[name] = self._host[name].reshape(shape)

        image_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8) if self.refiner else None
        return _decode_seg_outputs(
            decoded["dets"][0], decoded["labels"][0], decoded["masks"][0],
            native_wh, self.classes,
            conf_threshold=self.conf_threshold, mask_threshold=self.mask_threshold,
            image_rgb=image_rgb, refiner=self.refiner,
        )

    def cleanup_gpu_memory(self):
        # Nothing to release per scan: the runtime keeps its own buffers, and a
        # forced gc.collect() here cost 0.2-3.5 s per scan (see RFDETRModels).
        pass


# ======================================================================================
# Armhole sewline tracing (tshirt_seg)
# ======================================================================================
# The seam is the arc of the BODY panel's outline that borders a SLEEVE, where the
# leftover region = full AND NOT body [AND NOT collar]. Nothing is fitted or
# interpolated: every vertex is a pixel the segmentation put on the boundary.
#
# The subtraction is the delicate part, and it is why this does not simply take the
# two longest arcs. This model annotates `full` disjoint from `body_potion` -- `full`
# is the garment *minus* the body panel -- so the leftover is the two sleeves PLUS the
# trim that runs round the hem, the neckline and the side seams. Trim borders the body
# outline exactly the way a sleeve does, and the hem arc spans the whole garment width,
# so it is *longer* than either armhole: ranking arcs by length picks the hem first and
# drops a real armhole. Observed failures were a hem traced as the right seam, and a
# neckline plus a hem traced as the pair while both armholes were missed.
#
# So sleeves are identified first and each one yields its own arc:
#   1. Sever thin trim with an opening, and rank what survives by how THICK it is --
#      the max inscribed circle, i.e. the peak of the distance transform. A sleeve
#      runs to a couple of hundred pixels; even a chunky rib or contrast hem band is
#      an order of magnitude thinner. Thickness separates them; length does not.
#   2. Assign each sleeve to a side by which side of the body centroid it sits on, so
#      left/right comes from the sleeve rather than from sorting two arbitrary arcs.
#   3. Trace one arc per sleeve, and require it to look like an armhole -- running
#      down the garment rather than across it, and not down at the hem.
# A side with no qualifying sleeve returns None. That matters more than it sounds:
# these feed P0020/P0267, and a hem returned as a seam is not a near miss, it is a
# confident wrong measurement.

TSHIRT_SEG_CLASS_FULL = "full"            # whole garment (body + sleeves)
TSHIRT_SEG_CLASS_BODY = "body_potion"     # torso / body panel (spelling is the model's)
TSHIRT_SEG_CLASS_COLLAR = "collar_curve"  # collar, subtracted from the sleeve region


def _seam_disk(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def _seam_contiguous_runs_closed(flags: np.ndarray) -> list:
    """Runs of consecutive True indices on a CLOSED sequence (wrap-around aware)."""
    n = len(flags)
    if flags.all():
        return [list(range(n))]
    if not flags.any():
        return []
    runs, cur = [], []
    for i in range(n):
        if flags[i]:
            cur.append(i)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    if len(runs) > 1 and flags[0] and flags[-1]:      # merge across the wrap point
        first = runs.pop(0)
        runs[-1] = runs[-1] + first
    return runs


def _seam_sleeve_blobs(rest, min_radius, min_area):
    """Sleeve-shaped components of the leftover region, thickest first.

    "Thick" is the largest circle that fits inside the component -- the peak of its
    distance transform. That is what separates a sleeve from the trim around the hem
    and neckline: a sleeve admits a circle of a couple of hundred pixels on a 4k
    frame, a trim band only its own half-width. Area does not separate them (a hem
    band that wraps the whole garment is large) and neither does arc length.

    Returns [(component_mask, centroid_x, radius, area), ...].
    """
    binary = (rest > 0).astype(np.uint8)
    num, labels, stats, cents = cv2.connectedComponentsWithStats(binary, 8)
    if num <= 1:
        return []
    # One transform for the whole region, then read each component's peak out of it.
    dt = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    blobs = []
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        sel = labels == i
        radius = float(dt[sel].max())
        if radius < min_radius:
            continue
        blobs.append((sel, float(cents[i][0]), radius, area))
    blobs.sort(key=lambda b: b[2], reverse=True)
    return blobs


def _seam_arc_for_sleeve(cnt, sleeve_sel, adjacency_px, min_points, smooth):
    """Longest arc of the body outline that borders this one sleeve."""
    near = cv2.dilate(sleeve_sel.astype(np.uint8), _seam_disk(adjacency_px))
    h, w = near.shape
    xs = np.clip(cnt[:, 0], 0, w - 1)
    ys = np.clip(cnt[:, 1], 0, h - 1)
    runs = [r for r in _seam_contiguous_runs_closed(near[ys, xs] > 0) if len(r) >= min_points]
    if not runs:
        return None
    return _seam_smooth_line(cnt[max(runs, key=len)], smooth)


def _seam_looks_like_armhole(arc, body_y0, body_y1, max_rel_y=0.75):
    """Reject an arc that is shaped or placed like trim rather than an armhole.

    An armhole runs down the garment from shoulder tip to armpit; the hem and the
    neckline run across it. And an armhole lives in the upper body -- the 0.75 cut
    only excludes the bottom quarter, where nothing but the hem can be.
    """
    dx = abs(float(arc[-1, 0]) - float(arc[0, 0]))
    dy = abs(float(arc[-1, 1]) - float(arc[0, 1]))
    if dy <= dx:
        return False
    span = max(1.0, float(body_y1 - body_y0))
    return (float(arc[:, 1].mean()) - body_y0) / span <= max_rel_y


def _seam_orient_top_to_bottom(line: np.ndarray) -> np.ndarray:
    """Shoulder tip first, armpit last.

    Ordering by image y, which is what the arm_sewing path did too (it sorted its
    keypoints by y). The frame is never rotated upright, but the garment is laid
    flat under a fixed overhead camera, so the shoulder is above the armpit.
    """
    return line if line[0, 1] <= line[-1, 1] else line[::-1]


def _seam_smooth_line(line: np.ndarray, k: int) -> np.ndarray:
    """Light moving-average smoothing of the polyline (keeps endpoints)."""
    if k < 3 or len(line) < k:
        return line.astype(int)
    k = k if k % 2 == 1 else k + 1
    pad = k // 2
    x = np.pad(line[:, 0].astype(float), pad, mode="edge")
    y = np.pad(line[:, 1].astype(float), pad, mode="edge")
    kern = np.ones(k) / k
    xs = np.convolve(x, kern, mode="valid")
    ys = np.convolve(y, kern, mode="valid")
    return np.stack([xs, ys], axis=1).round().astype(int)


def masks_to_arm_lines(body_mask, full_mask, collar_mask=None,
                       adjacency_px=9, min_points=25, smooth=5, open_px=0,
                       min_sleeve_radius=None, min_sleeve_area_frac=0.01):
    """Given the BODY and FULL segmentations, return the two arm sewing lines.

    Returns ``(left_line, right_line)`` where each is an ordered ``(N, 2)`` int array
    of (x, y) pixel coordinates running from the shoulder tip (top) to the armpit
    (bottom), or ``None`` if that side had no qualifying sleeve. `left_line` is the
    image-left armhole, decided by which side of the body its sleeve sits on.

    See the notes at the top of this section for why sleeves are ranked by thickness
    rather than arcs by length.
    """
    body = (body_mask > 127).astype(np.uint8)
    full = (full_mask > 127).astype(np.uint8)

    body_area = int(body.sum())
    if body_area == 0:
        return None, None

    # Leftover region = everything in `full` that is not body (and not collar). For
    # this model that is the two sleeves plus the garment's trim, not sleeves alone.
    rest = full.copy()
    rest[body > 0] = 0
    if collar_mask is not None:
        rest[(collar_mask > 127)] = 0

    # Opening first, to sever trim that runs into a sleeve — without it a hem band
    # joined to the cuff arrives as one component and drags the hem into that
    # sleeve's arc. Erode-then-dilate, so the sleeve keeps its extent and only the
    # thin tail goes.
    if open_px and open_px > 0:
        rest = cv2.morphologyEx(rest, cv2.MORPH_OPEN, _seam_disk(int(open_px)))
    if rest.sum() == 0:
        return None, None

    # Thickness floor scales with the garment, not the frame: a garment that does not
    # fill the view still has sleeves in proportion to its own body panel.
    if min_sleeve_radius is None:
        min_sleeve_radius = 0.05 * float(np.sqrt(body_area))
    blobs = _seam_sleeve_blobs(rest, min_sleeve_radius, min_sleeve_area_frac * body_area)
    if not blobs:
        return None, None

    # ordered outline of the body
    contours, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None, None
    cnt = max(contours, key=cv2.contourArea)[:, 0, :]   # (M, 2) ordered (x, y), closed loop

    ys_body, xs_body = np.where(body > 0)
    body_cx = float(xs_body.mean())
    body_y0, body_y1 = int(ys_body.min()), int(ys_body.max())

    # One arc per sleeve, thickest sleeve first. A side is only claimed once an arc
    # actually passes, so a sleeve whose arc is rejected lets the next blob on that
    # side try instead of silently losing it.
    sides = {}
    for sel, cx, _radius, _area in blobs:
        side = "left" if cx < body_cx else "right"
        if side in sides:
            continue
        arc = _seam_arc_for_sleeve(cnt, sel, adjacency_px, min_points, smooth)
        if arc is None or not _seam_looks_like_armhole(arc, body_y0, body_y1):
            continue
        sides[side] = _seam_orient_top_to_bottom(arc)

    return sides.get("left"), sides.get("right")


# One inference lock for every YOLO model in the process, not one per
# GarmentDetector: backends are shared between detectors across garment switches
# (models/garment_models.py _BACKEND_CACHE), and ultralytics predict() is not safe
# to call concurrently on one model. A lock per model was tried and was slower on
# CPU (tshirt front median 2.47 s vs 2.29 s, p90 3.64 s vs 2.81 s): each runtime
# already uses every core, so concurrent models only fight over them.
_INFERENCE_LOCK = threading.Lock()


def _model_lock(model) -> threading.Lock:
    """Lock to hold while running `model`. Kept per call site so a per-model
    policy can come back if a GPU host benefits from it."""
    return _INFERENCE_LOCK


class GarmentDetector:
    def __init__(self, backends: Optional[Dict[str, BaseModelBackend]] = None,
                 models: Optional[Dict[str, object]] = None,
                 confident: float = 0.5,
                 device: Optional[str] = None,
                 predict_kwargs: Optional[dict] = None):
        self.backends = backends or {}
        model_objects = models or {
            name: backend.model
            for name, backend in self.backends.items()
            if hasattr(backend, "model")
        }

        self._cmodel = model_objects.get("collar_front")
        self._bmodel = model_objects.get("collar_back")
        self._logo_model = model_objects.get("logo")
        self._arm_model = model_objects.get("arm_sewing")
        self._leghole_model = model_objects.get("leghole")
        self._crotch_model = model_objects.get("crotch")
        self._neckline_model = model_objects.get("neckline")
        self._tshirt_seg_model = model_objects.get("tshirt_seg")
        self.confident = confident

        provided_models = [
            self._cmodel,
            self._bmodel,
            self._logo_model,
            self._arm_model,
            self._leghole_model,
            self._crotch_model,
            self._neckline_model,
            self._tshirt_seg_model,
        ]
        if all(model is None for model in provided_models):
            raise ValueError("At least one model backend must be provided")

        self._device = device or self._infer_device_from_backends() or _resolve_inference_device(None)
        self._predict_kwargs = predict_kwargs or self._infer_predict_kwargs_from_backends() or _build_yolo_predict_kwargs(self._device)
        # Each backend carries its own predict kwargs (imgsz is configured per
        # model in model_config.json), so keep them keyed by the underlying model
        # object. self._predict_kwargs stays the fallback for the models=-only
        # construction path, which has no backends to look up.
        self._kwargs_by_model = {
            id(backend.model): dict(backend.predict_kwargs)
            for backend in self.backends.values()
            if hasattr(backend, "model") and getattr(backend, "predict_kwargs", None)
        }
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._cache = {}
        # Inference goes through the process-wide _model_lock, not a per-detector
        # lock: backends are shared between detectors across garment switches.
        # The CLAHE object is this detector's own.
        self._clahe_lock = threading.Lock()

    def _infer_device_from_backends(self):
        for backend in self.backends.values():
            backend_device = getattr(backend, "device", None)
            if backend_device:
                return backend_device
        return None

    def _infer_predict_kwargs_from_backends(self):
        for backend in self.backends.values():
            predict_kwargs = getattr(backend, "predict_kwargs", None)
            if predict_kwargs:
                return dict(predict_kwargs)
        return None

    def clear_cache(self):
        self._cache.clear()

    def _predict_kwargs_for(self, model):
        """Predict kwargs configured for this specific model, else the shared set."""
        return self._kwargs_by_model.get(id(model), self._predict_kwargs)

    # ============ INTERNAL HELPER METHODS ============

    def _detect_bbox(self, model, roi):
        """
        Internal helper method to detect bounding boxes using a given model.

        Args:
            model: The YOLO model to use for detection.
            roi (np.ndarray): The input image (ROI) where detection is to be performed.

        Returns:
            np.ndarray or None: The bounding box with the highest confidence score, or None if no boxes are detected.
        """
        # Thread-safe model inference
        with _model_lock(model):
            results = model.predict(roi, conf=self.confident, **self._predict_kwargs_for(model))

        max_conf, max_conf_bbox = -1, None

        for result in results:
            boxes = result.boxes.xyxy
            scores = result.boxes.conf
            for box, score in zip(boxes, scores):
                if score > max_conf:
                    max_conf = score
                    max_conf_bbox = box

        return max_conf_bbox


    def _detect_bbox_with_class(self, model, roi, target_class=None):
        """
        Internal helper method to detect bounding boxes with optional class filtering.

        Args:
            model: The YOLO model to use for detection.
            roi (np.ndarray): The input image (ROI) where detection is to be performed.
            target_class (int, optional): Target class to filter. If None, returns highest confidence box.

        Returns:
            tuple: (max_conf_bbox, max_conf) or None if no detection.
        """
        # Thread-safe model inference
        with _model_lock(model):
            results = model.predict(roi, conf=self.confident, **self._predict_kwargs_for(model))

        max_conf, max_conf_bbox = -1, None

        for result in results:
            boxes = result.boxes.xyxy
            scores = result.boxes.conf
            classes = result.boxes.cls if hasattr(result.boxes, 'cls') else None

            for box, score, cls in zip(boxes, scores, classes if classes is not None else [None] * len(boxes)):
                if target_class is not None and cls is not None and int(cls) != target_class:
                    continue
                if score > max_conf:
                    max_conf = score
                    max_conf_bbox = box

        return max_conf_bbox, max_conf


    def _roi_to_larger(self, coordinates, roi_origin):
        """
        Convert ROI coordinates to larger image coordinates.

        Args:
            coordinates (list): List of coordinate tuples.
            roi_origin (tuple): Origin of the ROI (x, y).

        Returns:
            list: Converted coordinates in larger image space.
        """
        ret_list = []
        for coordinate in coordinates:
            x = int(coordinate[0]) + int(roi_origin[0])
            y = int(coordinate[1]) + int(roi_origin[1])
            ret_list.append((x, y))
        return ret_list
    
    def __rotate_coordinate(self, point, center, angle):
        """
        Rotate a point around a center by a given angle.
        """
        angle_rad = np.radians(angle)
        rotation_matrix = np.array([
            [np.cos(angle_rad), -np.sin(angle_rad)],
            [np.sin(angle_rad),  np.cos(angle_rad)]
        ])
        
        translated_point = np.array(point) - np.array(center)
        rotated_point = np.dot(rotation_matrix, translated_point)
        new_point = tuple(rotated_point + np.array(center))
        new_point = (int(new_point[0]), int(new_point[1]))
        return new_point


    def _preprocess_image(self, image, use_clahe=True):
        """
        Preprocess image with CLAHE enhancement for improved contrast.
        Assumes input is RGB and returns RGB.

        Args:
            image (np.ndarray): Input RGB image.
            use_clahe (bool): Apply CLAHE for contrast enhancement. Default True.

        Returns:
            np.ndarray: Processed RGB image.
        """
        # Convert to grayscale for CLAHE processing
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

        # Apply CLAHE for contrast enhancement
        if use_clahe:
            # Thread-safe CLAHE application (OpenCV CLAHE is not thread-safe)
            with self._clahe_lock:
                enhanced_gray = self.clahe.apply(gray_image)
        else:
            enhanced_gray = gray_image

        # Convert back to RGB
        enhanced = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2BGR)

        return enhanced
    
    def _interpolation_curve(self, points, num_points=50, epsilon=50):
        """
        Create an interpolation curve through given points using RBF.

        Args:
            points (list): List of (x, y) points.
            num_points (int): Number of points in the interpolation curve.
            epsilon (float): Epsilon parameter for RBF.

        Returns:
            list: Interpolated curve points.
        """
        def rotate_points(pts, angle_deg):
            angle_rad = np.radians(angle_deg)
            rotation_matrix = np.array([
                [np.cos(angle_rad), -np.sin(angle_rad)],
                [np.sin(angle_rad), np.cos(angle_rad)]
            ])
            return [tuple(np.round(np.dot(rotation_matrix, [x, y]), decimals=10)) for x, y in pts]

        # Rotate points 90 degrees counterclockwise
        rotated_points = rotate_points(points, 90)
        x = np.array([coord[0] for coord in rotated_points])
        y = np.array([coord[1] for coord in rotated_points])

        # Radial Basis Function interpolation
        rbf = Rbf(x, y, function='multiquadric', epsilon=epsilon)
        x_curve = np.linspace(min(x), max(x), num_points)
        y_curve = rbf(x_curve)
        curve = rotate_points(list(zip(x_curve, y_curve)), -90)

        return curve

    def _mask_intercept(self, binary_image, start_coordinate, angle=90):
        x_start, y_start = start_coordinate
        
        y_coords, x_coords = np.where(binary_image == 255)
        coords = np.stack((x_coords, y_coords), axis=-1)
        angles_deg = np.degrees(np.arctan2(coords[:, 1] - y_start, coords[:, 0] - x_start))

        angle_differences = (angles_deg - angle + 180) % 360 - 180
        indices_at_angle = np.where(np.abs(angle_differences) < 1)[0]

        if indices_at_angle.size > 0:
            closest_coord = tuple(coords[indices_at_angle][0])
            return closest_coord
        return None

    # ============ UPPER GARMENTS (Collar, Zipper, Logo) ============

    def detect_collar_jacket(self, roi, ore_ang, return_image=False):
        """
        Detects the collar point in the given region of interest (ROI) image.

        Args:
            roi (np.ndarray): The input image (ROI) where the collar point is to be detected.
            roi_origin (tuple): The origin of the ROI relative to the full image.
            return_image (bool): If True, returns the image with the marked collar point.

        Returns:
            tuple: A tuple containing:
                - collar_point (tuple or None): The detected collar point as (x, y) coordinates, or None if not detected.
                - image (np.ndarray or None): The input image with the collar point marked if `return_image=True`, otherwise None.
        """
        if self._cmodel is None:
            return (None, roi.copy()) if return_image else None

        # Thread-safe model inference
        with _model_lock(self._cmodel):
            results = self._cmodel.predict(roi, conf=self.confident, **self._predict_kwargs_for(self._cmodel))
        max_conf_collar, max_conf_bbox_collar = -1, None
        max_conf_zipper, max_conf_bbox_zipper = -1, None

        image = roi.copy()

        for result in results:
            boxes = result.boxes.xyxy
            scores = result.boxes.conf
            classes = result.boxes.cls if hasattr(result.boxes, "cls") else None
            class_iter = classes if classes is not None else [None] * len(boxes)

            for box, score, cls in zip(boxes, scores, class_iter):
                if score < self.confident:
                    continue

                if cls is not None and int(cls) == 0:  # Collar class
                    if score > max_conf_collar:
                        max_conf_collar = score
                        max_conf_bbox_collar = box
                elif cls is not None and int(cls) == 1:  # Zipper class
                    if score > max_conf_zipper:
                        max_conf_zipper = score
                        max_conf_bbox_zipper = box

        if max_conf_bbox_collar is not None:
            x1, y1, x2, y2 = map(int, max_conf_bbox_collar)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

        if max_conf_bbox_zipper is not None:
            x1, y1, x2, y2 = map(int, max_conf_bbox_zipper)
            cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 2)

        # Keep existing geometry behavior:
        # y from collar bottom, x from zipper center when zipper exists.
        bbox_c = max_conf_bbox_collar
        bbox_z = max_conf_bbox_zipper

        if bbox_c is not None and bbox_z is not None:
            logger.info(f"Collar bbox: {bbox_c}, Zipper bbox: {bbox_z}")
        else:
            logger.warning(f"Collar bbox: {bbox_c}, Zipper bbox: {bbox_z} (one or both not detected)")

        collar_point = None
        if bbox_c is not None:
            x1_c, y1_c, x2_c, y2_c = map(int, bbox_c)
            if bbox_z is not None:
                x1_z, y1_z, x2_z, y2_z = map(int, bbox_z)
                collar_point = (int((x1_z + x2_z) / 2), y2_c)
            else:
                collar_point = (int((x1_c + x2_c) / 2), y2_c)

        if return_image:
            marked_image = image
            if collar_point is not None:
                cv2.circle(marked_image, collar_point, 5, (0, 0, 255), -1)  # Red circle
                cv2.circle(marked_image, collar_point, 25, (0, 0, 255), 2)  # Red circle
            return collar_point, marked_image
        return collar_point

    def detect_back_collar_jacket(self, roi, return_image=False):
        """
        Detects back collar bbox and computes the back collar point in one method.

        Args:
            roi (np.ndarray): The input image (ROI) where detection is to be performed.
            return_image (bool): If True, also returns ROI image with bbox/point drawn.

        Returns:
            tuple:
                - If return_image=False: (max_conf_bbox, collar_point)
                - If return_image=True: (max_conf_bbox, collar_point, marked_image)
        """
        if self._bmodel is None:
            if return_image:
                return None, None, roi.copy()
            return None, None

        preprocessed_roi = self._preprocess_image(roi)

        # Thread-safe model inference
        with _model_lock(self._bmodel):
            results = self._bmodel.predict(preprocessed_roi, conf=self.confident, **self._predict_kwargs_for(self._bmodel))

        max_conf, max_conf_bbox = -1, None
        image = roi.copy() if isinstance(roi, np.ndarray) else np.array(roi)

        for result in results:
            boxes = result.boxes.xyxy
            scores = result.boxes.conf
            for box, score in zip(boxes, scores):
                if score > max_conf:
                    max_conf = score
                    max_conf_bbox = box

        collar_point = None
        if max_conf_bbox is not None:
            x1, y1, x2, y2 = map(int, max_conf_bbox)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            collar_point = (int((x1 + x2) / 2), int(y2))
            cv2.circle(image, collar_point, 5, (0, 0, 255), -1)
            cv2.circle(image, collar_point, 25, (0, 0, 255), 2)

        if return_image:
            return max_conf_bbox, collar_point, image
        return max_conf_bbox, collar_point
    
    def detect_back_collar_tshirt(self, roi, return_image=False, use_clahe=True):
        """
        Detects back collar bbox and computes the back collar point in one method.

        Args:
            roi (np.ndarray): The input image (ROI) where detection is to be performed.
            return_image (bool): If True, also returns ROI image with bbox/point drawn.
            use_clahe (bool): Apply CLAHE preprocessing. Default True. Pass False to skip.

        Returns:
            tuple:
                - If return_image=False: (max_conf_bbox, collar_point)
                - If return_image=True: (max_conf_bbox, collar_point, marked_image)
        """
        if self._bmodel is None:
            if return_image:
                return None, None, roi.copy()
            return None, None

        preprocessed_roi = self._preprocess_image(roi, use_clahe=use_clahe)
        results = self._bmodel.predict(preprocessed_roi, conf=self.confident, **self._predict_kwargs_for(self._bmodel))

        max_conf, max_conf_bbox = -1, None
        image = roi.copy() if isinstance(roi, np.ndarray) else np.array(roi)

        for result in results:
            boxes = result.boxes.xyxy
            scores = result.boxes.conf
            for box, score in zip(boxes, scores):
                if score > max_conf:
                    max_conf = score
                    max_conf_bbox = box

        collar_point_1 = None
        collar_point_2 = None
        collar_point_3 = None
        if max_conf_bbox is not None:
            x1, y1, x2, y2 = map(int, max_conf_bbox)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            collar_point_1 = (x1,y1)
            cv2.circle(image, collar_point_1, 5, (0, 0, 255), -1)
            cv2.circle(image, collar_point_1, 25, (0, 0, 255), 2)
            collar_point_2 = (x1,y2)
            cv2.circle(image, collar_point_2, 5, (255, 0, 0), -1)
            cv2.circle(image, collar_point_2, 25, (255, 0, 0), 2)
            collar_point_3 = ((x1 + x2) // 2, y2)
            cv2.circle(image, collar_point_3, 5, (0, 255, 0), -1)
            cv2.circle(image, collar_point_3, 25, (0, 255, 0), 2)
            collar_point_4 = (x2,y2)
            cv2.circle(image, collar_point_4, 5, (255, 255, 0), -1)
            cv2.circle(image, collar_point_4, 25, (255, 255, 0), 2)
            collar_point_5 = (x2,y1)
            cv2.circle(image, collar_point_5, 5, (255, 0, 255), -1)
            cv2.circle(image, collar_point_5, 25, (255, 0, 255), 2)

        if return_image:
            return max_conf_bbox, collar_point_1, collar_point_2, collar_point_3, collar_point_4, collar_point_5, image
        return max_conf_bbox, collar_point_1, collar_point_2, collar_point_3, collar_point_4, collar_point_5


    def detect_logo(self, roi, return_image=False):
        """
        Detects logo (e.g., Lacoste) in the given image.

        Args:
            roi (np.ndarray): The input image where detection is to be performed.
            return_image (bool): If True, returns the image with detected region marked.

        Returns:
            tuple or list:
                - If return_image=False: List of corner points [(x1,y1), (x1,y2), (x2,y2), (x2,y1)] or None
                - If return_image=True: (logo_points, marked_image)
        """
        if self._logo_model is None:
            return None

        # Preprocess image
        preprocessed_roi = self._preprocess_image(roi)

        # Thread-safe model inference
        with _model_lock(self._logo_model):
            results = self._logo_model.predict(preprocessed_roi, conf=self.confident, **self._predict_kwargs_for(self._logo_model))
        max_conf_logo, max_conf_bbox_logo = -1, None

        for result in results:
            for box, score in zip(result.boxes.xyxy, result.boxes.conf):
                if score >= self.confident and score > max_conf_logo:
                    max_conf_logo = score
                    max_conf_bbox_logo = box

        marked_image = roi.copy()
        logo_points = None
        
        if max_conf_bbox_logo is not None:
            x1, y1, x2, y2 = map(int, max_conf_bbox_logo)
            cv2.rectangle(marked_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            logo_points = [(x1, y1), (x1, y2), (x2, y2), (x2, y1)]

        if return_image:
            return logo_points, marked_image

        return logo_points


    def detect_buttons(self, roi, roi_origin=None, dp=1.2, min_dist=20, param1=50, param2=20, 
                       min_radius=5, max_radius=20):
        """
        Detects buttons using Hough Circle Transform.

        Args:
            roi (np.ndarray): The placket ROI image.
            roi_origin (tuple, optional): Origin of the ROI (x, y).
            dp, min_dist, param1, param2, min_radius, max_radius: Hough Circle parameters.

        Returns:
            list: List of ((center_x, center_y), radius) tuples.
        """
        # Preprocess image
        preprocessed_roi = self._preprocess_image(roi)
        # Convert to grayscale for HoughCircles (preprocessed_roi is BGR/RGB)
        gray_roi = cv2.cvtColor(preprocessed_roi, cv2.COLOR_BGR2GRAY) if len(preprocessed_roi.shape) == 3 else preprocessed_roi
        blurred_image = cv2.GaussianBlur(gray_roi, (9, 9), 2)
        
        circles = cv2.HoughCircles(
            blurred_image,
            cv2.HOUGH_GRADIENT,
            dp=dp,
            minDist=min_dist,
            param1=param1,
            param2=param2,
            minRadius=min_radius,
            maxRadius=max_radius
        )

        button_centers = []
        if circles is not None:
            circles = np.uint16(np.around(circles))
            for circle in circles[0, :]:
                center = (circle[0], circle[1])
                radius = circle[2]
                
                if roi_origin is not None:
                    global_center = (center[0] + roi_origin[0], center[1] + roi_origin[1])
                    button_centers.append((global_center, radius))
                else:
                    button_centers.append((center, radius))

            # Sort buttons by vertical position
            button_centers.sort(key=lambda x: x[0][1])

        return button_centers


    def detect_collar_with_buttons(self, roi, roi_origin, mask, detect_buttons=False, use_clahe=True):
        """
        Unified detection for collar, zipper, and optionally buttons.

        Args:
            roi (np.ndarray): The input image (ROI).
            detect_buttons (bool): Whether to detect buttons in the placket.
            use_clahe (bool): Apply CLAHE preprocessing. Default True. Pass False to skip.

        Returns:
            tuple: (collar_points, placket_points, button_points) if detect_buttons else (collar_points, placket_points)
        """
        # Preprocess image
        preprocessed_roi = self._preprocess_image(roi, use_clahe=use_clahe)

        # Thread-safe model inference
        with _model_lock(self._cmodel):
            results = self._cmodel.predict(preprocessed_roi, conf=self.confident, **self._predict_kwargs_for(self._cmodel))

        max_conf_placket, max_conf_bbox_placket = -1, None
        max_conf_collar, max_conf_bbox_collar = -1, None

        # Determine class ids by model names when available
        collar_cls = None
        placket_cls = None
        try:
            model_names = getattr(self._cmodel, 'names', None)
            if isinstance(model_names, (list, dict)):
                items = model_names.items() if isinstance(model_names, dict) else enumerate(model_names)
                for cid, cname in items:
                    if cname is None:
                        continue
                    name_l = str(cname).lower()
                    if 'collar' in name_l:
                        collar_cls = int(cid)
                    if 'breaker' in name_l or 'zipper' in name_l:
                        placket_cls = int(cid)
            logger.info(f"Collar class id: {collar_cls}, Placket class id: {placket_cls}")
        except Exception:
            logger.exception("Error determining class names from model.")
            pass

        # Fallback: if only one class is present in detections, treat it as collar
        for result in results:
            boxes = result.boxes.xyxy
            scores = result.boxes.conf
            classes = result.boxes.cls if hasattr(result.boxes, 'cls') else None

            # If names were not informative, infer from detections
            if classes is not None and (collar_cls is None and placket_cls is None):
                unique_classes = set(int(c) for c in classes.tolist()) if hasattr(classes, 'tolist') else set(int(c) for c in classes)
                if len(unique_classes) == 1:
                    collar_cls = list(unique_classes)[0]

            for idx, (box, score) in enumerate(zip(boxes, scores)):
                obj_class = int(classes[idx]) if classes is not None else None

                # If we know collar/placket class ids
                if obj_class is not None and collar_cls is not None and obj_class == collar_cls:
                    if score > max_conf_collar:
                        max_conf_collar = score
                        max_conf_bbox_collar = box
                    continue
                if obj_class is not None and placket_cls is not None and obj_class == placket_cls:
                    if score > max_conf_placket:
                        max_conf_placket = score
                        max_conf_bbox_placket = box
                    continue

                # Fallbacks when class ids are unknown: choose highest as collar
                if collar_cls is None and (placket_cls is None or obj_class != placket_cls):
                    if score > max_conf_collar:
                        max_conf_collar = score
                        max_conf_bbox_collar = box

        # Process placket points
        placket_points = []
        if max_conf_bbox_placket is not None:
            x1, y1, x2, y2 = max_conf_bbox_placket.tolist()
            placket_points = [(int(x1), int(y1)), (int(x2), int(y1)), 
                             (int(x2), int(y2)), (int(x1), int(y2))]
            placket_points = self._roi_to_larger(placket_points, roi_origin)

        # Process collar points
        collar_points = []
        if max_conf_bbox_collar is not None:
            x1, y1, x2, y2 = max_conf_bbox_collar.tolist()
            collar_points = [(int(x1), int(y1)), (int(x2), int(y1)),
                            (int((x1 + x2) / 2), int(y2))]
            collar_points = self._roi_to_larger(collar_points, roi_origin)
            collar_points[0] = self._mask_intercept(mask, collar_points[0])
            collar_points[1] = self._mask_intercept(mask, collar_points[1])

        # Detect buttons if requested
        button_points = []
        if detect_buttons and max_conf_bbox_placket is not None:
            x1, y1, x2, y2 = max_conf_bbox_placket.tolist()
            placket_roi = roi[int(y1):int(y2), int(x1):int(x2)]
            placket_origin = (int(x1), int(y1))
            button_points = self.detect_buttons(placket_roi, placket_origin)

        if detect_buttons:
            return collar_points, placket_points, button_points
        
        return collar_points, placket_points


    def detect_neckline(self, image, use_clahe=True):
        """Detect the neck opening and return its bounding box.

        The model is a pose model, but its keypoints are not reliable enough to
        measure from, so only the box is returned — it bounds the neck opening
        tightly, which is all the neck measurements need.

        Args:
            image (np.ndarray): Image to run on. The model has a static input
                size, so pass the frame the model was trained against (the full
                view) rather than a tight crop.
            use_clahe (bool): Apply CLAHE preprocessing. Default True.

        Returns:
            tuple: (x1, y1, x2, y2) ints in `image` coordinates, or None.
        """
        if self._neckline_model is None:
            return None

        preprocessed = self._preprocess_image(image, use_clahe=use_clahe)
        with _model_lock(self._neckline_model):
            results = self._neckline_model.predict(
                preprocessed, conf=self.confident,
                **self._predict_kwargs_for(self._neckline_model))

        max_conf, best = -1.0, None
        for result in results:
            boxes = result.boxes.xyxy
            scores = result.boxes.conf
            for box, score in zip(boxes, scores):
                if float(score) > max_conf:
                    max_conf = float(score)
                    best = box

        if best is None:
            return None
        x1, y1, x2, y2 = (int(round(float(v))) for v in best.tolist())
        if x2 <= x1 or y2 <= y1:
            return None
        return (x1, y1, x2, y2)

    # ============ ARM SEWING (Upper Garments) ============

    @staticmethod
    def _arm_retry_enabled():
        """Low-confidence retry doubles inference cost exactly when detection fails,
        and at conf 0.15 it rarely rescues anything. Off unless explicitly enabled."""
        return os.environ.get('ARM_SEW_LOW_CONF_RETRY', '').strip().lower() in ('1', 'true', 'yes', 'on')

    @staticmethod
    def _best_arm_detection(result):
        """Pick the max-confidence bbox (+ keypoints) from one image's YOLO result."""
        max_conf, max_conf_bbox = -1, None
        key_points = []
        boxes = result.boxes.xyxy
        scores = result.boxes.conf
        kpts = result.keypoints.xy if getattr(result, 'keypoints', None) is not None else None

        for box, score, kpt in zip(boxes, scores, kpts if kpts is not None else [None] * len(boxes)):
            if score > max_conf:
                max_conf = score
                max_conf_bbox = box
                key_points = kpt if kpt is not None else []
        return max_conf_bbox, key_points

    def _finish_arm_detection(self, max_conf_bbox, key_points, roi_shape, direction,
                              roi_origin, return_keypoints):
        """Shared post-processing: bbox fallback, left unflip, sort, curve fitting."""
        h, w = roi_shape[:2]
        key_points = key_points.tolist() if len(key_points) > 0 else []
        used_bbox_fallback = False

        # Some arm models output bbox only. Convert bbox corners to pseudo-keypoints.
        if len(key_points) == 0 and max_conf_bbox is not None:
            x1, y1, x2, y2 = [float(v) for v in max_conf_bbox.tolist()]

            if direction == 'left':
                # Undo horizontal flip for bbox coordinates.
                x1_u = w - x2 - 1
                x2_u = w - x1 - 1
                x1, x2 = min(x1_u, x2_u), max(x1_u, x2_u)

            key_points = [
                [x1, y1],
                [x2, y1],
                [x1, y2],
                [x2, y2],
            ]
            used_bbox_fallback = True

        if len(key_points) == 0 and max_conf_bbox is None:
            return None

        if direction == 'left' and len(key_points) > 0 and not used_bbox_fallback:
            key_points = [[w - kp[0] - 1, kp[1]] for kp in key_points]

        key_points.sort(key=lambda point: point[1])
        large_keypoints = self._roi_to_larger(key_points, roi_origin)

        # Create interpolation curve
        curve = []
        if len(large_keypoints) > 0:
            rounded_points = np.round(np.array(large_keypoints)).astype(int)
            curve = self._interpolation_curve(rounded_points.tolist())
            curve = [tuple(map(int, point)) for point in curve]

        if return_keypoints:
            return max_conf_bbox, large_keypoints, curve, key_points

        return max_conf_bbox, large_keypoints, curve

    def detect_arm_sewing(self, roi, roi_origin, direction='right', return_keypoints=False, use_clahe=True):
        """
        Detects arm sewing line using keypoint detection and Lagrange interpolation.

        Args:
            roi (np.ndarray): The input image (ROI).
            roi_origin (tuple): Origin of the ROI (x, y).
            direction (str): 'left' or 'right' for direction.
            return_keypoints (bool): If True, also returns the keypoints.
            use_clahe (bool): Apply CLAHE preprocessing. Default True. Pass False to skip.

        Returns:
            tuple: (max_conf_bbox, large_keypoints, curve) or (max_conf_bbox, large_keypoints, curve, keypoints)
        """
        if self._arm_model is None:
            return None

        if direction == 'left':
            roi = cv2.flip(roi, 1)

        # Preprocess image
        preprocessed_roi = self._preprocess_image(roi, use_clahe=use_clahe)

        # Thread-safe model inference
        with _model_lock(self._arm_model):
            results = self._arm_model.predict(preprocessed_roi, conf=self.confident, **self._predict_kwargs_for(self._arm_model))

        max_conf_bbox, key_points = self._best_arm_detection(results[0])

        # Optional retry with lower confidence when detections are weak (ARM_SEW_LOW_CONF_RETRY=1).
        if max_conf_bbox is None and len(key_points) == 0 and self._arm_retry_enabled():
            with _model_lock(self._arm_model):
                retry_results = self._arm_model.predict(preprocessed_roi, conf=0.15, **self._predict_kwargs_for(self._arm_model))
            max_conf_bbox, key_points = self._best_arm_detection(retry_results[0])

        return self._finish_arm_detection(
            max_conf_bbox, key_points, roi.shape, direction, roi_origin, return_keypoints)

    def detect_arm_sewing_pair(self, roi_left, origin_left, roi_right, origin_right,
                               return_keypoints=False, use_clahe=True):
        """
        Detect LEFT and RIGHT arm sewing in a single batched YOLO call.

        Halves framework overhead vs two sequential detect_arm_sewing calls
        (the two ROIs are letterboxed and inferred as one batch).

        Returns:
            tuple: (left_result, right_result) — each in the same format as
            detect_arm_sewing, or None for a side with no detection.
        """
        if self._arm_model is None:
            return None, None

        flipped_left = cv2.flip(roi_left, 1)
        prep_left = self._preprocess_image(flipped_left, use_clahe=use_clahe)
        prep_right = self._preprocess_image(roi_right, use_clahe=use_clahe)

        with _model_lock(self._arm_model):
            results = self._arm_model.predict([prep_left, prep_right], conf=self.confident, **self._predict_kwargs_for(self._arm_model))

        sides = [
            ('left', flipped_left, origin_left, *self._best_arm_detection(results[0])),
            ('right', roi_right, origin_right, *self._best_arm_detection(results[1])),
        ]

        # Optional batched retry for sides that found nothing (ARM_SEW_LOW_CONF_RETRY=1).
        if self._arm_retry_enabled():
            missed = [i for i, (_, _, _, bbox, kps) in enumerate(sides) if bbox is None and len(kps) == 0]
            if missed:
                preps = [prep_left, prep_right]
                with _model_lock(self._arm_model):
                    retry_results = self._arm_model.predict(
                        [preps[i] for i in missed], conf=0.15, **self._predict_kwargs_for(self._arm_model))
                for i, retry_result in zip(missed, retry_results):
                    direction, roi, origin, _, _ = sides[i]
                    sides[i] = (direction, roi, origin, *self._best_arm_detection(retry_result))

        out = []
        for direction, roi, origin, bbox, kps in sides:
            out.append(self._finish_arm_detection(bbox, kps, roi.shape, direction, origin, return_keypoints))
        return out[0], out[1]

    # ============ ARM SEWLINE FROM SEGMENTATION (tshirt_seg) ============

    def _tshirt_seg_masks(self, image):
        """Per-class binary masks from the t-shirt segmentation model.

        Runs on the full frame — the model was trained on whole garment views, and
        YOLO letterboxes to its own imgsz internally, so a crop or a downscale only
        presents it a scale it has never seen. Masks of the same class are merged.

        `retina_masks=True` is what keeps this usable: without it the masks come back
        on the 512x640 proto grid and upsampling one to a full frame quantises the
        boundary. The boundary IS the measurement here — measured on a 4024 px
        capture the traced seam moves by 6-7 px on average and up to 58 px at the
        armpit, which at ~0.3 mm/px is over a centimetre on an Across measurement.
        It costs ~480 ms per frame on CPU (753 ms against 275 ms); that is the trade.
        """
        h, w = image.shape[:2]
        with _model_lock(self._tshirt_seg_model):
            result = self._tshirt_seg_model.predict(
                image, conf=self.confident, retina_masks=True,
                **self._predict_kwargs_for(self._tshirt_seg_model))[0]

        class_masks = {}
        if result.masks is None or len(result.masks) == 0:
            return class_masks

        data = result.masks.data.cpu().numpy()                  # (N, h, w) in [0, 1]
        classes = result.boxes.cls.cpu().numpy().astype(int)
        names = result.names
        for m, c in zip(data, classes):
            name = names[int(c)]
            mask = (m > 0.5).astype(np.uint8) * 255
            if mask.shape != (h, w):
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            class_masks[name] = np.maximum(
                class_masks.get(name, np.zeros((h, w), np.uint8)), mask)
        return class_masks

    def detect_arm_seam_lines(self, image, adjacency_px=None, min_points=None,
                              smooth=5, open_px=None, min_sleeve_radius=None,
                              return_masks=False):
        """Trace both armhole sewlines off the t-shirt segmentation masks.

        The seam is the arc of the body panel's outline that borders the sleeve
        region (sleeve = full - body - collar). Every vertex is a boundary pixel, so
        unlike `detect_arm_sewing` nothing here is regressed or interpolated.

        Args:
            image (np.ndarray): Full BGR frame.
            adjacency_px (int, optional): How close a sleeve pixel must be for a body
                outline point to count as on the seam. Defaults to a fraction of the
                frame size — the reference values were tuned at ~3700 px wide and app
                frames run ~2400 px, so a fixed pixel count does not carry over.
            min_points (int, optional): Shortest arc accepted as an armhole.
            smooth (int): Moving-average window over the traced polyline.
            open_px (int, optional): Opening radius applied to the leftover region to
                sever the garment's trim from the sleeves before they are ranked.
                Also defaults off the frame size. Pass 0 to disable.
            min_sleeve_radius (float, optional): Thickness a component must reach to
                count as a sleeve. Defaults off the body panel's own size inside
                `masks_to_arm_lines`, which is the right reference when the garment
                does not fill the frame.
            return_masks (bool): Also return the per-class masks, for debug output.

        Returns:
            (left_line, right_line), or (left_line, right_line, class_masks) when
            `return_masks`. Each line is an ordered (N, 2) int array running shoulder
            tip -> armpit, image-left first, or None for a side that wasn't found.
        """
        if self._tshirt_seg_model is None:
            return (None, None, {}) if return_masks else (None, None)

        class_masks = self._tshirt_seg_masks(image)
        body = class_masks.get(TSHIRT_SEG_CLASS_BODY)
        full = class_masks.get(TSHIRT_SEG_CLASS_FULL)
        if body is None or full is None:
            return (None, None, class_masks) if return_masks else (None, None)

        span = max(image.shape[:2])
        if adjacency_px is None:
            adjacency_px = max(5, int(round(0.0025 * span)))
        if min_points is None:
            min_points = max(15, int(round(0.006 * span)))
        if open_px is None:
            open_px = max(3, int(round(0.008 * span)))

        left, right = masks_to_arm_lines(
            body_mask=body, full_mask=full,
            collar_mask=class_masks.get(TSHIRT_SEG_CLASS_COLLAR),
            adjacency_px=adjacency_px, min_points=min_points, smooth=smooth,
            open_px=open_px, min_sleeve_radius=min_sleeve_radius,
        )
        return (left, right, class_masks) if return_masks else (left, right)

    # ============ UNDERGARMENTS (Leghole, Crotch) ============

    def detect_leghole(self, roi, roi_origin, mask=None, direction='right', return_keypoints=False):
        """
        Detects leghole curve using keypoint detection and RBF interpolation.

        Args:
            roi (np.ndarray): The input image (ROI).
            roi_origin (tuple): Origin of the ROI (x, y).
            mask (np.ndarray, optional): Mask for coordinate mapping.
            direction (str): 'left' or 'right' for direction.
            return_keypoints (bool): If True, also returns the keypoints.

        Returns:
            tuple: (max_conf_bbox, large_keypoints, curve) or with keypoints.
        """
        if self._leghole_model is None:
            return None

        if direction == 'left':
            roi = cv2.flip(roi, 1)

        # Preprocess image
        preprocessed_roi = self._preprocess_image(roi)

        # Thread-safe model inference
        with _model_lock(self._leghole_model):
            results = self._leghole_model.predict(preprocessed_roi, conf=self.confident, **self._predict_kwargs_for(self._leghole_model))
        max_conf, max_conf_bbox = -1, None
        key_points = []

        for result in results:
            boxes = result.boxes.xyxy
            scores = result.boxes.conf
            kpts = result.keypoints.xy if hasattr(result, 'keypoints') else None

            for box, score, kpt in zip(boxes, scores, kpts if kpts is not None else [None] * len(boxes)):
                if score > max_conf:
                    max_conf = score
                    max_conf_bbox = box
                    key_points = kpt if kpt is not None else []

        h, w = roi.shape[:2]
        key_points = key_points.tolist() if len(key_points) > 0 else []

        if direction == 'left' and len(key_points) > 0:
            key_points = [[w - kp[0] - 1, kp[1]] for kp in key_points]

        curve = []
        large_keypoints = []
        
        if len(key_points) > 0:
            large_keypoints = self._roi_to_larger(key_points, roi_origin)
            rounded_points = np.round(np.array(large_keypoints)).astype(int)
            curve = self._interpolation_curve(rounded_points.tolist())
            curve = [tuple(map(int, point)) for point in curve]

        if return_keypoints:
            return max_conf_bbox, large_keypoints, curve, key_points
        
        return max_conf_bbox, large_keypoints, curve


    def detect_crotch(self, roi):
        """
        Detects crotch bounding box and keypoints.

        Args:
            roi (np.ndarray): The input image (ROI).

        Returns:
            tuple: (bbox, kpts) where bbox is [x1,y1,x2,y2] and kpts is [[x,y],[x,y]] or None.
        """
        if self._crotch_model is None:
            return None, None

        # Preprocess image
        preprocessed_roi = self._preprocess_image(roi)

        # Thread-safe model inference
        with _model_lock(self._crotch_model):
            results = self._crotch_model.predict(preprocessed_roi, conf=self.confident, **self._predict_kwargs_for(self._crotch_model))

        max_conf_crotch, max_conf_bbox_crotch, max_conf_kpts_crotch = -1, None, None

        for result in results:
            if result.keypoints is None or result.boxes is None:
                continue
            kpts = result.keypoints.xy if hasattr(result, 'keypoints') and result.keypoints is not None else None
            if hasattr(result, 'boxes') and result.boxes is not None:
                for i, (box, score) in enumerate(zip(result.boxes.xyxy, result.boxes.conf)):
                    if score >= self.confident and score > max_conf_crotch:
                        max_conf_crotch = score
                        max_conf_bbox_crotch = box
                        if kpts is not None and i < len(kpts):
                            max_conf_kpts_crotch = kpts[i]

        return max_conf_bbox_crotch, max_conf_kpts_crotch

    def detect_crotch_points(self, roi, roi_origin):
        """
        Detects both upper (c5) and lower (c4) crotch keypoints in full image coordinates.

        Args:
            roi (np.ndarray): The input image (ROI).
            roi_origin (tuple): (x, y) origin of the ROI in the full image.

        Returns:
            tuple: (upper_point, lower_point) or (None, None).
        """
        bbox, kpts = self.detect_crotch(roi)

        upper_point = None
        lower_point = None

        if kpts is not None and len(kpts) > 1:
            # Index 0 = Top of zipper (c5)
            # Index 1 = Bottom of zipper (c4)
            upper_point = (int(kpts[0][0] + roi_origin[0]), int(kpts[0][1] + roi_origin[1]))
            lower_point = (int(kpts[1][0] + roi_origin[0]), int(kpts[1][1] + roi_origin[1]))
        elif bbox is not None:
            # Fallback: use bounding box top/bottom center
            x1, y1, x2, y2 = map(int, bbox)
            upper_point = (int((x1 + x2) / 2) + roi_origin[0], int(y1) + roi_origin[1])
            lower_point = (int((x1 + x2) / 2) + roi_origin[0], int(y2) + roi_origin[1])

        return upper_point, lower_point
