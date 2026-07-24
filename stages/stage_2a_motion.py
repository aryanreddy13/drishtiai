import cv2
import numpy as np
from typing import Generator, List, Tuple, Optional, Any
from dataclasses import dataclass
from abc import ABC, abstractmethod
from utils.logger import StageLogger
from stages.stage_1_preprocess import PreprocessedFrame

logger = StageLogger("STAGE 2A")

@dataclass
class MotionFrame:
    """Dataclass representing the output of the motion detection stage."""
    motion_mask: np.ndarray
    motion_boxes: List[Tuple[int, int, int, int]]
    motion_score: float
    motion_percentage: float
    frame_no: int
    timestamp: float
    is_warmup: bool
    global_motion_suppressed: bool
    flow_vectors: Optional[Any] = None

class MotionDetectorStrategy(ABC):
    @abstractmethod
    def detect(self, gray_frame: np.ndarray) -> np.ndarray:
        """Returns binary motion mask given a grayscale frame."""
        pass

class MOG2Strategy(MotionDetectorStrategy):
    def __init__(self, history: int = 500, var_threshold: float = 16, detect_shadows: bool = True):
        self.mog2 = cv2.createBackgroundSubtractorMOG2(
            history=history, 
            varThreshold=var_threshold, 
            detectShadows=detect_shadows
        )
        
    def detect(self, gray_frame: np.ndarray) -> np.ndarray:
        mask = self.mog2.apply(gray_frame)
        # If shadows are detected, they appear as 127 (gray). We only want sure foreground (255).
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        return mask

class KNNStrategy(MotionDetectorStrategy):
    def __init__(self, **kwargs):
        pass
        
    def detect(self, gray_frame: np.ndarray) -> np.ndarray:
        raise NotImplementedError("KNNStrategy is currently a stub.")

class OpticalFlowStrategy(MotionDetectorStrategy):
    def __init__(self, **kwargs):
        pass
        
    def detect(self, gray_frame: np.ndarray) -> np.ndarray:
        raise NotImplementedError("OpticalFlowStrategy is currently a stub.")

def get_motion_strategy(config: dict) -> MotionDetectorStrategy:
    algo = config.get("algorithm", "mog2").lower()
    if algo == "mog2":
        mog2_cfg = config.get("mog2", {})
        return MOG2Strategy(
            history=mog2_cfg.get("history", 500),
            var_threshold=mog2_cfg.get("var_threshold", 16.0),
            detect_shadows=mog2_cfg.get("detect_shadows", True)
        )
    elif algo == "knn":
        return KNNStrategy()
    elif algo == "optical_flow":
        return OpticalFlowStrategy()
    else:
        logger.error(f"Unknown motion detection algorithm: {algo}. Defaulting to MOG2.")
        return MOG2Strategy()

def motion_detection_stage(
    preprocessed_stream: Generator[PreprocessedFrame, None, None],
    config_dict: dict,
    debug_cfg: dict = None
) -> Generator[MotionFrame, None, None]:
    """
    Applies motion detection to a stream of preprocessed frames using a strategy pattern.
    
    Args:
        preprocessed_stream: Generator yielding PreprocessedFrame from Stage 1.
        config_dict: The 'motion_detection' configuration block.
        
    Yields:
        MotionFrame object.
    """
    strategy = get_motion_strategy(config_dict)
    
    morph_cfg = config_dict.get("morphology", {})
    kernel_size = morph_cfg.get("kernel_size", 5)
    iterations = morph_cfg.get("iterations", 2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    
    min_motion_area = config_dict.get("min_motion_area", 500)
    warmup_frames = config_dict.get("warmup_frames", 30)
    
    gm_cfg = config_dict.get("global_motion_suppression", {})
    gm_enabled = gm_cfg.get("enabled", True)
    gm_threshold_percentage = gm_cfg.get("threshold_percentage", 70)
    
    optical_flow_enabled = config_dict.get("optical_flow", {}).get("enabled", False)
    
    logger.info(f"Started motion detection (Algorithm: {config_dict.get('algorithm', 'mog2')}, Warmup: {warmup_frames})")

    frames_processed = 0

    try:
        for frame_data in preprocessed_stream:
            # Handle corrupted upstream frame gracefully
            if frame_data is None or frame_data.gray_frame is None or frame_data.gray_frame.size == 0:
                logger.error(f"Corrupted frame from upstream at frame {frame_data.frame_no if frame_data else 'unknown'}. Skipping.")
                continue
                
            if frames_processed == 3:
                logger.info(f"DEBUG: Frame {frame_data.frame_no} gray_frame mean = {np.mean(frame_data.gray_frame)}")
                
            # 1. Background subtraction
            raw_mask = strategy.detect(frame_data.gray_frame)
            if frames_processed == 3:
                logger.info(f"DEBUG: raw_mask unique values = {np.unique(raw_mask)}")
            
            # 2. Morphological cleanup
            mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel, iterations=iterations)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=iterations)
            
            # 3. Contour extraction
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # 4. Filter and Bounding boxes
            motion_boxes = []
            for cnt in contours:
                if cv2.contourArea(cnt) >= min_motion_area:
                    x, y, w, h = cv2.boundingRect(cnt)
                    motion_boxes.append((x, y, w, h))
                    
            # 5. Compute scores
            motion_score = float(np.sum(mask > 0)) # Pixel count of motion
            total_pixels = mask.size
            motion_percentage = (motion_score / total_pixels) * 100.0 if total_pixels > 0 else 0.0
            
            # 6. Global motion suppression and warmup
            is_warmup = frames_processed < warmup_frames
            
            global_motion_suppressed = False
            if gm_enabled and motion_percentage > gm_threshold_percentage:
                global_motion_suppressed = True
                
            # 7. Flow vectors (stub)
            flow_vectors = None
            if optical_flow_enabled:
                pass # TODO: Implement flow extraction if optical_flow is enabled

            if debug_cfg and debug_cfg.get('enabled', False):
                from utils.visualizer import visualize_stage_2a
                visualize_stage_2a(
                    debug_cfg,
                    frame_data.gray_frame,
                    raw_mask,
                    mask,
                    frame_data.color_frame,
                    motion_boxes,
                    frame_data.frame_no,
                    motion_percentage,
                    is_warmup,
                    global_motion_suppressed
                )

            output = MotionFrame(
                motion_mask=mask,
                motion_boxes=motion_boxes,
                motion_score=motion_score,
                motion_percentage=motion_percentage,
                frame_no=frame_data.frame_no,
                timestamp=frame_data.timestamp,
                is_warmup=is_warmup,
                global_motion_suppressed=global_motion_suppressed,
                flow_vectors=flow_vectors
            )
            
            logger.info(f"Processed frame {frame_data.frame_no} (Motion: {motion_percentage:.1f}%, Warmup: {is_warmup}, Suppressed: {global_motion_suppressed})")
            frames_processed += 1
            yield output
            
    except GeneratorExit:
        logger.info("Generator closed early by the caller.")
    except Exception as e:
        logger.error(f"Exception during motion detection: {str(e)}")
    finally:
        logger.info("Motion detection completed.")
        logger.info(f"Total frames processed: {frames_processed}")
