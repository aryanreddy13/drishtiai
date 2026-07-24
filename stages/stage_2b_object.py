import os
from typing import Generator, List, Tuple, Optional, Any
from dataclasses import dataclass
from utils.logger import StageLogger
from stages.stage_1_preprocess import PreprocessedFrame

logger = StageLogger("STAGE 2B")

@dataclass
class Detection:
    """Dataclass representing a single object detection."""
    class_name: str
    class_id: int
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    confidence: float

@dataclass
class ObjectDetectionFrame:
    """Dataclass representing the output of the object detection stage."""
    detections: List[Detection]
    frame_no: int
    timestamp: float
    model_version: str
    color_frame: Optional[Any] = None

def object_detection_stage(
    preprocessed_stream: Generator[PreprocessedFrame, None, None],
    config_dict: dict,
    debug_cfg: dict = None
) -> Generator[ObjectDetectionFrame, None, None]:
    """
    Applies object detection to a stream of preprocessed frames using SAHI + YOLO.
    
    Args:
        preprocessed_stream: Generator yielding PreprocessedFrame from Stage 1.
        config_dict: The 'object_detection' configuration block.
        
    Yields:
        ObjectDetectionFrame object.
    """
    import torch
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction
    
    model_path = config_dict.get("model_path", "models/yolov8n.pt")
    device = config_dict.get("device", "cpu")
    conf_thresh = config_dict.get("confidence_threshold", 0.3)
    classes_of_interest = config_dict.get("classes_of_interest", None)
    
    sahi_cfg = config_dict.get("sahi", {})
    sahi_enabled = sahi_cfg.get("enabled", True)
    slice_height = sahi_cfg.get("slice_height", 512)
    slice_width = sahi_cfg.get("slice_width", 512)
    overlap_height_ratio = sahi_cfg.get("overlap_height_ratio", 0.2)
    overlap_width_ratio = sahi_cfg.get("overlap_width_ratio", 0.2)
    postprocess_type = sahi_cfg.get("postprocess_type", "NMS")
    postprocess_match_metric = sahi_cfg.get("postprocess_match_metric", "IOU")
    postprocess_match_threshold = sahi_cfg.get("postprocess_match_threshold", 0.5)
    
    if not os.path.exists(model_path):
        logger.error(f"Model file missing: {model_path}")
        raise FileNotFoundError(f"Model file missing: {model_path}")
        
    # GPU check
    if device.lower() == "cuda" and not torch.cuda.is_available():
        logger.error("GPU requested (device: cuda) but CUDA is not available. Failing fast.")
        raise RuntimeError("CUDA not available.")
        
    try:
        detection_model = AutoDetectionModel.from_pretrained(
            model_type="yolov8",
            model_path=model_path,
            confidence_threshold=conf_thresh,
            device=device
        )
    except Exception as e:
        logger.error(f"Failed to load model from {model_path}: {e}")
        raise
        
    logger.info(f"Started object detection (Model: {model_path}, Device: {device}, SAHI: {sahi_enabled})")
    
    # NOTE: SAHI slicing is expensive per-frame. Since this stage runs independently 
    # to Stage 2A, batch-inference or frame-sampling could be a future optimization.
    
    # NOTE: Base COCO model has no "chit/paper" class, only proxies like phone/book/person 
    # are detectable until a fine-tuned model is swapped in.
    
    frames_processed = 0
    
    try:
        for frame_data in preprocessed_stream:
            if frame_data is None or frame_data.color_frame is None or frame_data.color_frame.size == 0:
                logger.error(f"Corrupted frame from upstream at frame {frame_data.frame_no if frame_data else 'unknown'}. Skipping.")
                continue
                
            color_frame = frame_data.color_frame
            
            if sahi_enabled:
                result = get_sliced_prediction(
                    color_frame,
                    detection_model,
                    slice_height=slice_height,
                    slice_width=slice_width,
                    overlap_height_ratio=overlap_height_ratio,
                    overlap_width_ratio=overlap_width_ratio,
                    postprocess_type=postprocess_type,
                    postprocess_match_metric=postprocess_match_metric,
                    postprocess_match_threshold=postprocess_match_threshold
                )
            else:
                # Direct prediction if SAHI is disabled
                result = get_sliced_prediction(
                    color_frame,
                    detection_model,
                    slice_height=color_frame.shape[0],
                    slice_width=color_frame.shape[1],
                    overlap_height_ratio=0,
                    overlap_width_ratio=0,
                    postprocess_type=postprocess_type
                )
                
            object_prediction_list = result.object_prediction_list
            
            detections = []
            low_conf_count = 0
            
            for obj in object_prediction_list:
                score = obj.score.value
                cls_id = obj.category.id
                cls_name = obj.category.name
                
                # Filter by classes of interest (supports both ID and name)
                if classes_of_interest is not None and cls_id not in classes_of_interest and cls_name not in classes_of_interest:
                    continue
                    
                # SAHI already filters by confidence_threshold during load/predict, 
                # but we double check here if needed.
                if score < conf_thresh:
                    low_conf_count += 1
                    continue
                    
                bbox = obj.bbox.to_xywh() # [x, y, w, h]
                x, y, w, h = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                
                detections.append(Detection(
                    class_name=cls_name,
                    class_id=cls_id,
                    bbox=(x, y, w, h),
                    confidence=score
                ))
                
            if low_conf_count > 0:
                logger.debug(f"Filtered {low_conf_count} low-confidence detections at frame {frame_data.frame_no}")
                
            if debug_cfg and debug_cfg.get('enabled', False):
                from utils.visualizer import visualize_stage_2b
                visualize_stage_2b(debug_cfg, color_frame, detections, frame_data.frame_no, frame_data.timestamp)
                
            output = ObjectDetectionFrame(
                detections=detections,
                frame_no=frame_data.frame_no,
                timestamp=frame_data.timestamp,
                model_version=model_path,
                color_frame=color_frame
            )
            
            logger.info(f"Processed frame {frame_data.frame_no} (Detections: {len(detections)})")
            frames_processed += 1
            yield output
            
    except GeneratorExit:
        logger.info("Generator closed early by the caller.")
    except Exception as e:
        logger.error(f"Exception during object detection: {str(e)}")
    finally:
        logger.info("Object detection completed.")
        logger.info(f"Total frames processed: {frames_processed}")
