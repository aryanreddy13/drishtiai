import cv2
import numpy as np
import supervision as sv
from typing import Generator, List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, asdict
from utils.logger import StageLogger
from stages.stage_2a_motion import MotionFrame
from stages.stage_2b_object import ObjectDetectionFrame

logger = StageLogger("STAGE 3")

@dataclass
class TrackingFrame:
    records: List[dict]
    frame_no: int
    timestamp: float
    color_frame: Optional[np.ndarray] = None # For debug visualization
    
def tracking_stage(
    motion_stream: Generator[MotionFrame, None, None],
    detection_stream: Generator[ObjectDetectionFrame, None, None],
    config_dict: dict,
    debug_cfg: dict = None
) -> Generator[TrackingFrame, None, None]:
    """
    Applies tracking and zone assignment using supervision library.
    Combines MotionFrame and ObjectDetectionFrame.
    """
    
    tracking_cfg = config_dict.get('tracking', {})
    max_age = tracking_cfg.get('max_age', 15)
    
    zones_cfg = config_dict.get('zones', [])
    zones = {}
    for z in zones_cfg:
        poly = np.array(z['polygon'], dtype=np.int32)
        zones[z.get('id', z.get('name'))] = {
            'sv_zone': sv.PolygonZone(polygon=poly),
            'name': z.get('name'),
            'polygon': z['polygon']
        }
    
    # Initialize supervision ByteTrack
    tracker = sv.ByteTrack(track_activation_threshold=0.25, lost_track_buffer=max_age)
    
    logger.info(f"Started tracking stage (Max Age: {max_age}, Zones: {len(zones)})")
    
    frames_processed = 0
    tracks_found_total = set()
    
    try:
        for m_frame, od_frame in zip(motion_stream, detection_stream):
            # Assert sync
            if m_frame.frame_no != od_frame.frame_no:
                logger.error(f"Stream out of sync: Motion frame {m_frame.frame_no} != Detection frame {od_frame.frame_no}")
                continue
                
            color_frame = od_frame.color_frame
            detections = od_frame.detections
            
            # Convert detections to sv.Detections
            if len(detections) == 0:
                sv_dets = sv.Detections.empty()
            else:
                xyxy = []
                conf = []
                class_id = []
                class_name = []
                for d in detections:
                    x, y, w, h = d.bbox
                    xyxy.append([x, y, x+w, y+h])
                    conf.append(d.confidence)
                    class_id.append(d.class_id)
                    class_name.append(d.class_name)
                    
                sv_dets = sv.Detections(
                    xyxy=np.array(xyxy),
                    confidence=np.array(conf),
                    class_id=np.array(class_id)
                )
                # Store class name in data
                sv_dets.data['class_name'] = np.array(class_name)
                
            # Track
            tracked_dets = tracker.update_with_detections(sv_dets)
            
            records = []
            
            if len(tracked_dets) > 0:
                # Calculate zones
                zone_ids = [None] * len(tracked_dets)
                for zid, zinfo in zones.items():
                    sv_zone = zinfo['sv_zone']
                    in_zone = sv_zone.trigger(detections=tracked_dets)
                    for i, is_in in enumerate(in_zone):
                        if is_in:
                            zone_ids[i] = zid
                            
                for i in range(len(tracked_dets)):
                    tracker_id = tracked_dets.tracker_id[i]
                    x1, y1, x2, y2 = tracked_dets.xyxy[i]
                    bbox = (int(x1), int(y1), int(x2-x1), int(y2-y1))
                    
                    # Extract class name if available, else fallback
                    if 'class_name' in tracked_dets.data and len(tracked_dets.data['class_name']) > i:
                        cls_name = tracked_dets.data['class_name'][i]
                    else:
                        cls_name = "object"
                        
                    tracks_found_total.add(tracker_id)
                    
                    # Cross-reference motion score from Stage 2A mask
                    mask = m_frame.motion_mask
                    # Ensure within bounds
                    h_img, w_img = mask.shape
                    y1_c, y2_c = max(0, int(y1)), min(h_img, int(y2))
                    x1_c, x2_c = max(0, int(x1)), min(w_img, int(x2))
                    roi = mask[y1_c:y2_c, x1_c:x2_c]
                    
                    motion_score = 0.0
                    if roi.size > 0:
                        motion_score = float(np.count_nonzero(roi)) / roi.size
                        
                    record = {
                        "track_id": int(tracker_id),
                        "zone_id": zone_ids[i],
                        "class": cls_name,
                        "motion_score": round(motion_score, 4),
                        "frame_no": od_frame.frame_no,
                        "timestamp": od_frame.timestamp,
                        "confidence": float(tracked_dets.confidence[i]) if tracked_dets.confidence is not None else 0.0,
                        "bbox": bbox
                    }
                    records.append(record)
            
            if debug_cfg and debug_cfg.get('enabled', False) and color_frame is not None:
                from utils.visualizer import visualize_stage_3
                visualize_stage_3(debug_cfg, color_frame, records, list(zones.values()), od_frame.frame_no, od_frame.timestamp)
                
            output = TrackingFrame(
                records=records,
                frame_no=od_frame.frame_no,
                timestamp=od_frame.timestamp,
                color_frame=color_frame
            )
            
            logger.info(f"Processed frame {od_frame.frame_no} (Active Tracks: {len(records)})")
            frames_processed += 1
            yield output
            
    except GeneratorExit:
        logger.info("Generator closed early by the caller.")
    except Exception as e:
        logger.error(f"Exception during tracking: {str(e)}")
        raise
    finally:
        logger.info("Tracking completed.")
        logger.info(f"Total frames processed: {frames_processed}")
        logger.info(f"Total unique tracks: {len(tracks_found_total)}")
