import os
import subprocess
import uuid
from typing import Generator, List, Dict, Optional, Any
from dataclasses import dataclass
from utils.logger import StageLogger
from stages.stage_3_tracking import TrackingFrame

logger = StageLogger("STAGE 4")

@dataclass
class EventRecord:
    event_id: str
    track_id: int
    zone_id: Optional[int]
    class_name: str
    start_frame: int
    end_frame: int
    start_timestamp: float
    end_timestamp: float
    duration_seconds: float
    avg_motion_score: float
    max_confidence: float
    clip_path: str

class EventStateMachine:
    def __init__(self, track_id: int, zone_id: Optional[int], class_name: str, config: dict):
        self.track_id = track_id
        self.zone_id = zone_id
        self.class_name = class_name
        self.config = config
        
        self.start_threshold = config.get('start_threshold', 0.05)
        self.start_n_frames = config.get('start_n_frames', 2)
        self.end_threshold = config.get('end_threshold', 0.05)
        self.end_m_frames = config.get('end_m_frames', 5)
        
        self.state = "idle"  # "idle" or "event_active"
        self.consecutive_above = 0
        self.consecutive_below = 0
        
        # Accumulators for current event
        self.start_frame = None
        self.start_timestamp = None
        self.last_frame = None
        self.last_timestamp = None
        self.motion_scores = []
        self.max_confidence = 0.0
        
    def update(self, frame_no: int, timestamp: float, motion_score: float, confidence: float) -> Optional[EventRecord]:
        self.last_frame = frame_no
        self.last_timestamp = timestamp
        
        if self.state == "idle":
            if motion_score >= self.start_threshold:
                self.consecutive_above += 1
                if self.consecutive_above >= self.start_n_frames:
                    # Transition to active
                    self.state = "event_active"
                    self.start_frame = frame_no
                    self.start_timestamp = timestamp
                    self.motion_scores = [motion_score]
                    self.max_confidence = confidence
                    self.consecutive_below = 0
            else:
                self.consecutive_above = 0
                
        elif self.state == "event_active":
            self.motion_scores.append(motion_score)
            self.max_confidence = max(self.max_confidence, confidence)
            
            if motion_score < self.end_threshold:
                self.consecutive_below += 1
                if self.consecutive_below >= self.end_m_frames:
                    # Transition to idle and finalize event
                    return self.finalize_event()
            else:
                self.consecutive_below = 0
                
        return None
        
    def finalize_event(self) -> Optional[EventRecord]:
        if self.state == "event_active" and len(self.motion_scores) > 0:
            avg_motion = sum(self.motion_scores) / len(self.motion_scores)
            duration = self.last_timestamp - self.start_timestamp
            
            event = EventRecord(
                event_id=str(uuid.uuid4())[:8],
                track_id=self.track_id,
                zone_id=self.zone_id,
                class_name=self.class_name,
                start_frame=self.start_frame,
                end_frame=self.last_frame,
                start_timestamp=self.start_timestamp,
                end_timestamp=self.last_timestamp,
                duration_seconds=duration,
                avg_motion_score=avg_motion,
                max_confidence=self.max_confidence,
                clip_path=""
            )
            
            # Reset state
            self.state = "idle"
            self.consecutive_above = 0
            self.consecutive_below = 0
            self.start_frame = None
            self.start_timestamp = None
            self.motion_scores = []
            
            return event
        return None

def cut_clip(source_video: str, start_time: float, end_time: float, event_id: str) -> str:
    """Uses FFmpeg to extract a video clip without re-encoding."""
    os.makedirs("outputs/events", exist_ok=True)
    out_path = f"outputs/events/event_{event_id}.mp4"
    
    # NOTE: -c copy cuts at keyframes, so the cut might be off by up to 1 keyframe interval.
    # If frame-accurate cuts are required, change to -c:v libx264.
    cmd = [
        "ffmpeg", "-y", "-v", "warning",
        "-ss", str(start_time),
        "-to", str(end_time),
        "-i", source_video,
        "-c", "copy",
        out_path
    ]
    try:
        subprocess.run(cmd, check=True)
        return out_path
    except subprocess.CalledProcessError as e:
        logger.error(f"FFmpeg failed for event {event_id}: {e}")
        return ""

def event_segmentation_stage(
    tracking_stream: Generator[TrackingFrame, None, None],
    source_video: str,
    config_dict: dict,
    debug_cfg: dict = None
) -> Generator[List[EventRecord], None, None]:
    
    logger.info("Started Event Segmentation")
    
    state_machines: Dict[str, EventStateMachine] = {}
    
    frames_processed = 0
    total_events = 0
    
    try:
        for t_frame in tracking_stream:
            frames_processed += 1
            finished_events = []
            
            active_keys = set()
            
            for r in t_frame.records:
                tid = r['track_id']
                zid = r['zone_id']
                cname = r['class']
                m_score = r['motion_score']
                conf = r['confidence']
                
                # Unique key per track_id + zone_id combination
                key = f"{tid}_{zid}"
                active_keys.add(key)
                
                if key not in state_machines:
                    state_machines[key] = EventStateMachine(tid, zid, cname, config_dict)
                    
                sm = state_machines[key]
                event = sm.update(t_frame.frame_no, t_frame.timestamp, m_score, conf)
                
                if event:
                    event.clip_path = cut_clip(source_video, event.start_timestamp, event.end_timestamp, event.event_id)
                    finished_events.append(event)
                    total_events += 1
                    
            # Yield finished events for this frame
            yield finished_events
            
        # Stream ended, finalize any active events
        final_events = []
        for key, sm in state_machines.items():
            event = sm.finalize_event()
            if event:
                event.clip_path = cut_clip(source_video, event.start_timestamp, event.end_timestamp, event.event_id)
                final_events.append(event)
                total_events += 1
        
        if len(final_events) > 0:
            yield final_events
            
    except GeneratorExit:
        logger.info("Generator closed early by the caller.")
    except Exception as e:
        logger.error(f"Exception during event segmentation: {e}")
    finally:
        logger.info("Event segmentation completed.")
        logger.info(f"Total frames processed: {frames_processed}")
        logger.info(f"Total events generated: {total_events}")
