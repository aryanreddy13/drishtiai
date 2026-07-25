import os
import cv2
import json
import sqlite3
import numpy as np
import itertools
from typing import Generator, List
from dataclasses import asdict
from utils.logger import StageLogger
from stages.stage_2a_motion import MotionFrame
from stages.stage_4_event import EventRecord

logger = StageLogger("STAGE 5")

class EventDatabase:
    def __init__(self, db_path: str):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.create_table()
        
    def create_table(self):
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS events (
                event_id TEXT PRIMARY KEY,
                track_id INTEGER,
                zone_id INTEGER,
                class_name TEXT,
                start_frame INTEGER,
                end_frame INTEGER,
                start_timestamp REAL,
                end_timestamp REAL,
                duration_seconds REAL,
                avg_motion_score REAL,
                max_confidence REAL,
                clip_path TEXT
            )
        """)
        self.conn.commit()
        
    def insert_events(self, events: List[EventRecord]):
        if not events:
            return
            
        cur = self.conn.cursor()
        for ev in events:
            cur.execute("""
                INSERT OR REPLACE INTO events 
                (event_id, track_id, zone_id, class_name, start_frame, end_frame, 
                 start_timestamp, end_timestamp, duration_seconds, avg_motion_score, 
                 max_confidence, clip_path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                ev.event_id, ev.track_id, ev.zone_id, ev.class_name,
                ev.start_frame, ev.end_frame, ev.start_timestamp, ev.end_timestamp,
                ev.duration_seconds, ev.avg_motion_score, ev.max_confidence, ev.clip_path
            ))
        self.conn.commit()
        
    def query_events(self, zone_id=None, class_name=None, start_after=None, start_before=None):
        query = "SELECT * FROM events WHERE 1=1"
        params = []
        if zone_id is not None:
            query += " AND zone_id = ?"
            params.append(zone_id)
        if class_name is not None:
            query += " AND class_name = ?"
            params.append(class_name)
        if start_after is not None:
            query += " AND start_timestamp >= ?"
            params.append(start_after)
        if start_before is not None:
            query += " AND start_timestamp <= ?"
            params.append(start_before)
            
        cur = self.conn.cursor()
        cur.execute(query, params)
        columns = [description[0] for description in cur.description]
        return [dict(zip(columns, row)) for row in cur.fetchall()]

def get_events(db_path: str, zone_id=None, class_name=None, start_after=None, start_before=None):
    db = EventDatabase(db_path)
    return db.query_events(zone_id, class_name, start_after, start_before)


def output_stage(
    motion_stream: Generator[MotionFrame, None, None],
    event_stream: Generator[List[EventRecord], None, None],
    config_dict: dict
):
    logger.info("Started Output Generation Stage (Stage 5)")
    
    heatmap_cfg = config_dict.get('heatmap', {})
    alpha = heatmap_cfg.get('alpha', 0.02)
    heatmap_out = heatmap_cfg.get('output_path', 'outputs/heatmap.png')
    colormap_str = heatmap_cfg.get('colormap', 'COLORMAP_JET')
    colormap = getattr(cv2, colormap_str, cv2.COLORMAP_JET)
    
    output_cfg = config_dict.get('output', {})
    json_path = output_cfg.get('timeline_json_path', 'outputs/timeline.json')
    db_path = output_cfg.get('sqlite_db_path', 'outputs/events.db')
    
    db = EventDatabase(db_path)
    accumulator = None
    all_events = []
    
    frames_processed = 0
    
    try:
        # Use zip_longest because event_stream might yield one extra time at the very end
        for m_frame, events in itertools.zip_longest(motion_stream, event_stream, fillvalue=None):
            if events:
                all_events.extend(events)
                db.insert_events(events)
                
            if m_frame is not None:
                mask = m_frame.motion_mask
                if mask is not None:
                    # Accumulate
                    if accumulator is None:
                        accumulator = np.zeros(mask.shape, dtype=np.float32)
                    
                    cv2.accumulateWeighted(mask, accumulator, alpha)
                frames_processed += 1
                
        # Finalize Heatmap
        var = 0.0
        if accumulator is not None:
            os.makedirs(os.path.dirname(heatmap_out), exist_ok=True)
            # Normalize to 0-255
            norm_acc = cv2.normalize(accumulator, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            heatmap_img = cv2.applyColorMap(norm_acc, colormap)
            cv2.imwrite(heatmap_out, heatmap_img)
            
            # Compute variance for sanity check
            var = np.var(norm_acc)
            logger.info(f"Saved heatmap to {heatmap_out} (Variance: {var:.2f})")
            
        # Finalize JSON
        os.makedirs(os.path.dirname(json_path), exist_ok=True)
        with open(json_path, 'w') as f:
            json.dump([asdict(e) for e in all_events], f, indent=2)
            
        logger.info(f"Saved timeline to {json_path} (Total Events: {len(all_events)})")
        
        return var, all_events
        
    except Exception as e:
        logger.error(f"Exception in Output Stage: {e}")
        raise
    finally:
        logger.info("Output Generation completed.")
