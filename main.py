import argparse
import yaml
import sys
import os
import itertools
from utils.logger import StageLogger
from stages.stage_0_ingestion import video_ingestion_stage
from stages.stage_1_preprocess import preprocess_stage
from stages.stage_2a_motion import motion_detection_stage
from stages.stage_2b_object import object_detection_stage
from stages.stage_3_tracking import tracking_stage
from stages.stage_4_event import event_segmentation_stage
from stages.stage_5_output import output_stage

logger = StageLogger("MAIN")

def validate_config(config: dict):
    """Fails fast if required config keys are missing."""
    try:
        # sampling.target_fps
        assert 'sampling' in config['video'] and 'target_fps' in config['video']['sampling'], "Missing video.sampling.target_fps"
        
        # classes_of_interest
        assert 'classes_of_interest' in config['object_detection'], "Missing object_detection.classes_of_interest"
        
        # event_segmentation
        ev = config.get('event_segmentation')
        assert ev is not None, "Missing event_segmentation section"
        for key in ['start_threshold', 'start_n_frames', 'end_threshold', 'end_m_frames']:
            assert key in ev, f"Missing event_segmentation.{key}"
            
        # heatmap
        hm = config.get('heatmap')
        assert hm is not None, "Missing heatmap section"
        for key in ['colormap', 'alpha', 'output_path']:
            assert key in hm, f"Missing heatmap.{key}"
            
        # output
        out = config.get('output')
        assert out is not None, "Missing output section"
        for key in ['timeline_json_path', 'sqlite_db_path']:
            assert key in out, f"Missing output.{key}"
            
    except AssertionError as e:
        logger.error(f"Config Validation Failed: {e}")
        sys.exit(1)

def progress_wrapper(stream):
    """Wraps a stream to print periodic progress."""
    for idx, item in enumerate(stream):
        if idx > 0 and idx % 20 == 0:
            logger.info(f"Pipeline running... Processed {idx} sampled frames")
        yield item

def run_pipeline(config_path: str, input_video: str, debug_override: bool):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    if input_video:
        config['video']['input_path'] = input_video
        
    if debug_override:
        if 'debug' not in config:
            config['debug'] = {}
        config['debug']['enabled'] = True
        
    validate_config(config)
    
    video_path = config['video']['input_path']
    if not os.path.exists(video_path):
        logger.error(f"Input video not found: {video_path}")
        sys.exit(1)
        
    logger.info(f"Starting pipeline for video: {video_path}")
    
    try:
        # Configuration extractions
        skip = config['video']['skip_initial_frames']
        sample_rate = config['video']['frame_sample_rate']
        max_corrupt = config['video']['max_consecutive_corrupt_frames']
        target_fps = config['video']['sampling']['target_fps']
        
        resize_w = config['preprocessing']['resize_width']
        resize_h = config['preprocessing']['resize_height']
        clip_limit = config['preprocessing']['clahe_clip_limit']
        grid = tuple(config['preprocessing']['clahe_tile_grid_size'])
        brightness_thresh = config['preprocessing']['brightness_jump_threshold']
        enable_stab = config['preprocessing']['enable_stabilization']
        
        # Wiring
        stream_0 = video_ingestion_stage(video_path, skip, sample_rate, max_corrupt, target_fps, config.get('debug'))
        stream_1 = preprocess_stage(
            stream_0, (resize_w, resize_h), clip_limit, grid, brightness_thresh, enable_stab, config.get('debug')
        )
        
        stream_1a, stream_1b = itertools.tee(stream_1, 2)
        stream_2a = motion_detection_stage(stream_1a, config['motion_detection'], config.get('debug'))
        
        stream_2a_track, stream_2a_heat = itertools.tee(stream_2a, 2)
        stream_2b = object_detection_stage(stream_1b, config['object_detection'], config.get('debug'))
        
        stream_3 = tracking_stage(stream_2a_track, stream_2b, config, config.get('debug'))
        
        stream_4 = event_segmentation_stage(stream_3, video_path, config['event_segmentation'], config.get('debug'))
        stream_4_prog = progress_wrapper(stream_4)
        
        # Execution (driven by output_stage)
        var, events = output_stage(stream_2a_heat, stream_4_prog, config)
        
        # Summary Report
        logger.info("\n=======================================================")
        logger.info("FINAL PIPELINE SUMMARY REPORT")
        logger.info("=======================================================")
        logger.info(f"Total Unique Tracks Detected: {len(set(ev.track_id for ev in events))}")
        logger.info(f"Total Events Segmented: {len(events)}")
        
        for i, ev in enumerate(events, 1):
            logger.info(f"  [Event {i}] ID: {ev.event_id} | Track: {ev.track_id} | Zone: {ev.zone_id} | "
                        f"Class: '{ev.class_name}' | Time: {ev.start_timestamp:.2f}s -> {ev.end_timestamp:.2f}s | "
                        f"Clip: {ev.clip_path}")
            
        logger.info(f"\nHeatmap Output: {config['heatmap']['output_path']} (Variance: {var:.2f})")
        logger.info(f"Timeline JSON: {config['output']['timeline_json_path']}")
        logger.info(f"SQLite DB: {config['output']['sqlite_db_path']}")
        logger.info("=======================================================\n")
        
    except Exception as e:
        logger.error(f"Pipeline failed with exception: {e}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Exam Cheating Detection Pipeline")
    parser.add_argument("--input", type=str, help="Path to input video file (overrides config)")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to configuration YAML")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode (overrides config)")
    
    args = parser.parse_args()
    run_pipeline(args.config, args.input, args.debug)

if __name__ == "__main__":
    main()
