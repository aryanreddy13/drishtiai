import yaml
import numpy as np
import cv2
from stages.stage_0_ingestion import video_ingestion_stage
from stages.stage_1_preprocess import preprocess_stage
from stages.stage_2a_motion import motion_detection_stage, MotionFrame

def test_stage_2a():
    print("--- Starting Stage 2A Test ---")
    with open('config/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
        
    # We will lower the warmup frames for testing to see is_warmup=False
    config['motion_detection']['warmup_frames'] = 2
    
    video_path = config['video']['input_path']
    skip = config['video']['skip_initial_frames']
    sample_rate = config['video']['frame_sample_rate']
    max_corrupt = config['video']['max_consecutive_corrupt_frames']
    
    resize_w = config['preprocessing']['resize_width']
    resize_h = config['preprocessing']['resize_height']
    clip_limit = config['preprocessing']['clahe_clip_limit']
    grid = tuple(config['preprocessing']['clahe_tile_grid_size'])
    brightness_thresh = config['preprocessing']['brightness_jump_threshold']
    enable_stab = config['preprocessing']['enable_stabilization']
    
    # 1. Setup Generators
    stream_0 = video_ingestion_stage(video_path, skip, sample_rate, max_corrupt)
    stream_1 = preprocess_stage(
        stream_0, 
        (resize_w, resize_h), 
        clip_limit, 
        grid, 
        brightness_thresh,
        enable_stab,
        config.get('debug')
    )
    
    # We'll intercept the stream to inject a "global flash" to test suppression
    def stream_1_interceptor():
        count = 0
        for frame in stream_1:
            count += 1
            if count == 50:
                # Inject a huge white block to simulate flash/global motion
                h, w = frame.gray_frame.shape
                cv2.rectangle(frame.gray_frame, (0, 0), (w, int(h * 0.8)), 255, -1)
            yield frame
            
    stream_2a = motion_detection_stage(stream_1_interceptor(), config['motion_detection'], config.get('debug'))
    
    count = 0
    try:
        for m_frame in stream_2a:
            count += 1
            
            # Verify Schema
            assert isinstance(m_frame, MotionFrame), "Not a MotionFrame"
            assert isinstance(m_frame.motion_mask, np.ndarray), "Mask not an ndarray"
            assert isinstance(m_frame.motion_boxes, list), "Boxes not a list"
            assert m_frame.motion_mask.shape == (resize_h, resize_w), f"Mask shape mismatch: {m_frame.motion_mask.shape}"
            
            # Verify validity
            assert m_frame.motion_score >= 0, "Motion score negative"
            assert 0.0 <= m_frame.motion_percentage <= 100.0, "Motion percentage out of bounds"
            
            # Verify warmup logic
            if count <= 2:
                assert m_frame.is_warmup is True, f"Frame {count} should be warmup"
            else:
                assert m_frame.is_warmup is False, f"Frame {count} should NOT be warmup"
                
            # Verify global suppression logic on injected frame
            if count == 50:
                print(f"DEBUG: Frame 50 motion_percentage = {m_frame.motion_percentage}%")
                print(f"DEBUG: Mask unique values = {np.unique(m_frame.motion_mask)}")
                assert m_frame.global_motion_suppressed is True, "Global suppression failed to trigger on full-white frame"
                assert m_frame.motion_percentage > 70.0, f"Motion percentage too low for flash: {m_frame.motion_percentage}%"
                
            if count >= 51:
                print("--- Breaking early to test cleanup ---")
                stream_2a.close()
                break
                
    except AssertionError as e:
        print(f"Test Failed: {e}")
    except Exception as e:
        print(f"Unexpected Exception: {e}")
    else:
        print("Test Passed: Stage 2A verifications succeeded.")
        
        # Generate debug video if enabled
        if config.get('debug', {}).get('enabled', False):
            import subprocess, os
            out_dir = os.path.join(config['debug'].get('output_dir', 'outputs/debug/'), 'stage2a')
            out_file = os.path.join(config['debug'].get('output_dir', 'outputs/debug/'), 'stage2a_debug.mp4')
            try:
                subprocess.run([
                    'ffmpeg', '-y', '-framerate', '5', 
                    '-i', os.path.join(out_dir, 'frame_%06d.png'), 
                    out_file
                ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                print(f"Generated debug video at {out_file}")
            except Exception as e:
                print(f"Failed to generate video (is ffmpeg installed?): {e}")

if __name__ == '__main__':
    test_stage_2a()
