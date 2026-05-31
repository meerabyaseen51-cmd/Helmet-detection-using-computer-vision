from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_cors import CORS
from ultralytics import YOLO
import cv2
import os
import uuid
from pathlib import Path
import numpy as np
import time
import shutil
import torch
import ultralytics
from tracker import ImprovedTracker  # ← This will use your improved tracker
import re
import threading
from datetime import datetime, timedelta

app = Flask(__name__)
CORS(app)
print(f"Ultralytics version: {ultralytics.__version__}")

# ========== SECURITY CONSTANTS ==========
IS_PRODUCTION = os.environ.get('PRODUCTION', 'false').lower() == 'true'
API_KEY = os.environ.get('SAFERIDE_API_KEY', 'change-me-please-in-production')
MAX_FILE_SIZE = 500 * 1024 * 1024
ALLOWED_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.mp4', '.avi', '.mov', '.mkv'}
CLEANUP_AGE_SECONDS = 3600

# ========== MODEL CONFIGURATION - IMPROVED TRACKER SETTINGS ==========
NO_HELMET_IDS = {1}

# Detection settings
NMS_IOU = 0.45              # Detection: Remove overlapping predictions

# Improved Tracker settings (optimized for helmet detection)
TRACKER_IOU = 0.35          # IOU threshold for matching (aligned with NMS)
TRACKER_DIST_THRESH = 160   # Distance threshold for matching (pixels)
TRACKER_MAX_GAP = 30        # INCREASED: 20→30 frames (handles longer occlusions)
TRACKER_MIN_HITS = 5        # DECREASED: 8→5 (faster track confirmation)
TRACKER_NEW_TRACK_CONF = 0.55  # INCREASED: 0.50→0.55 (better quality tracks)

def _is_violation(cls_id: int) -> bool:
    return cls_id in NO_HELMET_IDS

# ========== AUTHENTICATION ==========
@app.before_request
def check_key():
    if not IS_PRODUCTION:
        return None
    public_endpoints = {'home', 'get_result', 'get_annotated_frame'}
    if request.endpoint in public_endpoints:
        return None
    api_key = request.headers.get('X-API-Key')
    if not api_key or api_key != API_KEY:
        return jsonify({'error': 'Unauthorized - Valid API key required'}), 401

# ========== CLEANUP ==========
def cleanup_old_files(folder_path, max_age_seconds=CLEANUP_AGE_SECONDS):
    try:
        now = time.time()
        folder = Path(folder_path)
        if not folder.exists():
            return
        for item in folder.iterdir():
            try:
                if now - item.stat().st_mtime > max_age_seconds:
                    if item.is_file():
                        item.unlink()
                    elif item.is_dir():
                        shutil.rmtree(item, ignore_errors=True)
            except Exception as e:
                print(f"Cleanup error with {item}: {e}")
    except Exception as e:
        print(f"Cleanup error in {folder_path}: {e}")

def start_cleanup_scheduler():
    def cleanup_loop():
        while True:
            time.sleep(600)
            cleanup_old_files(RESULT_FOLDER)
            cleanup_old_files(ANNOTATED_FOLDER)
            cleanup_old_files(UPLOAD_FOLDER)
    thread = threading.Thread(target=cleanup_loop, daemon=True)
    thread.start()
    print("[Cleanup] Scheduled to run every 10 minutes")

# ========== SECURITY FUNCTIONS ==========
def validate_file(file):
    file.seek(0, 2)
    size = file.tell()
    file.seek(0)
    if size == 0:
        raise ValueError("File is empty")
    if size > MAX_FILE_SIZE:
        raise ValueError(f"File too large: {size/(1024*1024):.1f}MB (max 500MB)")
    original_name = file.filename
    ext = Path(original_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Invalid file extension: {ext}")
    if ext in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}:
        file_type = 'image'
    elif ext in {'.mp4', '.avi', '.mov', '.mkv'}:
        file_type = 'video'
    else:
        file_type = 'unknown'
    safe_name = f"{uuid.uuid4()}{ext}"
    return safe_name, file_type, ext

def safe_job_id(job_id):
    if job_id is None or not isinstance(job_id, str):
        return None
    if not re.match(r'^[a-f0-9\-]{36}$', job_id):
        return None
    return job_id

# ========== DEVICE SETUP ==========
if torch.cuda.is_available():
    DEVICE = 'cuda'
    USE_HALF = True
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    DEVICE = 'mps'
    USE_HALF = False
else:
    DEVICE = 'cpu'
    USE_HALF = False

try:
    model = YOLO('best.pt')
    model.to(DEVICE)
    print(f"[Device] {DEVICE} | Half precision: {USE_HALF}")
    print(f"[Model classes] {model.names}")
except Exception as e:
    print(f"[ERROR] Could not load model 'best.pt': {e}")
    model = None

UPLOAD_FOLDER = 'uploads'
RESULT_FOLDER = 'results'
FRAMES_FOLDER = 'frames_temp'
ANNOTATED_FOLDER = 'annotated_frames'

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)
os.makedirs(FRAMES_FOLDER, exist_ok=True)
os.makedirs(ANNOTATED_FOLDER, exist_ok=True)

start_cleanup_scheduler()

PERF_MODES = {
    1: {'imgsz': 640, 'label': 'quality'},
    2: {'imgsz': 640, 'label': 'balanced'},
    3: {'imgsz': 640, 'label': 'speed'},
}

def _draw_boxes(image, boxes_info):
    h, w = image.shape[:2]
    for (x1, y1, x2, y2, cls_id, conf_s) in boxes_info:
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w, int(x2)), min(h, int(y2))
        if x1 >= x2 or y1 >= y2:
            continue
        is_viol = _is_violation(cls_id)
        color = (0, 0, 255) if is_viol else (0, 200, 0)
        label = f"{'NO HELMET' if is_viol else 'HELMET'} {conf_s:.0%}"
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        if y1 - th - 8 < 0:
            cv2.rectangle(image, (x1, y2), (x1 + tw + 8, y2 + th + 8), color, -1)
            cv2.putText(image, label, (x1 + 4, y2 + th + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        else:
            cv2.rectangle(image, (x1, y1 - th - 8), (x1 + tw + 8, y1), color, -1)
            cv2.putText(image, label, (x1 + 4, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return image

def _run_detection(filepath, conf, imgsz):
    if model is None:
        raise ValueError("Model not loaded. Make sure 'best.pt' exists.")
    results = model.predict(
        filepath, conf=conf, iou=NMS_IOU,
        imgsz=imgsz, device=DEVICE, half=USE_HALF, verbose=False
    )
    result = results[0]
    img = cv2.imread(filepath)
    if img is None:
        raise ValueError(f"Cannot read image: {filepath}")
    h_orig, w_orig = img.shape[:2]
    model_h, model_w = result.orig_shape
    sx = w_orig / model_w
    sy = h_orig / model_h
    boxes_info = []
    if result.boxes is not None:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf_s = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            x1 = max(0, int(x1 * sx))
            y1 = max(0, int(y1 * sy))
            x2 = min(w_orig, int(x2 * sx))
            y2 = min(h_orig, int(y2 * sy))
            if x1 < x2 and y1 < y2:
                boxes_info.append((x1, y1, x2, y2, cls_id, conf_s))
    return result, boxes_info, img

@app.route('/')
def home():
    return render_template('index.html')
@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/detect', methods=['POST'])
def detect():
    if model is None:
        return jsonify({'success': False, 'error': 'Model not loaded. Please check best.pt file'}), 500
    filepath = None
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file uploaded'}), 400
        file = request.files['file']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'}), 400
        try:
            safe_name, file_type, ext = validate_file(file)
        except ValueError as e:
            return jsonify({'success': False, 'error': str(e)}), 400
        filepath = os.path.join(UPLOAD_FOLDER, safe_name)
        file.save(filepath)
        conf = float(request.form.get('conf', 0.45))
        perf_mode = int(request.form.get('perf_mode', 2))
        conf = max(0.1, min(0.9, conf))
        perf_mode = max(1, min(3, perf_mode))
        if file_type == 'image':
            return detect_image(filepath, safe_name, conf, perf_mode)
        elif file_type == 'video':
            return detect_video_via_frames(filepath, safe_name, conf, perf_mode)
        else:
            if os.path.exists(filepath):
                os.remove(filepath)
            return jsonify({'success': False, 'error': 'Unsupported file format'}), 400
    except Exception as e:
        if filepath and os.path.exists(filepath):
            try:
                os.remove(filepath)
            except Exception:
                pass
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/detect_folder', methods=['POST'])
def detect_folder():
    if model is None:
        return jsonify({'success': False, 'error': 'Model not loaded. Please check best.pt file'}), 500
    try:
        if 'files[]' not in request.files:
            return jsonify({'success': False, 'error': 'No files uploaded'}), 400
        files = request.files.getlist('files[]')
        if not files or files[0].filename == '':
            return jsonify({'success': False, 'error': 'Empty folder'}), 400
        
        # Check number of images (basic validation only)
        if len(files) > 100:
            return jsonify({
                'success': False, 
                'error': f'Too many images. Maximum 100 images per folder upload'
            }), 400
        
        image_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        valid_files = [f for f in files if Path(f.filename).suffix.lower() in image_exts]
        if not valid_files:
            return jsonify({'success': False, 'error': 'No valid images'}), 400
        
        conf = float(request.form.get('conf', 0.45))
        perf_mode = int(request.form.get('perf_mode', 2))
        perf_mode = max(1, min(3, perf_mode))
        imgsz = PERF_MODES[perf_mode]['imgsz']
        total_with = 0
        total_without = 0
        results_list = []
        
        for idx, file in enumerate(valid_files):
            ext = Path(file.filename).suffix.lower()
            temp_filename = f"{uuid.uuid4()}{ext}"
            temp_filepath = os.path.join(UPLOAD_FOLDER, temp_filename)
            file.save(temp_filepath)
            try:
                _, boxes_info, orig = _run_detection(temp_filepath, conf, imgsz)
                with_helmet = sum(1 for b in boxes_info if not _is_violation(b[4]))
                without_helmet = sum(1 for b in boxes_info if _is_violation(b[4]))
                result_filename = f"result_{temp_filename}"
                result_path = os.path.join(RESULT_FOLDER, result_filename)
                annotated = _draw_boxes(orig.copy(), boxes_info)
                cv2.imwrite(result_path, annotated)
                total_with += with_helmet
                total_without += without_helmet
                results_list.append({
                    'original_name': Path(file.filename).name,
                    'result_image': f'/results/{result_filename}',
                    'with_helmet': with_helmet,
                    'without_helmet': without_helmet,
                })
            except Exception as e:
                print(f"Error processing {file.filename}: {e}")
            finally:
                if os.path.exists(temp_filepath):
                    os.remove(temp_filepath)
        
        return jsonify({
            'success': True,
            'file_type': 'folder',
            'with_helmet': total_with,
            'without_helmet': total_without,
            'total': total_with + total_without,
            'images': results_list,
            'event_log': []
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

def detect_image(filepath, filename, conf, perf_mode):
    try:
        imgsz = PERF_MODES[perf_mode]['imgsz']
        _, boxes_info, orig = _run_detection(filepath, conf, imgsz)
        with_helmet = sum(1 for b in boxes_info if not _is_violation(b[4]))
        without_helmet = sum(1 for b in boxes_info if _is_violation(b[4]))
        result_filename = f"result_{filename}"
        result_path = os.path.join(RESULT_FOLDER, result_filename)
        annotated = _draw_boxes(orig.copy(), boxes_info)
        cv2.imwrite(result_path, annotated)
        if os.path.exists(filepath):
            os.remove(filepath)
        return jsonify({
            'success': True,
            'file_type': 'image',
            'with_helmet': with_helmet,
            'without_helmet': without_helmet,
            'total': with_helmet + without_helmet,
            'result_image': f'/results/{result_filename}',
            'perf_mode': PERF_MODES[perf_mode]['label'],
            'event_log': []
        })
    except Exception as e:
        if os.path.exists(filepath):
            try:
                os.remove(filepath)
            except Exception:
                pass
        return jsonify({'success': False, 'error': str(e)}), 500

def extract_frames(video_path, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise Exception("Cannot open video file")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_paths = []
    frame_idx = 0
    print(f"[Extraction] {total_frames} frames @ {fps:.1f}fps")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        path = os.path.join(output_folder, f"frame_{frame_idx:06d}.jpg")
        cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        frame_paths.append(path)
        frame_idx += 1
        if frame_idx % 200 == 0:
            print(f"  Extracted {frame_idx}/{total_frames}...")
    cap.release()
    return frame_paths, fps, width, height, frame_idx

def detect_on_frame(frame_path, conf, imgsz):
    _, boxes_info, _ = _run_detection(frame_path, conf, imgsz)
    return boxes_info

def draw_and_save_frame(frame_path, detections, save_path):
    frame = cv2.imread(frame_path)
    annotated = _draw_boxes(frame, detections)
    cv2.imwrite(save_path, annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return save_path

# ========== UPDATED: Using Improved Tracker with all features ==========
def count_unique_persons_improved(all_frame_detections):
    """Count unique persons using improved tracker with recent frame weighting"""
    tracker = ImprovedTracker(
        iou_thresh=TRACKER_IOU,
        dist_thresh=TRACKER_DIST_THRESH,
        max_gap=TRACKER_MAX_GAP,
        min_hits=TRACKER_MIN_HITS,
        new_track_conf=TRACKER_NEW_TRACK_CONF,
        no_helmet_ids=NO_HELMET_IDS,
    )
    
    # Process each frame's detections through tracker
    for frame_idx, detections in enumerate(all_frame_detections):
        # Format detections for tracker: (x1, y1, x2, y2, class_id, confidence)
        tracker_dets = [(d[0], d[1], d[2], d[3], d[4], d[5]) for d in detections]
        tracker.update(tracker_dets, frame_idx)
    
    # Get final counts with improved voting mechanism
    with_helmet, without_helmet = tracker.get_final_counts()
    
    # Optional: Print debug info for first few tracks
    if len(tracker.tracks) > 0:
        print(f"\n[Tracker Stats] Total tracks: {len(tracker.tracks)}")
        for i, track in enumerate(tracker.tracks[:3]):  # Show first 3 tracks
            if track['hits'] >= TRACKER_MIN_HITS:
                recent = track.get('recent_votes', [])
                if recent:
                    helmet_count = recent.count(0)  # Class 0 = helmet
                    no_helmet_count = recent.count(1)  # Class 1 = no helmet
                    print(f"  Track {i+1}: Hits={track['hits']}, "
                          f"Recent: H={helmet_count}, NH={no_helmet_count}")
    
    return with_helmet, without_helmet

def _frame_to_time(fi, fps):
    s = int(fi / max(fps, 1))
    return f"{s // 60:02d}:{s % 60:02d}"

# ========== FIXED: Memory leak and directory cleanup ==========
def detect_video_via_frames(filepath, filename, conf, perf_mode):
    job_id = str(uuid.uuid4())
    frames_dir = os.path.join(FRAMES_FOLDER, job_id)
    annot_dir = os.path.join(ANNOTATED_FOLDER, job_id)
    os.makedirs(annot_dir, exist_ok=True)

    try:
        imgsz = PERF_MODES[perf_mode]['imgsz']
        frame_paths, fps, width, height, total_frames = extract_frames(filepath, frames_dir)
        duration_s = total_frames / max(fps, 1)

        start_time = time.time()
        all_frame_detections = []
        annotated_urls = []
        event_log = []
        prev_with = prev_without = 0

        print(f"[Processing] Starting detection on {total_frames} frames...")
        
        for frame_idx, frame_path in enumerate(frame_paths):
            detections = detect_on_frame(frame_path, conf, imgsz)
            all_frame_detections.append(detections)

            # Save annotated frames for visualization
            if detections and frame_idx % 5 == 0:  # Save every 5th frame to save space
                annot_name = f"frame_{frame_idx:06d}.jpg"
                annot_path = os.path.join(annot_dir, annot_name)
                draw_and_save_frame(frame_path, detections, annot_path)
                annotated_urls.append({
                    'url': f'/annotated/{job_id}/{annot_name}',
                    'time': _frame_to_time(frame_idx, fps),
                    'frame': frame_idx,
                    'with_helmet': sum(1 for d in detections if not _is_violation(d[4])),
                    'without_helmet': sum(1 for d in detections if _is_violation(d[4])),
                })

            fw = sum(1 for d in detections if not _is_violation(d[4]))
            fwo = sum(1 for d in detections if _is_violation(d[4]))
            ct = _frame_to_time(frame_idx, fps)

            if fw != prev_with:
                event_log.append({'type': 'with_helmet', 'time': ct, 'message': 'Helmet Detected', 'count': fw})
                prev_with = fw
            if fwo != prev_without:
                event_log.append({'type': 'without_helmet', 'time': ct, 'message': 'No Helmet Violation', 'count': fwo})
                prev_without = fwo

            if frame_idx % 100 == 0:
                elapsed = time.time() - start_time
                fps_processing = frame_idx / max(elapsed, 1e-6)
                print(f"  Frame {frame_idx}/{total_frames} | {fps_processing:.1f}fps | "
                      f"Dets: {len(detections)}")

        # Count unique persons using improved tracker
        print(f"[Tracking] Running improved tracker with {len(all_frame_detections)} frames...")
        total_with, total_without = count_unique_persons_improved(all_frame_detections)
        processing_time = time.time() - start_time
        compliance = (total_with / max(total_with + total_without, 1)) * 100

        print(f"\n✅ FINAL RESULTS:")
        print(f"   With Helmet: {total_with}")
        print(f"   Without Helmet: {total_without}")
        print(f"   Compliance Rate: {compliance:.1f}%")
        print(f"   Total Unique Riders: {total_with + total_without}")
        print(f"   Processing Time: {processing_time:.2f}s")
        print(f"[Tracker Config] IOU={TRACKER_IOU}, MaxGap={TRACKER_MAX_GAP}, MinHits={TRACKER_MIN_HITS}")

        analytics = {
            'duration_seconds': round(duration_s, 2),
            'processing_time': round(processing_time, 2),
            'total_frames': total_frames,
            'fps_processing': round(total_frames / processing_time, 2),
            'compliance_rate': round(compliance, 2),
            'total_riders': total_with + total_without,
            'frames_with_detections': len(annotated_urls),
            'tracker_settings': {
                'iou_thresh': TRACKER_IOU,
                'dist_thresh': TRACKER_DIST_THRESH,
                'max_gap': TRACKER_MAX_GAP,
                'min_hits': TRACKER_MIN_HITS,
                'new_track_conf': TRACKER_NEW_TRACK_CONF
            },
            'detection_settings': {
                'nms_iou': NMS_IOU,
                'confidence': conf,
                'image_size': imgsz
            }
        }

        return jsonify({
            'success': True,
            'file_type': 'video_frames',
            'with_helmet': total_with,
            'without_helmet': total_without,
            'total': total_with + total_without,
            'annotated_frames': annotated_urls,
            'total_frames': total_frames,
            'perf_mode': PERF_MODES[perf_mode]['label'],
            'event_log': event_log,
            'analytics': analytics
        })
        
    except Exception as e:
        # FIX: Clean up both directories on exception
        print(f"[ERROR] Video processing failed: {e}")
        shutil.rmtree(frames_dir, ignore_errors=True)
        shutil.rmtree(annot_dir, ignore_errors=True)
        if os.path.exists(filepath):
            try:
                os.remove(filepath)
            except Exception:
                pass
        raise e
        
    finally:
        # Clean up frames directory (temporary frames)
        shutil.rmtree(frames_dir, ignore_errors=True)
        # NOTE: annot_dir is NOT deleted here because it's needed for serving routes
        # Old annotated directories will be cleaned up by the scheduled cleanup task
        
        # Clean up original uploaded file
        try:
            if os.path.exists(filepath):
                os.remove(filepath)
        except Exception as e:
            print(f"[Warning] Could not delete {filepath}: {e}")

@app.route('/results/<filename>')
def get_result(filename):
    return send_from_directory(RESULT_FOLDER, filename)

@app.route('/annotated/<job_id>/<filename>')
def get_annotated_frame(job_id, filename):
    clean_job_id = safe_job_id(job_id)
    if not clean_job_id:
        return "Invalid job ID", 400
    if not re.match(r'^frame_\d+\.jpg$', filename):
        return "Invalid filename", 400
    folder = os.path.join(ANNOTATED_FOLDER, clean_job_id)
    return send_from_directory(folder, filename)

if __name__ == '__main__':
    print("=" * 60)
    print("🚀 SAFERIDE HELMET DETECTION SYSTEM")
    print("=" * 60)
    print(f"[INFO] Mode: {'PRODUCTION' if IS_PRODUCTION else 'DEVELOPMENT'}")
    print(f"[INFO] Device: {DEVICE}")
    print(f"[INFO] Half Precision: {USE_HALF}")
    print(f"\n[TRACKER CONFIGURATION]")
    print(f"  • IOU Threshold: {TRACKER_IOU}")
    print(f"  • Distance Threshold: {TRACKER_DIST_THRESH}px")
    print(f"  • Max Gap: {TRACKER_MAX_GAP} frames")
    print(f"  • Min Hits: {TRACKER_MIN_HITS}")
    print(f"  • New Track Confidence: {TRACKER_NEW_TRACK_CONF}")
    print(f"\n[DETECTION CONFIGURATION]")
    print(f"  • NMS IOU: {NMS_IOU}")
    print(f"  • Default Confidence: 0.45")
    print(f"\n[IMPROVED TRACKER FEATURES]")
    print(f"  ✅ Recent frame weighting")
    print(f"  ✅ Class consistency bonus")
    print(f"  ✅ Confidence-based voting")
    print(f"  ✅ Dynamic distance threshold")
    print("=" * 60)
    
    if not IS_PRODUCTION:
        print("[INFO] Authentication: DISABLED (development mode)")
    else:
        print("[INFO] Authentication: ENABLED (API key required)")
    
    print("\n🌐 Starting server on http://0.0.0.0:5000")
    app.run(debug=False, host='0.0.0.0', port=5000)                  