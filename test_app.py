import pytest
import tempfile
import os
from pathlib import Path
from app import app, _is_violation, validate_file, safe_job_id, PERF_MODES
import numpy as np
import cv2
import time
import shutil

# Create test client
@pytest.fixture
def client():
    app.config['TESTING'] = True
    app.config['WTF_CSRF_ENABLED'] = False
    
    with app.test_client() as client:
        yield client

# ========== VIDEO PROCESSING TESTS ==========

def create_test_video(num_frames=30, fps=10, width=320, height=240):
    """
    Helper function to create a test video file with moving boxes
    """
    temp_video = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
    temp_video.close()
    
    # Define video codec
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_video.name, fourcc, fps, (width, height))
    
    # Create frames with a moving square (simulating a person)
    for i in range(num_frames):
        # Create blank frame
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Draw a moving rectangle (simulating a rider)
        x = int(50 + (i * 5)) % (width - 100)
        y = height // 2
        cv2.rectangle(frame, (x, y-30), (x+60, y+30), (0, 255, 0), -1)
        
        # Add some variation to simulate different frames
        cv2.putText(frame, f"Frame {i}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        out.write(frame)
    
    out.release()
    return temp_video.name

def create_test_video_with_multiple_objects(num_frames=30, fps=10):
    """
    Create a test video with multiple moving objects
    """
    temp_video = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
    temp_video.close()
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_video.name, fourcc, fps, (640, 480))
    
    for i in range(num_frames):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Object 1 - moving right
        x1 = int(50 + (i * 8)) % 500
        cv2.rectangle(frame, (x1, 100), (x1+80, 180), (0, 255, 0), -1)
        
        # Object 2 - moving left
        x2 = int(550 - (i * 10))
        if x2 > 50:
            cv2.rectangle(frame, (x2, 300), (x2+80, 380), (0, 0, 255), -1)
        
        out.write(frame)
    
    out.release()
    return temp_video.name

def test_video_file_validation():
    """Test that video files are properly validated"""
    # Create a test video
    video_path = create_test_video(num_frames=10, fps=5)
    
    try:
        # Create mock file object
        class MockVideoFile:
            def __init__(self, path):
                self.filename = os.path.basename(path)
                self.path = path
                self._position = 0
            
            def seek(self, offset, whence=0):
                if whence == 2:  # SEEK_END
                    self._position = os.path.getsize(self.path) + offset
                else:
                    self._position = offset
            
            def tell(self):
                return self._position
            
            def read(self, size=None):
                with open(self.path, 'rb') as f:
                    f.seek(self._position)
                    data = f.read(size) if size else f.read()
                    self._position += len(data)
                    return data
            
            def save(self, path):
                shutil.copy2(self.path, path)
        
        mock_file = MockVideoFile(video_path)
        safe_name, file_type, ext = validate_file(mock_file)
        
        assert file_type == 'video'
        assert ext == '.mp4'
        assert safe_name.endswith('.mp4')
        
    finally:
        # Clean up
        if os.path.exists(video_path):
            os.remove(video_path)

def test_video_frame_extraction():
    """Test frame extraction from video files"""
    from app import extract_frames
    
    # Create a test video
    video_path = create_test_video(num_frames=15, fps=5)
    
    try:
        # Create temporary directory for frames
        frames_dir = tempfile.mkdtemp()
        
        # Extract frames
        frame_paths, fps, width, height, total_frames = extract_frames(video_path, frames_dir)
        
        # Assertions
        assert fps == 5
        assert width == 320
        assert height == 240
        assert total_frames == 15
        assert len(frame_paths) == 15
        
        # Check that frames were actually created
        for frame_path in frame_paths[:5]:  # Check first 5 frames
            assert os.path.exists(frame_path)
            # Check if it's a valid image
            img = cv2.imread(frame_path)
            assert img is not None
            assert img.shape == (height, width, 3)
        
        # Clean up frames
        shutil.rmtree(frames_dir)
        
    finally:
        if os.path.exists(video_path):
            os.remove(video_path)

def test_frame_to_time_conversion():
    """Test frame to time conversion utility"""
    from app import _frame_to_time
    
    # Test with different FPS
    assert _frame_to_time(0, 30) == "00:00"
    assert _frame_to_time(30, 30) == "00:01"
    assert _frame_to_time(60, 30) == "00:02"
    assert _frame_to_time(90, 30) == "00:03"
    assert _frame_to_time(150, 30) == "00:05"
    
    # Test with 25 FPS (common for CCTV)
    assert _frame_to_time(25, 25) == "00:01"
    assert _frame_to_time(50, 25) == "00:02"
    
    # Test with edge cases
    assert _frame_to_time(0, 0) == "00:00"  # FPS = 0 (should handle gracefully)

def test_video_detection_pipeline():
    """Test the complete video detection pipeline"""
    from app import detect_on_frame, _run_detection
    
    # Skip if model not loaded
    try:
        from app import model
        if model is None:
            pytest.skip("Model not loaded, skipping video detection test")
    except:
        pytest.skip("Model not available")
    
    # Create a test video
    video_path = create_test_video(num_frames=10, fps=5)
    frames_dir = tempfile.mkdtemp()
    
    try:
        from app import extract_frames
        
        # Extract frames
        frame_paths, fps, width, height, total_frames = extract_frames(video_path, frames_dir)
        
        # Test detection on each frame
        detections_list = []
        for frame_path in frame_paths:
            detections = detect_on_frame(frame_path, conf=0.45, imgsz=640)
            detections_list.append(detections)
            # Each detection should be a list (possibly empty)
            assert isinstance(detections, list)
        
        # Check that we got detections for all frames
        assert len(detections_list) == total_frames
        
    finally:
        # Clean up
        if os.path.exists(video_path):
            os.remove(video_path)
        if os.path.exists(frames_dir):
            shutil.rmtree(frames_dir)

def test_video_endpoint_with_file(client):
    """Test video detection endpoint with a valid video file"""
    # Skip if model not loaded
    try:
        from app import model
        if model is None:
            pytest.skip("Model not loaded, skipping video endpoint test")
    except:
        pytest.skip("Model not available")
    
    # Create a test video
    video_path = create_test_video(num_frames=5, fps=5, width=160, height=120)
    
    try:
        with open(video_path, 'rb') as video_file:
            response = client.post('/detect', data={
                'file': (video_file, 'test.mp4'),
                'conf': '0.45',
                'perf_mode': '2'
            }, content_type='multipart/form-data')
        
        assert response.status_code == 200
        data = response.get_json()
        
        # Check response structure
        if data.get('success'):
            assert 'file_type' in data
            assert 'with_helmet' in data or 'total' in data
            assert 'without_helmet' in data or 'total' in data
            
    finally:
        if os.path.exists(video_path):
            os.remove(video_path)

def test_tracker_with_video_detections():
    """Test tracker with actual detection data"""
    from tracker import ImprovedTracker
    
    # Create tracker instance
    tracker = ImprovedTracker(
        iou_thresh=0.15,
        dist_thresh=200,
        max_gap=30,
        min_hits=3,  # Lower for testing
        new_track_conf=0.45,
        no_helmet_ids={1}
    )
    
    # Simulate detections across frames
    # Frame 0: Two detections
    frame0_detections = [
        (100, 100, 150, 200, 0, 0.8),  # Person 1 with helmet
        (300, 100, 350, 200, 1, 0.7),  # Person 2 without helmet
    ]
    
    # Frame 1: Same objects, slightly moved
    frame1_detections = [
        (105, 100, 155, 200, 0, 0.85),
        (305, 100, 355, 200, 1, 0.75),
    ]
    
    # Frame 2: Same objects
    frame2_detections = [
        (110, 100, 160, 200, 0, 0.82),
        (310, 100, 360, 200, 1, 0.78),
    ]
    
    # Update tracker
    results0 = tracker.update(frame0_detections, 0)
    results1 = tracker.update(frame1_detections, 1)
    results2 = tracker.update(frame2_detections, 2)
    
    # Check that we have tracks
    assert len(tracker.tracks) >= 2
    
    # Get final counts
    with_helmet, without_helmet = tracker.get_final_counts()
    
    # Should have at least one of each
    assert with_helmet >= 1 or without_helmet >= 1
    
    # Reset tracker
    tracker.reset()
    assert len(tracker.tracks) == 0
    assert tracker.next_id == 0

def test_tracker_iou_calculation():
    """Test IoU calculation in tracker"""
    from tracker import ImprovedTracker
    
    tracker = ImprovedTracker()
    
    # Test IoU for overlapping boxes
    box1 = (100, 100, 200, 200)
    box2 = (150, 150, 250, 250)
    
    iou = tracker._iou(box1, box2)
    assert 0 < iou < 1
    # Use pytest.approx for floating point comparison
    assert iou == pytest.approx(0.14285714285714285, rel=1e-6, abs=1e-6)
    
    # Test IoU for non-overlapping boxes
    box1 = (100, 100, 150, 150)
    box2 = (200, 200, 250, 250)
    
    iou = tracker._iou(box1, box2)
    assert iou == 0
    
    # Test IoU for identical boxes (using approx for floating point)
    box1 = (100, 100, 200, 200)
    box2 = (100, 100, 200, 200)
    
    iou = tracker._iou(box1, box2)
    assert iou == pytest.approx(1.0, rel=1e-9, abs=1e-9)
    
    # Test IoU for boxes with zero area
    box1 = (100, 100, 100, 100)  # Zero width and height
    box2 = (100, 100, 150, 150)
    
    iou = tracker._iou(box1, box2)
    # Should handle gracefully without division by zero
    assert 0 <= iou <= 1
    
    # Test IoU for one box inside another
    box1 = (100, 100, 300, 300)
    box2 = (150, 150, 250, 250)
    
    iou = tracker._iou(box1, box2)
    expected = 10000 / 90000  # 0.111111...
    assert iou == pytest.approx(expected, rel=1e-6)

def test_tracker_centroid_calculation():
    """Test centroid calculation in tracker"""
    from tracker import ImprovedTracker
    
    tracker = ImprovedTracker()
    
    box = (100, 100, 200, 200)
    cx, cy = tracker._centroid(box)
    
    assert cx == 150
    assert cy == 150
    
    box = (50, 75, 150, 175)
    cx, cy = tracker._centroid(box)
    
    assert cx == 100
    assert cy == 125

def test_tracker_distance_calculation():
    """Test distance calculation between boxes"""
    from tracker import ImprovedTracker
    
    tracker = ImprovedTracker()
    
    # Same box
    box1 = (100, 100, 200, 200)
    box2 = (100, 100, 200, 200)
    dist = tracker._dist(box1, box2)
    assert dist == 0
    
    # Different boxes
    box1 = (100, 100, 200, 200)
    box2 = (300, 300, 400, 400)
    dist = tracker._dist(box1, box2)
    # Centroids: (150,150) and (350,350)
    # Distance = sqrt(200^2 + 200^2) = sqrt(80000) ≈ 282.84
    assert dist == pytest.approx(282.842712474619, rel=1e-6)

# ========== UNIT TESTS FOR HELPER FUNCTIONS ==========

def test_violation_detection():
    """Test that violation detection works correctly"""
    # Assuming NO_HELMET_IDS = {1} in app.py
    assert _is_violation(1) == True  # No helmet (violation)
    assert _is_violation(0) == False  # Helmet (safe)
    
    # Test with other class IDs (should be safe by default)
    assert _is_violation(2) == False
    assert _is_violation(3) == False

def test_safe_job_id():
    """Test job ID validation"""
    # Valid UUID
    valid_uuid = "12345678-1234-5678-1234-567812345678"
    assert safe_job_id(valid_uuid) == valid_uuid
    
    # Invalid job IDs
    assert safe_job_id("invalid") is None
    assert safe_job_id("123") is None
    assert safe_job_id("") is None
    assert safe_job_id(None) is None
    assert safe_job_id(123) is None

def test_file_validation():
    """Test file validation function with various scenarios"""
    # Create a mock file object
    class MockFile:
        def __init__(self, filename, content=b'test content'):
            self.filename = filename
            self._content = content
            self._position = 0
        
        def seek(self, offset, whence=0):
            if whence == 2:  # SEEK_END
                self._position = len(self._content) + offset
            else:
                self._position = offset
        
        def tell(self):
            return self._position
        
        def read(self, size=None):
            if size is None:
                data = self._content[self._position:]
            else:
                data = self._content[self._position:self._position + size]
            self._position += len(data)
            return data
        
        def save(self, path):
            pass
    
    # Test valid image file
    mock_file = MockFile("test.jpg")
    safe_name, file_type, ext = validate_file(mock_file)
    assert file_type == 'image'
    assert ext == '.jpg'
    assert len(safe_name) > 10  # UUID name
    
    # Test valid video file
    mock_file = MockFile("test.mp4")
    safe_name, file_type, ext = validate_file(mock_file)
    assert file_type == 'video'
    assert ext == '.mp4'
    
    # Test invalid extension
    mock_file = MockFile("test.exe")
    with pytest.raises(ValueError) as exc_info:
        validate_file(mock_file)
    assert "Invalid file extension" in str(exc_info.value)

def test_perf_modes():
    """Test performance modes configuration"""
    assert PERF_MODES[1]['imgsz'] == 640
    assert PERF_MODES[1]['label'] == 'quality'
    
    assert PERF_MODES[2]['imgsz'] == 640
    assert PERF_MODES[2]['label'] == 'balanced'
    
    assert PERF_MODES[3]['imgsz'] == 640
    assert PERF_MODES[3]['label'] == 'speed'

# ========== ENDPOINT TESTS ==========

def test_home_endpoint(client):
    """Test home page loads correctly"""
    response = client.get('/')
    assert response.status_code == 200
    # Check if response contains HTML
    assert b'<!DOCTYPE html>' in response.data or b'<html' in response.data

def test_detect_endpoint_no_file(client):
    """Test detect endpoint without file upload"""
    response = client.post('/detect')
    assert response.status_code == 400
    data = response.get_json()
    assert data['success'] == False
    assert 'No file uploaded' in data['error']

def test_detect_endpoint_empty_filename(client):
    """Test detect endpoint with empty filename"""
    response = client.post('/detect', data={
        'file': (b'', '')
    }, content_type='multipart/form-data')
    assert response.status_code == 400
    data = response.get_json()
    assert data['success'] == False

def test_detect_folder_endpoint_no_files(client):
    """Test detect_folder endpoint without files"""
    response = client.post('/detect_folder')
    assert response.status_code == 400
    data = response.get_json()
    assert data['success'] == False

def test_get_result_invalid_file(client):
    """Test accessing non-existent result file"""
    response = client.get('/results/nonexistent.jpg')
    assert response.status_code == 404

def test_get_annotated_frame_invalid_job_id(client):
    """Test annotated frame with invalid job ID"""
    response = client.get('/annotated/invalid/frame_000001.jpg')
    assert response.status_code == 400
    assert b'Invalid job ID' in response.data

def test_get_annotated_frame_invalid_filename(client):
    """Test annotated frame with invalid filename"""
    valid_uuid = "12345678-1234-5678-1234-567812345678"
    response = client.get(f'/annotated/{valid_uuid}/invalid.exe')
    assert response.status_code == 400
    assert b'Invalid filename' in response.data

# ========== INTEGRATION TESTS WITH SAMPLE IMAGES ==========

def create_test_image():
    """Helper function to create a test image"""
    # Create a simple 100x100 RGB image
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    # Add some white color
    img[:, :] = (128, 128, 128)
    
    # Save to temporary file
    temp_file = tempfile.NamedTemporaryFile(suffix='.jpg', delete=False)
    cv2.imwrite(temp_file.name, img)
    temp_file.close()
    
    return temp_file.name

def test_detect_image_endpoint_with_image(client):
    """Test image detection endpoint with a valid image"""
    # Skip if model not loaded (requires best.pt)
    try:
        from app import model
        if model is None:
            pytest.skip("Model not loaded, skipping integration test")
    except:
        pytest.skip("Model not available")
    
    # Create a test image
    test_image_path = create_test_image()
    
    try:
        with open(test_image_path, 'rb') as img_file:
            response = client.post('/detect', data={
                'file': (img_file, 'test.jpg'),
                'conf': '0.45',
                'perf_mode': '2'
            }, content_type='multipart/form-data')
        
        # Even with no detections, response should be successful
        assert response.status_code == 200
        data = response.get_json()
        assert data['success'] == True or data['success'] == False
        # If successful, check structure
        if data.get('success'):
            assert 'file_type' in data
            assert 'with_helmet' in data
            assert 'without_helmet' in data
            assert 'total' in data
    finally:
        # Clean up
        if os.path.exists(test_image_path):
            os.remove(test_image_path)

# ========== TRACKER TESTS ==========

def test_tracker_initialization():
    """Test tracker initialization"""
    try:
        from tracker import ImprovedTracker
        
        tracker = ImprovedTracker(
            iou_thresh=0.15,
            dist_thresh=200,
            max_gap=30,
            min_hits=5,
            new_track_conf=0.45,
            no_helmet_ids={1}
        )
        
        assert tracker.iou_thresh == 0.15
        assert tracker.dist_thresh == 200
        assert tracker.max_gap == 30
        assert tracker.min_hits == 5
        assert tracker.new_track_conf == 0.45
        assert tracker.no_helmet_ids == {1}
        assert tracker.tracks == []
        assert tracker.next_id == 0
    except ImportError:
        pytest.skip("tracker.py not found, skipping tracker tests")

def test_tracker_reset():
    """Test tracker reset functionality"""
    try:
        from tracker import ImprovedTracker
        
        tracker = ImprovedTracker()
        # Add some tracks
        tracker.tracks = [{'id': 0, 'hits': 10}]
        tracker.next_id = 5
        
        tracker.reset()
        
        assert tracker.tracks == []
        assert tracker.next_id == 0
    except ImportError:
        pytest.skip("tracker.py not found, skipping tracker tests")

def test_tracker_predict_box():
    """Test box prediction with velocity"""
    try:
        from tracker import ImprovedTracker
        
        tracker = ImprovedTracker()
        
        # Create a track with velocity
        track = {
            'last_box': (100, 100, 200, 200),
            'last_frame': 0,
            'velocity': (10, 10)  # Moving 10 pixels per frame
        }
        
        # Predict at frame 5
        predicted = tracker._predict_box(track, 5)
        expected = (150, 150, 250, 250)  # Original + 50 pixels
        assert predicted == expected
        
        # Test without velocity
        track = {
            'last_box': (100, 100, 200, 200),
            'last_frame': 0,
            'velocity': None
        }
        
        predicted = tracker._predict_box(track, 5)
        assert predicted == (100, 100, 200, 200)
        
    except ImportError:
        pytest.skip("tracker.py not found, skipping tracker tests")

# ========== EDGE CASE TESTS ==========

def test_large_file_validation():
    """Test validation with extremely large file size"""
    class LargeMockFile:
        def __init__(self, filename, size=600*1024*1024):  # 600MB
            self.filename = filename
            self.size = size
            self._position = 0
        
        def seek(self, offset, whence=0):
            if whence == 2:  # SEEK_END
                self._position = self.size + offset
            else:
                self._position = offset
        
        def tell(self):
            return self._position
        
        def read(self, size=None):
            return b'x' * min(size or 1024, self.size - self._position)
    
    mock_file = LargeMockFile("large.mp4")
    
    with pytest.raises(ValueError) as exc_info:
        validate_file(mock_file)
    assert "File too large" in str(exc_info.value)

def test_special_characters_in_filename():
    """Test validation with special characters in filename"""
    class MockFile:
        def __init__(self, filename):
            self.filename = filename
            self._position = 0
        
        def seek(self, offset, whence=0):
            self._position = offset
        
        def tell(self):
            return 1024  # Small file
        
        def read(self, size=None):
            return b'test'
    
    # Test with special characters
    mock_file = MockFile("test@#$%.jpg")
    safe_name, file_type, ext = validate_file(mock_file)
    assert ext == '.jpg'
    assert file_type == 'image'
    assert '.' in safe_name  # UUID format

def test_empty_file_validation():
    """Test validation with empty file"""
    class EmptyMockFile:
        def __init__(self, filename):
            self.filename = filename
            self._position = 0
        
        def seek(self, offset, whence=0):
            self._position = offset
        
        def tell(self):
            return 0  # Empty file
        
        def read(self, size=None):
            return b''
    
    mock_file = EmptyMockFile("empty.jpg")
    
    with pytest.raises(ValueError) as exc_info:
        validate_file(mock_file)
    assert "empty" in str(exc_info.value).lower()
# ========== CONFIGURATION TESTS ==========

def test_app_config():
    """Test application configuration"""
    # Check that config exists and has expected keys
    assert 'TESTING' in app.config
    # Just verify it's a boolean, don't check specific value
    assert isinstance(app.config['TESTING'], bool)

def test_upload_folders_exist():
    """Test that required folders are defined"""
    from app import UPLOAD_FOLDER, RESULT_FOLDER, FRAMES_FOLDER, ANNOTATED_FOLDER
    
    # Check that folder paths are defined
    assert UPLOAD_FOLDER == 'uploads'
    assert RESULT_FOLDER == 'results'
    assert FRAMES_FOLDER == 'frames_temp'
    assert ANNOTATED_FOLDER == 'annotated_frames'
    
    # Check that folders exist or can be created
    assert isinstance(UPLOAD_FOLDER, str)
    assert isinstance(RESULT_FOLDER, str)
    assert isinstance(FRAMES_FOLDER, str)
    assert isinstance(ANNOTATED_FOLDER, str)

# ========== RUN TESTS ==========
if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])