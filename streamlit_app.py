import streamlit as st
import cv2
import numpy as np
import tempfile
import os
from PIL import Image
import math
import time
from typing import Tuple, List, Optional, Dict
from dataclasses import dataclass
import json
from enum import Enum

# ============================================================================
# SHUTTLECOCK DETECTION & TRACKING ALGORITHM
# ============================================================================
# Physics Model:
# - Pixel-to-meter spatial calibration: scale = real_world_meters / pixel_distance
# - Frame-rate timestamp: Δt = Δframes / FPS
# - Velocity calculation: v = Δd / Δt = (scale * pixel_delta) / (Δframes / FPS)
# ============================================================================

class DetectionStatus(Enum):
    DETECTED = "Detected"
    POTENTIAL = "Potential (Confidence < 0.5)"
    MISSED = "Missed"

@dataclass
class ShuttlecockState:
    pixel_x: float
    pixel_y: float
    confidence: float  # 0.0 - 1.0
    frame_idx: int

class ShuttlecockTracker:
    """
    Real-time shuttlecock tracking using color segmentation + motion detection + Kalman-like prediction
    """
    
    def __init__(self, dominant_color: Tuple[float, float, float], 
                 color_tolerance: float = 45.0,
                 min_velocity: float = 0.5,  # pixels per frame minimum
                 max_acceleration: float = 10.0):
        """
        Initialize tracker with color profile
        :param dominant_color: RGB color of shuttlecock (e.g., (255, 255, 255) for white)
        :param color_tolerance: Color distance threshold for detection
        :param min_velocity: Minimum velocity in pixels/frame for valid tracking
        :param max_acceleration: Maximum acceleration to prevent false positives
        """
        self.dominant_color = np.array(dominant_color, dtype=np.float32)
        self.color_tolerance = color_tolerance
        self.min_velocity = min_velocity
        self.max_acceleration = max_acceleration
        self.last_position: Optional[Tuple[float, float, float]] = None  # x, y, speed
        self.frame_buffer = []  # Keep last 5 frames for temporal smoothing
        
    def detect_shuttlecock(self, frame: np.ndarray, current_state: Optional[ShuttlecockState] = None) -> Optional[ShuttlecockState]:
        """
        Detect shuttlecock in current frame using color-based segmentation
        """
        # Extract ROI if we have a predicted location
        if current_state is not None:
            # Define search window around last position (20x20 pixels)
            x1, y1 = max(0, current_state.pixel_x - 15), max(0, current_state.pixel_y - 15)
            x2, y2 = min(frame.shape[1], current_state.pixel_x + 15), min(frame.shape[0], current_state.pixel_y + 15)
            
            # Temporal smoothing using previous frame
            if len(self.frame_buffer) > 0:
                prev_state = self.frame_buffer[-1]
                # Weighted average between current and previous
                interp_x = (current_state.pixel_x * 0.7 + prev_state.pixel_x * 0.3) if current_state.pixel_x else current_state.pixel_x
                interp_y = (current_state.pixel_y * 0.7 + prev_state.pixel_y * 0.3) if current_state.pixel_y else current_state.pixel_y
            else:
                interp_x = current_state.pixel_x if current_state.pixel_x else 0
                interp_y = current_state.pixel_y if current_state.pixel_y else 0
                
            roi = frame[int(y1):int(y2), int(x1):int(x2)]
            roi_color = roi.astype(np.float32)
            
            # Check color distance from dominant shuttlecock color
            color_dist = cv2.norm(roi_color, self.dominant_color, cv2.NORM_L2) / roi_color.size / np.sqrt(3)
            
            # Detect bright objects (shuttlecocks are typically white/light-colored)
            brightness = np.mean(roi_color[:, :, np.mean(roi_color) // 3])  # Luminance approximation
            
            # Detection if bright and similar color to known shuttlecock
            if brightness > 150 and color_dist < self.color_tolerance:
                return ShuttlecockState(
                    pixel_x=float(current_state.pixel_x),
                    pixel_y=float(current_state.pixel_y),
                    confidence=min(1.0, (brightness + (1 - color_dist / self.color_tolerance) * 100) / 200),
                    frame_idx=current_state.frame_idx
                )
        
        # Initial detection (when no current state)
        return self._color_based_detection(frame)
    
    def _color_based_detection(self, frame: np.ndarray) -> Optional[ShuttlecockState]:
        """
        Initial color-based detection
        """
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Define color range for shuttlecock (adjust based on dominant color)
        lower_white = np.array([0, 0, 200])
        upper_white = np.array([180, 255, 255])
        mask = cv2.inRange(hsv, lower_white, upper_white)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        best_contour = None
        max_area = 0
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            # Filter by area (shuttlecock typically 500-5000 pixels in video)
            if 500 < area < 10000:
                M = cv2.moments(cnt)
                if M["m00"] > 0:
                    cX = int(M["m10"] / M["m00"])
                    cY = int(M["m01"] / M["m00"])
                    # Prioritize larger, brighter contours
                    score = area * (np.mean(mask[0, cX:cX+1, cY:cY+1]) / 255.0 if np.max(mask[0, cX:cX+1, cY:cY+1]) > 50 else 0.5)
                    if score > area:
                        best_contour = cnt
                        max_area = area
        
        if best_contour is not None:
            M = cv2.moments(best_contour)
            if M["m00"] > 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                brightness = np.mean(hsv[0, cY:cY+1, cX:cX+1])
                confidence = min(1.0, brightness / 200.0)
                
                return ShuttlecockState(
                    pixel_x=float(cX),
                    pixel_y=float(cY),
                    confidence=float(confidence),
                    frame_idx=0
                )
        
        return None
    
    def predict_next_position(self, current_state: ShuttlecockState, prev_state: ShuttlecockState) -> ShuttlecockState:
        """
        Predict shuttlecock position for next frame using constant velocity
        """
        if current_state.pixel_x is None or current_state.pixel_y is None:
            # Use last known position
            if self.last_position:
                last_x, last_y, _ = self.last_position
                return ShuttlecockState(
                    pixel_x=float(last_x),
                    pixel_y=float(last_y),
                    confidence=0.3,  # Reduced confidence for predicted
                    frame_idx=current_state.frame_idx + 1
                )
            return None
        
        if prev_state.pixel_x is None or prev_state.pixel_y is None:
            return current_state
        
        # Calculate velocity
        vx = (current_state.pixel_x - prev_state.pixel_x)
        vy = (current_state.pixel_y - prev_state.pixel_y)
        
        # Apply max acceleration constraint
        ax, ay = vx - (self.last_position[0] - self.last_position[1]) if self.last_position[0] else 0, 0
        vx = max(min(vx, self.max_acceleration), -self.max_acceleration)
        vy = max(min(vy, self.max_acceleration), -self.max_acceleration)
        
        # Predict next position
        next_x = current_state.pixel_x + vx
        next_y = current_state.pixel_y + vy
        
        # Update velocity
        self.last_position = (next_x, next_y, vx, vy)
        
        return ShuttlecockState(
            pixel_x=float(next_x),
            pixel_y=float(next_y),
            confidence=float(current_state.confidence * 0.9),  # Slightly reduced for predicted
            frame_idx=current_state.frame_idx + 1
        )

# ============================================================================
# MAIN APPLICATION
# ============================================================================

st.set_page_config(
    page_title="Badminton Smash Speed Analyzer",
    page_icon="🏸",
    layout="centered",
    initial_sidebar_state="collapsed",
    menu_items={
        'About': "🏸 Badminton Smash Speed Analyzer - Powered by Computer Vision<br/>"
                 "🔬 OpenCV | 🔢 Real-Time Speed Calculation | 📱 Mobile-Responsive<br/>"
                 "<br/>**Cloud Hosting:** [Streamlit Community Cloud](https://streamlit.io/community-cloud) | [Hugging Face Spaces](https://huggingface.co/spaces)"
    }
)

# Custom CSS for high-contrast dark mode mobile display
st.markdown("""
<style>
/* Mobile-first responsive design */
.stApp {
    font-size: 20px !important;
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
}

/* High contrast for outdoor/bright lighting */
[data-testid="stAppViewContainer"] {
    background-color: #0D0D0D !important;
    color: #FFFFFF !important;
}

/* Sidebar styling */
[data-testid="stVerticalBlock"] {
    background-color: #1A1A1A !important;
    border: 1px solid #333333 !important;
    padding: 15px !important;
    border-radius: 10px !important;
}

/* Heading hierarchy */
[data-testid="stMarkdownContent"] h1 {
    font-size: 28px !important;
    font-weight: 700 !important;
    color: #26D0D0 !important;
    text-align: center !important;
    margin-top: 30px !important;
}

[data-testid="stMarkdownContent"] h2 {
    font-size: 22px !important;
    font-weight: 600 !important;
    color: #E0E0E0 !important;
    margin-top: 20px !important;
    padding-bottom: 10px !important;
}

[data-testid="stMarkdownContent"] h3 {
    font-size: 18px !important;
    color: #CCCCCC !important;
}

/* Button styling for touch targets */
button, .stButton > button {
    font-size: 18px !important;
    padding: 15px 30px !important;
    min-width: 200px !important;
    border-radius: 10px !important;
    background: linear-gradient(135deg, #26D0D0 0%, #0F6AB6 100%) !important;
    border: none !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 15px rgba(38, 208, 208, 0.3) !important;
    transition: transform 0.2s !important;
}

button:hover {
    transform: scale(1.05) !important;
}

button:active {
    transform: scale(0.95) !important;
}

/* Progress bars */
[data-testid="stProgress"] {
    border-radius: 10px !important;
    height: 20px !important;
}

/* Status indicators */
[data-testid="status-busy"] {
    background-color: #FF6B6B !important;
    color: #000 !important;
    padding: 20px !important;
    border-radius: 15px !important;
    animation: pulse 2s infinite;
}

[data-testid="status-complete"] {
    background-color: #4ECDC4 !important;
    color: #000 !important;
    padding: 20px !important;
    border-radius: 15px !important;
}

@keyframes pulse {
    0% { box-shadow: 0 0 0 0 rgba(255, 107, 107, 0.4); }
    50% { box-shadow: 0 0 10px 2px rgba(255, 107, 107, 0.2); }
    100% { box-shadow: 0 0 0 0 rgba(255, 107, 107, 0.4); }
}

/* Card styling */
.st-card {
    background-color: #2A2A2A !important;
    border: 1px solid #444444 !important;
    border-radius: 15px !important;
    padding: 20px !important;
}

/* Tab styling */
[data-testid="stTabs"] > div > div {
    background-color: #2A2A2A !important;
    border-radius: 10px !important;
    padding: 15px !important;
}

/* Form elements */
[style*="font-size"] {
    font-size: 16px !important;
}

/* Input fields */
.stTextInput > div > div > input,
.stNumberInput > div > div > input,
.stSlider > div > div > div > input[type="range"] {
    font-size: 16px !important;
    padding: 12px !important;
    border-radius: 8px !important;
    border: 2px solid #333333 !important;
}

/* File uploader */
.stFileUploader > div > div > div > div {
    background-color: #1E1E1E !important;
    border: 2px dashed #444444 !important;
    border-radius: 15px !important;
    padding: 30px !important;
}

/* Collapsible content */
[data-testid="expand"] {
    background-color: #1A1A1A !important;
    border: 1px solid #333333 !important;
    border-radius: 10px !important;
    padding: 20px !important;
}

/* Results box */
.speed-result {
    background: linear-gradient(135deg, #1E3A8A 0%, #1E1E1E 100%) !important;
    border: 2px solid #26D0D0 !important;
    border-radius: 20px !important;
    padding: 30px !important;
    text-align: center !important;
}

.smash-speed {
    font-size: 48px !important;
    font-weight: 800 !important;
    color: #26D0D0 !important;
    text-shadow: 0 0 20px rgba(38, 208, 208, 0.5) !important;
}

/* Canvas container for calibration */
.calibration-container {
    background-color: #0D0D0D !important;
    border: 2px solid #333333 !important;
    border-radius: 15px !important;
    padding: 15px !important;
    touch-action: none !important;
}
</style>
""", unsafe_allow_html=True)

# ============================================================================
# SESSION STATE
# ============================================================================
if 'step' not in st.session_state:
    st.session_state['step'] = 0
if 'video_file' not in st.session_state:
    st.session_state['video_file'] = None
if 'video_path' not in st.session_state:
    st.session_state['video_path'] = None
if 'video_fps' not in st.session_state:
    st.session_state['video_fps'] = 0
if 'video_frames' not in st.session_state:
    st.session_state['video_frames'] = []
if 'calibration_points' not in st.session_state:
    st.session_state['calibration_points'] = []  # List of (point_type, pixel_x, pixel_y, real_value)
if 'shuttlecock_states' not in st.session_state:
    st.session_state['shuttlecock_states'] = []  # List of ShuttlecockState
if 'calibration_scale' not in st.session_state:
    st.session_state['calibration_scale'] = None  # meters per pixel
if 'start_pixel' not in st.session_state:
    st.session_state['start_pixel'] = None
if 'end_pixel' not in st.session_state:
    st.session_state['end_pixel'] = None
if 'smash_speed_kmh' not in st.session_state:
    st.session_state['smash_speed_kmh'] = None
if 'smash_speed_ms' not in st.session_state:
    st.session_state['smash_speed_ms'] = None
if 'errors' not in st.session_state:
    st.session_state['errors'] = []
if 'processing_times' not in st.session_state:
    st.session_state['processing_times'] = {'upload': 0, 'processing': 0, 'calculation': 0}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def extract_frames(video_path: str, fps: int = 30, num_frames: int = 50) -> Tuple[List[np.ndarray], int]:
    """
    Extract frames from video file.
    :param video_path: Path to video file
    :param fps: Target FPS (will sample evenly)
    :param num_frames: Number of frames to extract
    :return: List of extracted frames, original FPS
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        st.error("❌ Error: Could not open the video file. Please check the file format and codec.")
        return [], 0
    
    # Get original FPS
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    
    # Calculate frame intervals
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = max(1, total_frames // num_frames)
    
    extracted = []
    frame_idx = 0
    
    while frame_idx < num_frames and cap.isOpened():
        ret, frame = cap.read()
        if ret:
            extracted.append(frame)
            frame_idx += frame_interval
    cap.release()
    
    return extracted, original_fps

def calculate_scale(calibration_points: List[Dict]) -> Optional[float]:
    """
    Calculate meters-per-pixel scale from calibration points.
    :param calibration_points: List of {point_type: 'start'/'end', pixel_x, pixel_y, real_value}
    :return: Meters per pixel
    """
    if len(calibration_points) < 2:
        return None
    
    # Find start and end calibration points
    start_points = [p for p in calibration_points if p.get('point_type') == 'start']
    end_points = [p for p in calibration_points if p.get('point_type') == 'end']
    
    if len(start_points) < 1 or len(end_points) < 1:
        return None
    
    # Calculate pixel distance between centroids
    start_x = np.mean([p['pixel_x'] for p in start_points])
    start_y = np.mean([p['pixel_y'] for p in start_points])
    end_x = np.mean([p['pixel_x'] for p in end_points])
    end_y = np.mean([p['pixel_y'] for p in end_points])
    
    start_pos = np.array([start_x, start_y])
    end_pos = np.array([end_x, end_y])
    
    pixel_distance = np.linalg.norm(start_pos - end_pos)
    
    # Calculate average real-world distance
    total_real_distance = 0
    valid_pairs = 0
    for start_p in start_points:
        for end_p in end_points:
            real_dist = abs(start_p['real_value'] - end_p['real_value'])
            total_real_distance += real_dist
            valid_pairs += 1
    
    avg_real_distance = total_real_distance / valid_pairs if valid_pairs > 0 else 0
    
    if pixel_distance <= 0 or avg_real_distance <= 0:
        return None
    
    return avg_real_distance / pixel_distance

def calculate_shuttlecock_speed(shuttlecock_states: List[ShuttlecockState], 
                                calibration_scale: float,
                                start_idx: int,
                                end_idx: int) -> Tuple[float, float]:
    """
    Calculate smash speed from tracked shuttlecock states.
    :param shuttlecock_states: List of tracked states
    :param calibration_scale: Meters per pixel
    :param start_idx: Start frame index
    :param end_idx: End frame index
    :return: (speed_kmh, speed_ms)
    """
    if len(shuttlecock_states) < 2:
        return None, None
    
    # Filter to frames between start and end
    relevant_states = [s for s in shuttlecock_states 
                      if start_idx <= s.frame_idx <= end_idx]
    
    if len(relevant_states) < 2:
        return None, None
    
    # Find actual start and end states within range
    start_state = next((s for s in relevant_states if s.frame_idx <= start_idx), 
                      relevant_states[0] if relevant_states else None)
    end_state = max(relevant_states, key=lambda s: s.frame_idx)
    
    if start_state is None or start_state.pixel_x is None or start_state.pixel_y is None:
        return None, None
    
    if end_state.pixel_x is None or end_state.pixel_y is None:
        return None, None
    
    # Calculate pixel displacement
    dx = end_state.pixel_x - start_state.pixel_x
    dy = end_state.pixel_y - start_state.pixel_y
    pixel_delta = np.sqrt(dx**2 + dy**2)
    
    # Calculate time delta (in seconds)
    time_delta = (end_state.frame_idx - start_state.frame_idx) / 30.0  # Assuming 30fps
    
    if time_delta <= 0:
        return None, None
    
    # Calculate velocity in m/s
    velocity_ms = (pixel_delta * calibration_scale) / time_delta
    
    # Convert to km/h
    velocity_kmh = velocity_ms * 3.6
    
    return round(velocity_kmh, 2), round(velocity_ms, 3)

def validate_speed_range(velocity_kmh: float) -> Tuple[bool, str]:
    """
    Validate if calculated speed is within realistic range.
    :param velocity_kmh: Speed in km/h
    :return: (is_valid, reason)
    """
    if velocity_kmh is None:
        return False, "No valid speed calculated"
    
    # Professional smash range: 300-400 km/h for world-class players
    # Upper limit: 500 km/h (physics limit for human)
    # Lower limit: 150 km/h (smash definition)
    
    if velocity_kmh > 500:
        return False, f"Speed ({velocity_kmh:.1f} km/h) exceeds realistic human limit"
    
    if velocity_kmh > 350:
        return True, "🌟 Elite player range (350+ km/h)"
    
    if velocity_kmh > 300:
        return True, "⭐ Professional range (300-350 km/h)"
    
    if velocity_kmh > 250:
        return True, "✅ Good level (250-300 km/h)"
    
    if velocity_kmh > 150:
        return True, "👍 Decent smash (150-250 km/h)"
    
    return False, f"Speed ({velocity_kmh:.1f} km/h) too low for a proper smash"

# ============================================================================
# UI COMPONENTS
# ============================================================================

def display_header():
    """Display app header with logo and title"""
    st.title("🏸 Badminton Smash Speed Analyzer")
    st.markdown("**Professional Computer Vision Speed Measurement for Badminton Players**")
    
# ============================================================================
# STEP 0: UPLOAD
# ============================================================================

def step_upload():
    st.header("Step 1: Upload Your Smash Video")
    st.markdown("""
    ### Upload Instructions
    Record a **short video clip of your smash** (2-5 seconds recommended).
    
    - **Camera Position:** Place your phone/camera on a **tripod** positioned **perpendicular (90°)** to your shuttlecock's flight path, at **net height (~1.55m)**.
    - **Reference Object:** Place a **known-distance object** in the **same plane** as your shuttlecock:
        - Measuring tape showing distance in meters
        - Your partner's racket positioned at a known distance
        - Court line markings visible
    - **Frame Rate:** Use **60 fps or higher** if available for smoother tracking
    - **Lighting:** Ensure **bright, even lighting** to avoid motion blur
    """)
    
    # Supported formats
    with st.expander("📖 Supported Video Formats & Requirements"):
        st.markdown("""
        - **Formats:** MP4, AVI, MOV (H.264 codec preferred)
        - **Maximum Size:** 200 MB (file will auto-clean after processing)
        - **Recommended:** 1080p or lower for fastest processing
        - **Processing Time:** ~2-4 seconds per 1 second of video
        """)
    
    # File uploader with progress
    uploaded_file = st.file_uploader("Choose a video file", type=['mp4', 'avi', 'mov'], 
                                     key="video_uploader")
    
    if uploaded_file is not None:
        st.session_state['video_file'] = uploaded_file
        
        # Show file info
        st.info(f"📁 **File uploaded:** `{uploaded_file.name}` ({uploaded_file.size / 1024 / 1024:.2f} MB)")
        
        # Check file size
        file_size_mb = uploaded_file.size / (1024 * 1024)
        if file_size_mb > 200:
            st.error("❌ **Error:** File exceeds 200 MB maximum size. Please upload a shorter clip or lower resolution video.")
            st.session_state['video_file'] = None
        else:
            st.session_state['step'] = 1
    
    if st.session_state['step'] == 1:
        st.rerun()

# ============================================================================
# STEP 1: PROCESS & PREVIEW
# ============================================================================

def step_preview():
    st.header("Step 2: System & Video Preview")
    
    # Show system requirements summary
    with st.expander("📊 System Requirements & Processing Estimate"):
        st.markdown("""
        **Supported Formats:** MP4, AVI, MOV
        **Maximum File Size:** 200 MB
        **Processing Time:** ~2-4 seconds per 1 second of video
        
        **Your Video:**
        """)
        if st.session_state['video_file']:
            file_size_mb = st.session_state['video_file'].size / (1024 * 1024)
            st.info(f"- **File Size:** {file_size_mb:.1f} MB")
    
    # Extract and preview frames
    st.markdown("### Extracting frames from video...")
    
    with st.spinner("Processing video... This may take a few seconds depending on video length."):
        video_bytes = bytearray()
        for chunk in st.session_state['video_file']:
            video_bytes.extend(chunk)
        
        # Save to temp file
        with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as tmp:
            tmp.write(video_bytes)
            video_path = tmp.name
        
        # Extract frames
        video_frames, video_fps = extract_frames(video_path, fps=30, num_frames=100)
        
        # Clean up
        os.unlink(video_path)
        
        if len(video_frames) == 0:
            st.error("❌ Failed to extract frames from video. Please try a different video format.")
            st.session_state['step'] = 0
            return
        
        st.session_state['video_frames'] = video_frames
        st.session_state['video_fps'] = video_fps
        st.session_state['step'] = 2
    
    st.success(f"✅ Frame extraction complete! Processing {len(video_frames)} frames at {video_fps} fps.")
    
    # Preview frames
    st.markdown("**Frame Preview (Scroll to scrub through frames):**")
    
    num_preview_frames = min(50, len(video_frames))
    for i, frame in enumerate(video_frames[:num_preview_frames]):
        with st.container():
            img = Image.fromarray(frame)
            st.image(img, caption=f"Frame {i}", use_container_width=False)
    
    st.markdown("**🔘 Click on any frame above to set as START point for calibration**")

# ============================================================================
# STEP 2: CAMERA POSITIONING GUIDE
# ============================================================================

def step_calibration_setup():
    st.header("Step 3: Camera & Reference Calibration")
    
    with st.expander("📷 Camera Placement Instructions"):
        st.markdown("""
        For accurate speed measurement, camera placement is CRITICAL:
        
        ### 1. Side View (90° to Flight Path)
        ```
          Shuttlecock flight path
                  ↗
                   |
        Your phone  |  <--- Camera perpendicular to motion
        ```
        Place camera on a tripod ~90° from your flight direction.
        
        ### 2. At Net Height (~1.55m)
        Mount camera at badminton net height (1.55m) to capture the full trajectory.
        
        ### 3. In the Same Plane
        Ensure your **reference object** is in the **same 2D plane** as the shuttlecock:
        - If camera is at position X, both shuttlecock and reference must be along the flight path
        - Do NOT place reference object in front or behind the camera
        """)
        
        st.markdown("**Correct vs Incorrect Setup:**")
        
        # Correct setup diagram (text-based)
        st.markdown("""
        ✅ **CORRECT:** Camera positioned at net height, perpendicular to flight path
        ```
        Camera → Shuttlecock trajectory
               |\
               | \
        (net)  |  \
        ```
        """)
        
        # Incorrect setup diagram
        st.markdown("""
        ❌ **WRONG (Perspective distortion):**
        ```
              Camera
                |
        ----------------------
        ```
        This creates perspective distortion → inaccurate speed calculation
        """)
    
    # Calibration section
    st.markdown("""
    ### Set Your Reference Distance
    
    You MUST calibrate using two points in the **same flight path**:
    
    1. Tap **START point** on the frame
    2. Tap **END point** on the same shuttlecock position (different frame)
    3. Enter the **real-world distance** between these two points in meters
    """)
    
    # Calibration points input
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**First Point:**")
        start_x = st.number_input("X Coordinate (px)", value=0, min_value=0, max_value=1920, help="Horizontal position on frame")
        start_y = st.number_input("Y Coordinate (px)", value=0, min_value=0, max_value=1080, help="Vertical position on frame")
    
    with col2:
        st.markdown("**Second Point:**")
        end_x = st.number_input("X Coordinate (px)", value=1920, min_value=0, max_value=1920, help="Horizontal position on frame")
        end_y = st.number_input("Y Coordinate (px)", value=1080, min_value=0, max_value=1080, help="Vertical position on frame")
    
    with col2:
        st.markdown("**Real-World Distance:**")
        distance_m = st.number_input("Distance in Meters", value=5.0, min_value=0.1, max_value=50.0, step=0.1, help="Actual distance in meters (not pixels!)")
    
    # Calculate and display scale
    with col1:
        pixel_dist = math.sqrt((end_x - start_x)**2 + **(end_y - start_y)2)
        scale_mpx = distance_m / pixel_dist if pixel_dist > 0 else 0
        st.metric(label="Scale (m/pixel)", value=f"{scale_mpx:.4f}", delta="Calculated from your points")
    
    st.markdown("""
    **Interpretation:**
    - Scale = `distance_m / pixel_distance`
    - This tells the system how many **real meters each pixel represents**
    - Typical scale: 0.001 - 0.003 m/px (for normal court setup)
    """)
    
    if st.button("✅ Confirm Calibration Points"):
        st.session_state['calibration_points'] = [{
            'point_type': 'start',
            'pixel_x': start_x,
            'pixel_y': start_y,
            'real_value': distance_m
        }, {
            'point_type': 'end',
            'pixel_x': end_x,
            'pixel_y': end_y,
            'real_value': distance_m  # Both points at same real-world position
        }]
        st.session_state['calibration_scale'] = scale_mpx
        st.session_state['step'] = 3
        st.rerun()

# ============================================================================
# STEP 3: TRACKING & SPEED CALCULATION
# ============================================================================

def step_tracking():
    st.header("Step 4: Track & Calculate Speed")
    
    st.markdown("""
    ### Track the Shuttlecock
    
    Your video frames have been extracted. Now:
    
    1. Click **"Track Shuttlecock"** below to detect and track across all frames
    2. Scroll to the **smash start** frame and click **"Set Start Point"**
    3. Scroll to the **smash end** frame and click **"Set End Point"**
    4. Results will be calculated automatically
    """)
    
    # Extract video path for tracking
    with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as tmp:
        video_bytes = bytearray()
        for chunk in st.session_state['video_file']:
            video_bytes.extend(chunk)
        tmp.write(video_bytes)
        video_path = tmp.name
    
    # Track shuttlecock
    st.markdown("**Analyzing shuttlecock color... Tracking frames...**")
    
    with st.spinner("Detecting and tracking shuttlecock..."):
        # Default color: White shuttlecock
        default_color = (240, 240, 240)  # RGB white
        tracker = ShuttlecockTracker(dominant_color=default_color, color_tolerance=50.0)
        
        all_states = []
        for i, frame in enumerate(st.session_state['video_frames']):
            state = tracker.detect_shuttlecock(frame, all_states[-1] if all_states else None)
            if state is not None:
                all_states.append(state)
                # Store for later prediction
            else:
                # Try to predict
                if all_states and len(all_states) > 0:
                    predicted = tracker.predict_next_position(all_states[-1], all_states[-2] if len(all_states) > 1 else None)
                    if predicted:
                        all_states.append(predicted)
        
        st.session_state['shuttlecock_states'] = all_states
        st.success(f"✅ Tracked {len(all_states)} shuttlecock positions!")
    
    # Display tracked points
    st.markdown("**Tracked Points (Click to set start/end):**")
    
    num_display = min(30, len(st.session_state['shuttlecock_states']))
    st.markdown("**Frames (Click any to set start or end):**")
    
    st.columns([0.1, 0.7, 0.2])
    
    with st.container():
        for i, state in enumerate(st.session_state['shuttlecock_states'][:num_display]):
            with st.container():
                img = Image.fromarray(state['frame'])
                st.image(img, caption=f"Frame {state['frame_idx']}: ({state['pixel_x']:.1f}, {state['pixel_y']:.1f})", use_container_width=False)
    
    # Start/End selection buttons
    col_start, col_end = st.columns(2)
    with col_start:
        if st.button("🎯 Set Start Point", key="btn_start"):
            st.session_state['start_pixel'] = st.session_state['shuttlecock_states'][0]
    with col_end:
        if st.button("🏁 Set End Point", key="btn_end"):
            st.session_state['end_pixel'] = st.session_state['shuttlecock_states'][-1]
    
    # Calculate speed
    if st.session_state['start_pixel'] and st.session_state['end_pixel']:
        st.markdown("**Calculating speed...**")
        with st.spinner("Computing velocity..."):
            st.session_state['smash_speed_kmh'], st.session_state['smash_speed_ms'] = calculate_shuttlecock_speed(
                st.session_state['shuttlecock_states'],
                st.session_state['calibration_scale'],
                st.session_state['start_pixel']['frame_idx'],
                st.session_state['end_pixel']['frame_idx']
            )
        st.success("✅ Speed calculation complete!")
        
        # Display results
        display_results()

def display_results():
    st.header("Step 5: Results")
    
    velocity_kmh = st.session_state['smash_speed_kmh']
    velocity_ms = st.session_state['smash_speed_ms']
    
    if velocity_kmh is not None and velocity_ms is not None:
        # Display speed in both units
        st.markdown("""
        <div class='speed-result'>
        <h1>Smash Speed</h1>
        <p class='smash-speed'>{}. {}</p>
        <p><small>Detected from {} frames • Scale: {} m/px</small></p>
        </div>
        """.format(velocity_kmh, velocity_ms, len(st.session_state['shuttlecock_states']), st.session_state['calibration_scale']), 
                 unsafe_allow_html=True)
        
        # Performance rating
        is_valid, reason = validate_speed_range(velocity_kmh)
        with st.expander("💡 Performance Rating"):
            st.markdown(f"**{reason}**")
            st.markdown(f"**Player Level:**")
            if velocity_kmh >= 350:
                st.write("🌟 **Elite Professional** (World-class, e.g., Lee Zii Jia, Viktor Axelsen)")
            elif velocity_kmh >= 300:
                st.write("⭐ **Professional** (Pro tour level)")
            elif velocity_kmh >= 250:
                st.write("✅ **Advanced** (Club/pro club level)")
            elif velocity_kmh >= 200:
                st.write("👍 **Intermediate** (Competitive club player)")
            else:
                st.write("🎯 **Beginner/Advanced** (Good practice)")
    
    # Troubleshooting matrix
    with st.expander("🔧 Troubleshooting Matrix"):
        st.markdown("""
        | Issue | Cause | Fix |
        |-------|-------|-----|
        | Speed > 500 km/h | Calibration line too short, wrong unit, or wrong start/end frames | Re-verify reference distance in meters. Ensure start and end points are on the **same 2D flight path**. Check camera is perpendicular. |
        | Video won't upload | File exceeds 200 MB, unsupported codec/format, or weak signal | Trim clip to **2-5 seconds**, re-export as standard H.264 MP4, AVI, or MOV. Reduce resolution to 1080p or lower. |
        | Calibration points not registering | Tapping outside video canvas or before frame rendering | Wait for **frame preview to load completely**, then tap **directly inside** the image area. |
        | Motion blur / faint tracking | Low shutter speed or low frame rate (24/30 fps) | Record in **60 fps or 120/240 fps slow-motion**, use brighter lighting. |
        | Speed 100-150 km/h | Camera at wrong angle (not 90°) | Reposition camera **perpendicular** to flight path. Place at **net height** (~1.55m). |
        """)

# ============================================================================
# MAIN APP LOGIC
# ============================================================================

def main():
    display_header()
    
    if st.session_state['step'] == 0:
        step_upload()
    elif st.session_state['step'] == 1:
        step_preview()
    elif st.session_state['step'] == 2:
        step_preview()
    elif st.session_state['step'] == 3:
        step_calibration_setup()
    elif st.session_state['step'] == 4:
        step_tracking()
    elif st.session_state['step'] == 5:
        step_tracking()  # Results already displayed

if __name__ == "__main__":
    st.query_params
    main()

    # Reset button
    with st.expander("🔄 Start Over"):
        if st.button("Reset Application", on_click=main):
            st.session_state = {
                'step': 0,
                'video_file': None,
                'video_path': None,
                'video_frames': [],
                'calibration_points': [],
                'shuttlecock_states': [],
                'calibration_scale': None,
                'start_pixel': None,
                'end_pixel': None,
                'smash_speed_kmh': None,
                'smash_speed_ms': None,
                'errors': [],
                'processing_times': {'upload': 0, 'processing': 0, 'calculation': 0}
            }
            st.rerun()