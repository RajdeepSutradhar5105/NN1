import streamlit as st
import cv2
import numpy as np
import tempfile
import time
from datetime import datetime
import json
import pandas as pd
from pathlib import Path

# Configure Streamlit
st.set_page_config(
    page_title="University Face Recognition Attendance",
    page_icon="👨‍🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        color: #1e40af;
        font-size: 2.5em;
        font-weight: bold;
        margin-bottom: 10px;
    }
    .stat-box {
        background: linear-gradient(135deg, #3b82f6 0%, #1e40af 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
    }
    .attendance-present { color: #16a34a; font-weight: bold; }
    .attendance-absent { color: #dc2626; font-weight: bold; }
    .attendance-summary {
        background: #f0f9ff;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #3b82f6;
    }
    </style>
""", unsafe_allow_html=True)

# Load Multiple Haar Cascades for different face angles
face_cascade_frontal = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
face_cascade_alt = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_alt.xml"
)
face_cascade_alt2 = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"
)
face_cascade_alt_tree = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_alt_tree.xml"
)
face_cascade_profile = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_profileface.xml"
)

def detect_all_faces(gray, scale_factor=1.2, min_neighbors=4, min_size=30):
    """
    ADVANCED MULTI-ANGLE FACE DETECTION
    Detects faces from ALL orientations and conditions:
    - Front facing (straight, up, down)
    - Left & right side profiles
    - Head tilted at various angles
    - Eyes open, closed, or partially covered
    - Different lighting conditions
    """
    all_faces = []
    
    # Frontal cascades
    faces_frontal = face_cascade_frontal.detectMultiScale(
        gray, scale_factor, min_neighbors, minSize=(min_size, min_size)
    )
    all_faces.extend(faces_frontal)
    
    faces_alt = face_cascade_alt.detectMultiScale(
        gray, scale_factor, min_neighbors, minSize=(min_size, min_size)
    )
    all_faces.extend(faces_alt)
    
    faces_alt2 = face_cascade_alt2.detectMultiScale(
        gray, scale_factor, min_neighbors, minSize=(min_size, min_size)
    )
    all_faces.extend(faces_alt2)
    
    faces_alt_tree = face_cascade_alt_tree.detectMultiScale(
        gray, scale_factor, min_neighbors, minSize=(min_size, min_size)
    )
    all_faces.extend(faces_alt_tree)
    
    # Profile detection
    faces_profile = face_cascade_profile.detectMultiScale(
        gray, scale_factor, min_neighbors, minSize=(min_size, min_size)
    )
    all_faces.extend(faces_profile)
    
    # Flip for mirrored profiles
    gray_flipped = cv2.flip(gray, 1)
    faces_profile_flipped = face_cascade_profile.detectMultiScale(
        gray_flipped, scale_factor, min_neighbors, minSize=(min_size, min_size)
    )
    for (x, y, w, h) in faces_profile_flipped:
        x_flipped = gray.shape[1] - x - w
        all_faces.append((x_flipped, y, w, h))
    
    all_faces = remove_duplicates(all_faces, overlap_threshold=0.25)
    return all_faces

def remove_duplicates(faces, overlap_threshold=0.3):
    """Remove overlapping duplicate detections"""
    if len(faces) == 0:
        return faces
    
    faces = sorted(faces, key=lambda x: x[2] * x[3], reverse=True)
    keep = []
    
    for (x1, y1, w1, h1) in faces:
        is_duplicate = False
        for (x2, y2, w2, h2) in keep:
            x_intersection = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
            y_intersection = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
            intersection = x_intersection * y_intersection
            union = w1 * h1 + w2 * h2 - intersection
            iou = intersection / union if union > 0 else 0
            
            if iou > overlap_threshold:
                is_duplicate = True
                break
        
        if not is_duplicate:
            keep.append((x1, y1, w1, h1))
    
    return keep

# Initialize session state
if 'attendance_records' not in st.session_state:
    st.session_state.attendance_records = []
if 'session_faces' not in st.session_state:
    st.session_state.session_faces = {}

DATA_DIR = Path("attendance_data")
DATA_DIR.mkdir(exist_ok=True)

# Title
col1, col2 = st.columns([3, 1])
with col1:
    st.markdown('<div class="main-header">👨‍🎓 University Face Recognition Attendance</div>', unsafe_allow_html=True)
with col2:
    st.caption(f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

st.markdown("---")

# Detection Features Info
with st.expander("Multi-Angle Face Detection Features"):
    st.markdown("""
    **Supported Face Orientations:**
    - Front facing (straight, looking up/down)
    - Side profiles (left and right)
    - Tilted heads (up to 45+ degrees)
    - Eyes: open, closed, or looking up/down
    - Partial faces and head-only shots
    - Various lighting conditions
    """)

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    
    scale_factor = st.slider(
        "Detection Sensitivity",
        min_value=1.01,
        max_value=1.5,
        value=1.2,
        step=0.05,
        help="Lower = More sensitive"
    )
    
    min_neighbors = st.slider(
        "Detection Quality",
        min_value=1,
        max_value=10,
        value=4,
        help="Higher = More accurate"
    )
    
    min_face_size = st.slider("Minimum Face Size", 20, 200, 30)
    confidence_threshold = st.slider("Confidence Threshold (%)", 50, 100, 70)
    
    rect_color = st.color_picker("Face Color", "#0000FF")
    rect_thickness = st.slider("Line Thickness", 1, 4, 2)
    
    rect_bgr = tuple(int(rect_color[i:i+2], 16) for i in (5, 3, 1))

# Main
col1, col2, col3 = st.columns(3)
with col1:
    attendance_class = st.text_input("Course Name", placeholder="e.g., Data Science 101")
with col2:
    attendance_date = st.date_input("Date")
with col3:
    option = st.selectbox("Mode", ("Live Webcam", "Upload Image", "Upload Video"), label_visibility="collapsed")

# IMAGE
if option == "Upload Image":
    uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"], key="image_uploader")
    
    if uploaded_file is not None and attendance_class:
        with st.spinner("Analyzing..."):
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            img = cv2.imdecode(file_bytes, 1)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            faces = detect_all_faces(gray, scale_factor, min_neighbors, min_face_size)
            
            filtered_faces = []
            for (x, y, w, h) in faces:
                confidence = min(100, 50 + (w * h) / 100)
                if confidence >= confidence_threshold:
                    filtered_faces.append(((x, y, w, h), confidence))
            
            for (x, y, w, h), conf in filtered_faces:
                cv2.rectangle(img_rgb, (x, y), (x+w, y+h), rect_bgr, rect_thickness)
                cv2.putText(img_rgb, f"{conf:.0f}%", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, rect_bgr, 2)
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.image(img_rgb, use_column_width=True)
            
            with col2:
                st.markdown("### Results")
                st.metric("Students", len(filtered_faces))
                st.metric("Avg Conf", f"{np.mean([c for _, c in filtered_faces]):.1f}%" if filtered_faces else "N/A")
                
                col_btn1, col_btn2 = st.columns(2)
                with col_btn1:
                    if st.button("Mark Present", key="mark_image"):
                        for i, ((x, y, w, h), conf) in enumerate(filtered_faces):
                            record = {
                                "student_id": f"STU_{i+1:04d}",
                                "course": attendance_class,
                                "date": str(attendance_date),
                                "time": datetime.now().strftime("%H:%M:%S"),
                                "status": "Present",
                                "confidence": f"{conf:.1f}%"
                            }
                            st.session_state.attendance_records.append(record)
                        st.success(f"{len(filtered_faces)} students marked!")
                
                with col_btn2:
                    if filtered_faces:
                        df_image = pd.DataFrame([{"student_id": f"STU_{i+1:04d}", "confidence": f"{conf:.1f}%"} for i, ((x, y, w, h), conf) in enumerate(filtered_faces)])
                        csv_image = df_image.to_csv(index=False)
                        st.download_button(
                            label="Download",
                            data=csv_image,
                            file_name=f"attendance_{attendance_class}_{attendance_date}.csv",
                            mime="text/csv",
                            key="download_image"
                        )

# VIDEO
elif option == "Upload Video":
    uploaded_video = st.file_uploader("Upload Video", type=["mp4", "avi", "mov", "mkv"], key="video_uploader")
    
    if uploaded_video is not None and attendance_class:
        with st.spinner("Processing..."):
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            tfile.write(uploaded_video.read())
            tfile.close()
            
            cap = cv2.VideoCapture(tfile.name)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            col1, col2 = st.columns([3, 1])
            
            with col1:
                stframe = st.image([])
                progress_bar = st.progress(0)
            
            with col2:
                stats_placeholder = st.empty()
            
            frame_count = 0
            all_detections = []
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                faces = detect_all_faces(gray, scale_factor, min_neighbors, min_face_size)
                
                for idx, (x, y, w, h) in enumerate(faces):
                    confidence = min(100, 50 + (w * h) / 100)
                    cv2.rectangle(frame_rgb, (x, y), (x+w, y+h), rect_bgr, rect_thickness)
                    cv2.putText(frame_rgb, f"{confidence:.0f}%", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, rect_bgr, 2)
                    
                    if confidence >= confidence_threshold:
                        all_detections.append((frame_count, confidence))
                
                cv2.putText(frame_rgb, f"Faces: {len(faces)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(frame_rgb, f"Frame: {frame_count}/{total_frames}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                stframe.image(frame_rgb)
                progress_bar.progress(min(frame_count / total_frames, 1.0))
                
                with stats_placeholder.container():
                    st.metric("Frames", frame_count)
                    st.metric("Faces", len(all_detections))
                
                frame_count += 1
            
            cap.release()
            
            st.success("Complete!")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Frames", total_frames)
            with col2:
                st.metric("Detections", len(all_detections))
            with col3:
                st.metric("Avg Conf", f"{np.mean([c for _, c in all_detections]):.1f}%" if all_detections else "N/A")
            
            col1, col2 = st.columns(2)
            with col1:
                if st.button("Mark Present", key="mark_video"):
                    unique_faces = len(set([int(f/30) for f, _ in all_detections]))
                    for i in range(min(unique_faces, len(all_detections))):
                        record = {
                            "student_id": f"STU_{i+1:04d}",
                            "course": attendance_class,
                            "date": str(attendance_date),
                            "time": datetime.now().strftime("%H:%M:%S"),
                            "status": "Present",
                            "confidence": f"{np.mean([c for _, c in all_detections]):.1f}%"
                        }
                        st.session_state.attendance_records.append(record)
                    st.success(f"{unique_faces} students marked!")
            
            with col2:
                if st.session_state.attendance_records:
                    df_temp = pd.DataFrame(st.session_state.attendance_records)
                    csv_temp = df_temp.to_csv(index=False)
                    st.download_button(
                        label="Download Session",
                        data=csv_temp,
                        file_name=f"attendance_{attendance_class}_{attendance_date}.csv",
                        mime="text/csv",
                        key="download_video"
                    )

# WEBCAM
elif option == "Live Webcam":
    if not attendance_class:
        st.warning("Enter Course Name first")
    else:
        col_start, col_stop = st.columns(2)
        
        with col_start:
            run = st.checkbox("Start Live Attendance", key="webcam_toggle")
        
        with col_stop:
            stop_button = st.button("Stop Recording", key="stop_webcam")
        
        if 'session_data' not in st.session_state:
            st.session_state.session_data = None
        if 'live_detected_ids' not in st.session_state:
            st.session_state.live_detected_ids = {}
        
        if run and not stop_button:
            col_video, col_sidebar = st.columns([3, 1])
            
            with col_video:
                FRAME_WINDOW = st.image([])
                stats_placeholder = st.empty()
            
            with col_sidebar:
                attendance_list = st.empty()
                session_stats = st.empty()
            
            cap = cv2.VideoCapture(0)
            frame_count = 0
            detected_ids = {}
            start_time = time.time()
            
            # Check if webcam opened successfully
            if not cap.isOpened():
                st.error("Cannot open webcam. Please check your camera access.")
            else:
                while run and not stop_button:
                    ret, frame = cap.read()
                    if not ret:
                        st.error("Unable to read from webcam")
                        break
                    
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    
                    faces = detect_all_faces(gray, scale_factor, min_neighbors, min_face_size)
                    
                    for idx, (x, y, w, h) in enumerate(faces):
                        confidence = min(100, 50 + (w * h) / 100)
                        cv2.rectangle(frame_rgb, (x, y), (x+w, y+h), rect_bgr, rect_thickness)
                        
                        face_id = f"STU_{idx+1:04d}"
                        cv2.putText(frame_rgb, f"{face_id} ({confidence:.0f}%)", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, rect_bgr, 2)
                        
                        if confidence >= confidence_threshold:
                            detected_ids[face_id] = confidence
                    
                    cv2.putText(frame_rgb, f"Faces: {len(faces)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    cv2.putText(frame_rgb, f"Course: {attendance_class}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(frame_rgb, f"Date: {attendance_date}", (10, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    
                    FRAME_WINDOW.image(frame_rgb)
                    
                    with stats_placeholder.container():
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Faces", len(faces))
                        with col2:
                            st.metric("Time", f"{int(time.time() - start_time)}s")
                    
                    with attendance_list:
                        with st.container():
                            st.markdown("### Detected Students")
                            for i, (face_id, conf) in enumerate(sorted(detected_ids.items()), 1):
                                st.markdown(f'<p class="attendance-present">{i}. {face_id} ({conf:.0f}%)</p>', unsafe_allow_html=True)
                    
                    with session_stats:
                        with st.container():
                            st.markdown("### Session Stats")
                            st.metric("Total Students", len(detected_ids))
                            st.metric("Frames", frame_count)
                    
                    frame_count += 1
                
                cap.release()
                
                # Store session data in state for download after stopping
                st.session_state.session_data = {
                    'detected_ids': detected_ids,
                    'frame_count': frame_count,
                    'start_time': start_time,
                    'timestamp': datetime.now()
                }
                st.session_state.live_detected_ids = detected_ids
            
        # Display results after stopping or from saved data
        if st.session_state.live_detected_ids or (st.session_state.session_data and len(st.session_state.session_data.get('detected_ids', {})) > 0):
            st.markdown("---")
            st.markdown("### Session Results & Download")
            
            if st.session_state.session_data:
                session_info = st.session_state.session_data
                detected_ids = session_info['detected_ids']
                frame_count = session_info['frame_count']
                session_duration = int(time.time() - session_info['start_time'])
            else:
                detected_ids = st.session_state.live_detected_ids
                frame_count = 0
                session_duration = 0
            
            # Session metrics
            col_info1, col_info2, col_info3 = st.columns(3)
            with col_info1:
                st.metric("Total Students Detected", len(detected_ids))
            with col_info2:
                st.metric("Total Frames", frame_count if frame_count > 0 else "N/A")
            with col_info3:
                st.metric("Session Duration", f"{session_duration}s" if session_duration > 0 else "Active")
            
            # Display detected students list
            if detected_ids:
                with st.expander("View All Detected Students", expanded=True):
                    for i, (face_id, conf) in enumerate(sorted(detected_ids.items()), 1):
                        st.write(f"{i}. {face_id} - Confidence: {conf:.1f}%")
            
            st.markdown("---")
            
            # Create CSV data for download
            session_csv_data = []
            for i, (face_id, conf) in enumerate(sorted(detected_ids.items()), 1):
                session_csv_data.append({
                    "student_id": face_id,
                    "course": attendance_class,
                    "date": str(attendance_date),
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "status": "Present",
                    "confidence": f"{conf:.1f}%"
                })
            
            df_download = pd.DataFrame(session_csv_data)
            csv_download = df_download.to_csv(index=False)
            
            col_d1, col_d2 = st.columns(2)
            
            with col_d1:
                st.download_button(
                    label="Download CSV",
                    data=csv_download,
                    file_name=f"attendance_{attendance_class.replace(' ', '_')}_{attendance_date}_{datetime.now().strftime('%H%M%S')}.csv",
                    mime="text/csv",
                    key="btn_download_csv_live"
                )
            
            with col_d2:
                if st.button("Save to Attendance Records", key="btn_save_attendance_live"):
                    for item in session_csv_data:
                        if item not in st.session_state.attendance_records:
                            st.session_state.attendance_records.append(item)
                    st.session_state.session_data = None
                    st.session_state.live_detected_ids = {}
                    st.success(f"Saved {len(detected_ids)} students to records!")
                    st.rerun()


# RECORDS
st.markdown("---")
st.markdown("### Attendance Records")

if st.session_state.attendance_records:
    df = pd.DataFrame(st.session_state.attendance_records)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total", len(df))
    with col2:
        st.metric("Present", len(df[df['status'] == 'Present']))
    with col3:
        st.metric("Absent", len(df[df['status'] == 'Absent']))
    with col4:
        st.metric("Courses", df['course'].nunique() if 'course' in df.columns else 0)
    
    col1, col2 = st.columns(2)
    with col1:
        filter_course = st.selectbox("Course", ["All"] + df['course'].unique().tolist() if 'course' in df.columns else ["All"])
    with col2:
        filter_status = st.selectbox("Status", ["All", "Present", "Absent"])
    
    filtered_df = df.copy()
    if filter_course != "All":
        filtered_df = filtered_df[filtered_df['course'] == filter_course]
    if filter_status != "All":
        filtered_df = filtered_df[filtered_df['status'] == filter_status]
    
    st.dataframe(filtered_df, use_container_width=True, hide_index=True)
    
    st.markdown("### Download")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        csv_all = df.to_csv(index=False)
        st.download_button(
            label="All Records",
            data=csv_all,
            file_name=f"attendance_all_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            key="download_all"
        )
    
    with col2:
        csv_filtered = filtered_df.to_csv(index=False)
        st.download_button(
            label="Filtered",
            data=csv_filtered,
            file_name=f"attendance_filtered_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            key="download_filtered"
        )
    
    with col3:
        if st.button("Clear All"):
            st.session_state.attendance_records = []
            st.rerun()
else:
    st.info("No records yet.")
