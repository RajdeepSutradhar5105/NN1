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
    .mode-tab {
        padding: 10px 20px;
        margin: 5px;
        border-radius: 5px;
        background: #e0e7ff;
        border: 2px solid #3b82f6;
        cursor: pointer;
    }
    </style>
""", unsafe_allow_html=True)

# Load Haar Cascades
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Initialize session state
if 'attendance_records' not in st.session_state:
    st.session_state.attendance_records = []
if 'session_faces' not in st.session_state:
    st.session_state.session_faces = {}

# Create data directory
DATA_DIR = Path("attendance_data")
DATA_DIR.mkdir(exist_ok=True)

# Title and Description
col1, col2 = st.columns([3, 1])
with col1:
    st.markdown('<div class="main-header">👨‍🎓 University Face Recognition Attendance</div>', unsafe_allow_html=True)
with col2:
    st.caption(f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

st.markdown("---")

# Sidebar Configuration
with st.sidebar:
    st.header("⚙️ Attendance Settings")
    
    # Detection Parameters
    scale_factor = st.slider(
        "Detection Sensitivity",
        min_value=1.01,
        max_value=1.5,
        value=1.2,
        step=0.05,
        help="Lower = More sensitive, Higher = Less sensitive"
    )
    
    min_neighbors = st.slider(
        "Detection Quality",
        min_value=1,
        max_value=10,
        value=4,
        help="Higher value = More accurate detections"
    )
    
    # Attendance Options
    st.subheader("Attendance Options")
    min_face_size = st.slider("Minimum Face Size (pixels)", 20, 200, 30)
    confidence_threshold = st.slider("Confidence Threshold (%)", 50, 100, 70)
    
    # Display Options
    st.subheader("Display Options")
    rect_color = st.color_picker("Face Rectangle Color", "#0000FF")
    rect_thickness = st.slider("Rectangle Thickness", 1, 4, 2)
    
    # Convert color hex to BGR
    rect_bgr = tuple(int(rect_color[i:i+2], 16) for i in (5, 3, 1))

# Main Content Area
col1, col2, col3 = st.columns(3)
with col1:
    attendance_class = st.text_input("Course/Subject Name", placeholder="e.g., Data Science 101")
with col2:
    attendance_date = st.date_input("Attendance Date")
with col3:
    option = st.selectbox(
        "Select Mode",
        ("Live Webcam", "Upload Image", "Upload Video"),
        label_visibility="collapsed"
    )

# ============ IMAGE UPLOAD ============
if option == "Upload Image":
    uploaded_file = st.file_uploader(
        "Upload Lecture Hall Image (Group Photo)",
        type=["jpg", "jpeg", "png"],
        key="image_uploader"
    )
    
    if uploaded_file is not None and attendance_class:
        with st.spinner("Analyzing image..."):
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            img = cv2.imdecode(file_bytes, 1)
            
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Detect faces with size filter
            faces = face_cascade.detectMultiScale(gray, scale_factor, min_neighbors, minSize=(min_face_size, min_face_size))
            
            # Filter faces by quality
            filtered_faces = []
            for (x, y, w, h) in faces:
                confidence = min(100, 50 + (w * h) / 100)
                if confidence >= confidence_threshold:
                    filtered_faces.append(((x, y, w, h), confidence))
            
            # Draw detections
            for (x, y, w, h), conf in filtered_faces:
                cv2.rectangle(img_rgb, (x, y), (x+w, y+h), rect_bgr, rect_thickness)
                cv2.putText(img_rgb, f"{conf:.0f}%", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, rect_bgr, 2)
            
            # Display results
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.image(img_rgb, use_column_width=True)
            
            with col2:
                st.markdown("### Analysis Results")
                st.metric("Students Detected", len(filtered_faces))
                st.metric("Avg Confidence", f"{np.mean([c for _, c in filtered_faces]):.1f}%" if filtered_faces else "N/A")
                
                col_btn1, col_btn2 = st.columns(2)
                with col_btn1:
                    if st.button("Mark All Present", key="mark_image"):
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
                        st.success(f"✅ {len(filtered_faces)} students marked Present!")
                
                with col_btn2:
                    if filtered_faces:
                        df_image = pd.DataFrame([{"student_id": f"STU_{i+1:04d}", "confidence": f"{conf:.1f}%", "course": attendance_class, "date": str(attendance_date)} for i, ((x, y, w, h), conf) in enumerate(filtered_faces)])
                        csv_image = df_image.to_csv(index=False)
                        st.download_button(
                            label="Download Results",
                            data=csv_image,
                            file_name=f"attendance_{attendance_class}_{attendance_date}.csv",
                            mime="text/csv",
                            key="download_image"
                        )
                
                st.caption(f"Processed: {datetime.now().strftime('%H:%M:%S')}")

# ============ VIDEO UPLOAD ============
elif option == "Upload Video":
    uploaded_video = st.file_uploader(
        "Upload Lecture Recording",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_uploader"
    )
    
    if uploaded_video is not None and attendance_class:
        with st.spinner("Processing video..."):
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            tfile.write(uploaded_video.read())
            tfile.close()
            
            cap = cv2.VideoCapture(tfile.name)
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            col1, col2 = st.columns([3, 1])
            
            with col1:
                stframe = st.image([])
                progress_bar = st.progress(0)
            
            with col2:
                stats_placeholder = st.empty()
            
            frame_count = 0
            detected_faces = set()
            all_detections = []
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                faces = face_cascade.detectMultiScale(
                    gray, 
                    scale_factor, 
                    min_neighbors,
                    minSize=(min_face_size, min_face_size)
                )
                
                # Draw detections
                for idx, (x, y, w, h) in enumerate(faces):
                    confidence = min(100, 50 + (w * h) / 100)
                    cv2.rectangle(frame_rgb, (x, y), (x+w, y+h), rect_bgr, rect_thickness)
                    cv2.putText(frame_rgb, f"{confidence:.0f}%", (x, y-5), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, rect_bgr, 2)
                    
                    if confidence >= confidence_threshold:
                        all_detections.append((frame_count, confidence))
                
                # Add info
                cv2.putText(frame_rgb, f"Faces: {len(faces)}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(frame_rgb, f"Frame: {frame_count}/{total_frames}", (10, 70), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame_rgb, f"Course: {attendance_class}", (10, 105), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                stframe.image(frame_rgb)
                progress_bar.progress(min(frame_count / total_frames, 1.0))
                
                with stats_placeholder.container():
                    st.metric("Frames Processed", frame_count)
                    st.metric("Faces Found", len(all_detections))
                
                frame_count += 1
            
            cap.release()
            
            # Display results
            st.success("Video processing complete!")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Frames", total_frames)
            with col2:
                st.metric("Total Detections", len(all_detections))
            with col3:
                st.metric("Average Confidence", f"{np.mean([c for _, c in all_detections]):.1f}%" if all_detections else "N/A")
            
            # Save detections
            col1, col2 = st.columns(2)
            with col1:
                if st.button("Mark Detected Students Present", key="mark_video"):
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
                    st.success(f"✅ {unique_faces} students marked Present!")
            
            with col2:
                if st.session_state.attendance_records:
                    df_temp = pd.DataFrame(st.session_state.attendance_records)
                    csv_temp = df_temp.to_csv(index=False)
                    st.download_button(
                        label="Download Current Session",
                        data=csv_temp,
                        file_name=f"attendance_{attendance_class}_{attendance_date}.csv",
                        mime="text/csv",
                        key="download_video"
                    )

# ============ LIVE WEBCAM ============
elif option == "Live Webcam":
    if not attendance_class:
        st.warning("Please enter Course Name first")
    else:
        run = st.checkbox("Start Live Attendance", key="webcam_toggle")
        
        if run:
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
            
            while run:
                ret, frame = cap.read()
                if not ret:
                    st.error("Unable to access webcam")
                    break
                
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                faces = face_cascade.detectMultiScale(
                    gray, 
                    scale_factor, 
                    min_neighbors,
                    minSize=(min_face_size, min_face_size)
                )
                
                for idx, (x, y, w, h) in enumerate(faces):
                    confidence = min(100, 50 + (w * h) / 100)
                    cv2.rectangle(frame_rgb, (x, y), (x+w, y+h), rect_bgr, rect_thickness)
                    
                    face_id = f"STU_{idx+1:04d}"
                    cv2.putText(frame_rgb, f"{face_id} ({confidence:.0f}%)", (x, y-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, rect_bgr, 2)
                    
                    if confidence >= confidence_threshold:
                        detected_ids[face_id] = confidence
                
                cv2.putText(frame_rgb, f"Faces: {len(faces)}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(frame_rgb, f"Course: {attendance_class}", (10, 70), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame_rgb, f"Date: {attendance_date}", (10, 105), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                FRAME_WINDOW.image(frame_rgb)
                
                with stats_placeholder.container():
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Faces in Frame", len(faces))
                    with col2:
                        st.metric("Elapsed Time", f"{int(time.time() - start_time)}s")
                
                with attendance_list:
                    with st.container():
                        st.markdown("### Detected Students")
                        for i, (face_id, conf) in enumerate(sorted(detected_ids.items()), 1):
                            st.markdown(f'<p class="attendance-present">{i}. {face_id} ({conf:.0f}%)</p>', unsafe_allow_html=True)
                
                with session_stats:
                    with st.container():
                        st.markdown("### Session Stats")
                        st.metric("Unique Students", len(detected_ids))
                        st.metric("Frames", frame_count)
                
                frame_count += 1
            
            cap.release()
            
            # Save attendance
            if st.button("Save and Export Attendance", key="save_webcam"):
                for i, (face_id, conf) in enumerate(sorted(detected_ids.items()), 1):
                    record = {
                        "student_id": face_id,
                        "course": attendance_class,
                        "date": str(attendance_date),
                        "time": datetime.now().strftime("%H:%M:%S"),
                        "status": "Present",
                        "confidence": f"{conf:.1f}%"
                    }
                    st.session_state.attendance_records.append(record)
                st.success(f"{len(detected_ids)} students marked Present!")
        
        # Display export section after session
        if len(st.session_state.attendance_records) > 0:
            st.markdown("---")
            st.markdown("### Download Attendance Report")
            
            df_export = pd.DataFrame(st.session_state.attendance_records)
            csv_export = df_export.to_csv(index=False)
            
            st.download_button(
                label="Download Attendance CSV",
                data=csv_export,
                file_name=f"attendance_{attendance_class}_{attendance_date}.csv",
                mime="text/csv",
                key="download_webcam"
            )
            
            # Display preview
            st.markdown("### Preview")
            st.dataframe(df_export, use_container_width=True, hide_index=True)

# ============ ATTENDANCE RECORDS ============
st.markdown("---")
st.markdown("### 📋 Attendance Records")

if st.session_state.attendance_records:
    # Create DataFrame
    df = pd.DataFrame(st.session_state.attendance_records)
    
    # Display summary
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Records", len(df))
    with col2:
        present_count = len(df[df['status'] == 'Present'])
        st.metric("Present", present_count)
    with col3:
        absent_count = len(df[df['status'] == 'Absent'])
        st.metric("Absent", absent_count)
    with col4:
        st.metric("Courses", df['course'].nunique() if 'course' in df.columns else 0)
    
    # Filter options
    col1, col2 = st.columns(2)
    with col1:
        filter_course = st.selectbox("Filter by Course", ["All"] + df['course'].unique().tolist() if 'course' in df.columns else ["All"])
    with col2:
        filter_status = st.selectbox("Filter by Status", ["All", "Present", "Absent"])
    
    # Apply filters
    filtered_df = df.copy()
    if filter_course != "All":
        filtered_df = filtered_df[filtered_df['course'] == filter_course]
    if filter_status != "All":
        filtered_df = filtered_df[filtered_df['status'] == filter_status]
    
    # Display table
    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "student_id": st.column_config.TextColumn("Student ID", width="medium"),
            "course": st.column_config.TextColumn("Course", width="medium"),
            "date": st.column_config.TextColumn("Date", width="medium"),
            "time": st.column_config.TextColumn("Time", width="medium"),
            "status": st.column_config.TextColumn("Status", width="medium"),
            "confidence": st.column_config.TextColumn("Confidence", width="small"),
        }
    )
    
    # Export options
    st.markdown("### Download Records")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Export all records
        csv_all = df.to_csv(index=False)
        st.download_button(
            label="Download All Records",
            data=csv_all,
            file_name=f"attendance_all_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            key="download_all"
        )
    
    with col2:
        # Export filtered records
        csv_filtered = filtered_df.to_csv(index=False)
        st.download_button(
            label="Download Filtered Records",
            data=csv_filtered,
            file_name=f"attendance_filtered_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            key="download_filtered"
        )
    
    with col3:
        # Print stats
        st.metric("Filtered Records", len(filtered_df))
    
    # Clear records
    st.markdown("### Manage Records")
    if st.button("Clear All Records"):
        st.session_state.attendance_records = []
        st.success("Records cleared!")
        st.rerun()
else:
    st.info("📭 No attendance records yet. Start a session to create records.")

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; font-size: 0.9em;'>
Tips: 
- Use Live Webcam for real-time attendance during lectures
- Upload Image for processing group photos
- Upload Video for analyzing recorded lectures
- Ensure good lighting for accurate detection
<br/>
University Face Recognition Attendance System | Powered by OpenCV & Streamlit
</div>
""", unsafe_allow_html=True)
