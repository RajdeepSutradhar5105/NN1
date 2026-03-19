import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from io import StringIO
import time

# Set matplotlib backend
matplotlib.use('Agg')

# Page configuration
st.set_page_config(
    page_title="Neural Trainer Pro",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styling with animations and decorations
st.markdown("""
<style>
    * {
        margin: 0;
        padding: 0;
        box-sizing: border-box;
    }
    
    @keyframes gradient-shift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    @keyframes glow-pulse {
        0%, 100% { box-shadow: 0 0 20px rgba(100, 180, 255, 0.3), 0 5px 20px rgba(0, 0, 0, 0.3); }
        50% { box-shadow: 0 0 40px rgba(100, 180, 255, 0.5), 0 5px 30px rgba(0, 0, 0, 0.4); }
    }
    
    @keyframes slide-in {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    @keyframes float-animation {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-10px); }
    }
    
    body {
        background: #000000;
        color: #f5f5f5;
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', sans-serif;
    }
    
    .main {
        background: #000000 !important;
        color: #f5f5f5;
    }
    
    .stApp {
        background: #000000 !important;
    }
    
    /* Dark theme text adjustments */
    .stMarkdown p {
        color: #f5f5f5;
    }
    
    /* Header Styling */
    .header-container {
        background: #1a1a1a;
        padding: 50px 30px;
        border-radius: 20px;
        margin-bottom: 40px;
        box-shadow: 0 20px 60px rgba(255, 255, 255, 0.08), inset 0 1px 0 rgba(255, 255, 255, 0.15);
        border: 2px solid rgba(255, 255, 255, 0.15);
        position: relative;
        overflow: hidden;
    }
    
    .header-container::before {
        content: '';
        position: absolute;
        top: -50%;
        right: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(255, 255, 255, 0.05) 1px, transparent 1px);
        background-size: 50px 50px;
        pointer-events: none;
    }
    
    .header-container h1 {
        color: #ffffff;
        font-size: 3.2em;
        font-weight: 800;
        text-align: center;
        margin: 0;
        text-shadow: 0 4px 20px rgba(0, 0, 0, 0.6);
        letter-spacing: 2px;
        position: relative;
        z-index: 1;
    }
    
    .header-container p {
        color: rgba(255, 255, 255, 0.8);
        text-align: center;
        font-size: 1.2em;
        margin-top: 12px;
        position: relative;
        z-index: 1;
        font-weight: 300;
    }
    
    /* Card Styling */
    .card {
        background: #1a1a1a;
        padding: 32px;
        border-radius: 16px;
        border: 1.5px solid rgba(255, 255, 255, 0.1);
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.08);
        margin: 20px 0;
        animation: slide-in 0.6s ease-out;
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
    }
    
    .card:hover {
        border-color: rgba(255, 255, 255, 0.25);
        box-shadow: 0 15px 50px rgba(255, 255, 255, 0.1), inset 0 1px 0 rgba(255, 255, 255, 0.12);
        transform: translateY(-4px);
    }
    
    .card h2 {
        color: #ffffff;
        font-size: 1.7em;
        margin-bottom: 12px;
        font-weight: 700;
        letter-spacing: 0.3px;
    }
    
    .card h3 {
        color: #e0e0e0;
        font-size: 1.25em;
        margin: 18px 0 10px 0;
        font-weight: 600;
    }
    
    /* Metric Styling */
    .metric-container {
        display: flex;
        gap: 20px;
        flex-wrap: wrap;
        margin: 25px 0;
    }
    
    .metric-box {
        background: #242424;
        padding: 28px;
        border-radius: 14px;
        flex: 1;
        min-width: 220px;
        border: 1.5px solid rgba(255, 255, 255, 0.15);
        text-align: center;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.4), inset 0 1px 0 rgba(255, 255, 255, 0.08);
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
    }
    
    .metric-box:hover {
        transform: translateY(-6px) scale(1.02);
        border-color: rgba(255, 255, 255, 0.35);
        box-shadow: 0 12px 40px rgba(255, 255, 255, 0.12), inset 0 1px 0 rgba(255, 255, 255, 0.1);
    }
    
    .metric-box .metric-label {
        color: #a0a0a0;
        font-size: 0.8em;
        text-transform: uppercase;
        letter-spacing: 1.8px;
        margin-bottom: 12px;
        font-weight: 700;
        opacity: 0.9;
    }
    
    .metric-box .metric-value {
        color: #ffffff;
        font-size: 2.4em;
        font-weight: 800;
        text-shadow: 0 0 20px rgba(255, 255, 255, 0.1);
        font-family: 'Courier New', monospace;
    }
    
    /* Button Styling */
    .stButton > button {
        background: #2d2d2d;
        color: #ffffff;
        border: 1.5px solid rgba(255, 255, 255, 0.3);
        padding: 16px 36px;
        border-radius: 11px;
        font-weight: 700;
        font-size: 1.08em;
        cursor: pointer;
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.5), 0 0 25px rgba(255, 255, 255, 0.08);
        width: 100%;
        letter-spacing: 0.6px;
        text-transform: uppercase;
    }
    
    .stButton > button:hover {
        background: #3d3d3d;
        box-shadow: 0 12px 40px rgba(255, 255, 255, 0.15), 0 0 40px rgba(255, 255, 255, 0.1);
        transform: translateY(-4px);
        border-color: rgba(255, 255, 255, 0.6);
    }
    
    .stButton > button:active {
        transform: translateY(-2px);
    }
    
    /* Slider Styling */
    .stSlider {
        padding: 15px 0;
    }
    
    .stSlider > div > div > div {
        color: #64b4ff;
    }
    
    /* Text Input */
    .stNumberInput input, .stTextInput input {
        background: #242424 !important;
        color: #f5f5f5 !important;
        border: 1.5px solid rgba(255, 255, 255, 0.15) !important;
        border-radius: 9px !important;
        padding: 13px !important;
        font-size: 1em !important;
        transition: all 0.4s ease !important;
    }
    
    .stNumberInput input:focus, .stTextInput input:focus {
        border-color: rgba(255, 255, 255, 0.4) !important;
        box-shadow: 0 0 25px rgba(255, 255, 255, 0.15) !important;
        background: #2d2d2d !important;
    }
    
    /* Success/Warning Messages */
    .stSuccess {
        background: #1a3a2a;
        border: 1.5px solid #4ade80;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 8px 25px rgba(74, 222, 128, 0.2);
        animation: slide-in 0.5s ease-out;
        color: #c6f6d5;
    }
    
    .stWarning {
        background: #3a3a1a;
        border: 1.5px solid #fbbf24;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 8px 25px rgba(251, 191, 36, 0.2);
        animation: slide-in 0.5s ease-out;
        color: #fef3c7;
    }
    
    .stInfo {
        background: #1a2a3a;
        border: 1.5px solid #888888;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 8px 25px rgba(255, 255, 255, 0.1);
        animation: slide-in 0.5s ease-out;
        color: #d0d0d0;
    }
    
    /* Divider */
    .stDivider {
        border: 0;
        height: 2px;
        background: linear-gradient(90deg, transparent, #64b4ff, transparent);
        margin: 40px 0;
    }
    
    /* File uploader */
    .stFileUploader {
        border: 2px dashed rgba(100, 180, 255, 0.5);
        border-radius: 10px;
        padding: 25px;
        background: linear-gradient(135deg, rgba(26, 35, 50, 0.5) 0%, rgba(36, 45, 61, 0.5) 100%);
        transition: all 0.3s ease;
    }
    
    .stFileUploader:hover {
        border-color: rgba(100, 180, 255, 0.8);
        background: linear-gradient(135deg, rgba(26, 35, 50, 0.7) 0%, rgba(36, 45, 61, 0.7) 100%);
    }
    
    /* Dataframe */
    .stDataFrame {
        background: linear-gradient(135deg, #1a2332 0%, #242d3d 100%) !important;
        border: 1px solid rgba(100, 180, 255, 0.2) !important;
        border-radius: 8px !important;
    }
    
    /* Radio buttons */
    .stRadio > div > label > div {
        color: #64b4ff;
    }
    
    /* Progress bar */
    .stProgress > div > div > div {
        background: linear-gradient(90deg, #2a5298, #64b4ff, #2a5298);
        background-size: 200% 100%;
        animation: gradient-shift 2s ease infinite;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] button {
        color: #a8d8ff;
        border-bottom: 2px solid transparent;
        transition: all 0.3s ease;
    }
    
    .stTabs [data-baseweb="tab-list"] button[aria-selected="true"] {
        color: #64b4ff;
        border-bottom: 3px solid #64b4ff;
    }
    
    /* Decorative elements */
    .decoration-line {
        height: 2px;
        background: linear-gradient(90deg, transparent, #64b4ff, transparent);
        margin: 30px 0;
        animation: slide-in 0.8s ease-out;
    }
    
    .stat-badge {
        display: inline-block;
        background: #2d2d2d;
        color: #ffffff;
        padding: 10px 18px;
        border-radius: 22px;
        font-size: 0.92em;
        border: 1.5px solid rgba(255, 255, 255, 0.25);
        margin: 6px;
        font-weight: 700;
        letter-spacing: 0.3px;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
        transition: all 0.3s ease;
    }
    
    .stat-badge:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(255, 255, 255, 0.15);
        border-color: rgba(255, 255, 255, 0.5);
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
    st.session_state.weights = None
    st.session_state.bias = None
    st.session_state.loss_history = []
    st.session_state.training_data = None
    st.session_state.X_mean = None
    st.session_state.X_std = None
    st.session_state.y_mean = None
    st.session_state.y_std = None

# Header with decorative elements
st.markdown("""
<div class="header-container">
    <div style="text-align: center; position: relative; z-index: 10;">
        <h1>🤖 Neural Trainer Pro</h1>
        <p>Advanced Linear Regression Training with Real-time Visualization</p>
        <div style="margin-top: 15px; display: flex; justify-content: center; gap: 15px; flex-wrap: wrap;">
            <span class="stat-badge">⚡ Real-Time Training</span>
            <span class="stat-badge">📊 Live Visualization</span>
            <span class="stat-badge">🎯 Precision Model</span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Main content
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown('''
    <div class="card">
        <h2>📤 Data Upload</h2>
        <p style="color: #a8d8ff; font-size: 0.95em; margin-bottom: 15px;">Upload your dataset to begin training</p>
    ''', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Upload your CSV file (2 columns: feature, target)", type="csv", key="main_upload")
    
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.session_state.training_data = df
        
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(f'<div class="stat-badge">📦 Samples: {len(df)}</div>', unsafe_allow_html=True)
        with col_b:
            st.markdown(f'<div class="stat-badge">📋 Features: 2</div>', unsafe_allow_html=True)
        
        st.success(f"✓ Dataset loaded successfully!")
        st.markdown('<h3 style="color: #64b4ff; margin: 15px 0;">Data Preview</h3>', unsafe_allow_html=True)
        st.dataframe(df.head(5), use_container_width=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('''
    <div class="card">
        <h2>⚙️ Training Configuration</h2>
        <p style="color: #a8d8ff; font-size: 0.95em; margin-bottom: 15px;">Adjust hyperparameters to optimize model training</p>
    ''', unsafe_allow_html=True)
    
    st.markdown('''
    <div style="background: rgba(100, 180, 255, 0.08); padding: 12px; border-radius: 8px; margin-bottom: 18px; border-left: 3px solid #5eb3ff;">
        <p style="color: #a8d8ff; font-size: 0.88em; margin: 0;">
            💡 <strong>Hyperparameters</strong> control how your model learns. Lower learning rates = slower learning, higher epochs = more iterations
        </p>
    </div>
    ''', unsafe_allow_html=True)
    
    st.markdown('<p style="color: #5eb3ff; font-weight: 700; margin-top: 18px;">📊 Learning Rate</p>', unsafe_allow_html=True)
    st.caption("How much to adjust weights at each step (typical range: 0.001 - 0.1)")
    learning_rate = st.slider(
        "Learning Rate",
        min_value=0.0001,
        max_value=0.5,
        value=0.01,
        step=0.001,
        label_visibility="collapsed"
    )
    st.markdown(f'<p style="color: #7dc6ff; font-size: 0.9em; margin: 8px 0;">α = <span style="color: #5eb3ff; font-weight: 700;">{learning_rate:.5f}</span></p>', unsafe_allow_html=True)
    
    st.markdown('<p style="color: #5eb3ff; font-weight: 700; margin-top: 18px;">🔄 Number of Epochs</p>', unsafe_allow_html=True)
    st.caption("Complete passes through your entire dataset")
    epochs = st.slider(
        "Number of Epochs",
        min_value=10,
        max_value=2000,
        value=100,
        step=10,
        label_visibility="collapsed"
    )
    st.markdown(f'<p style="color: #7dc6ff; font-size: 0.9em; margin: 8px 0;">Iterations: <span style="color: #5eb3ff; font-weight: 700;">{epochs}</span></p>', unsafe_allow_html=True)
    
    st.markdown('<p style="color: #5eb3ff; font-weight: 700; margin-top: 18px;">📦 Batch Size</p>', unsafe_allow_html=True)
    st.caption("Samples processed before updating model weights")
    batch_size = st.slider(
        "Batch Size",
        min_value=1,
        max_value=64,
        value=16,
        label_visibility="collapsed"
    )
    st.markdown(f'<p style="color: #7dc6ff; font-size: 0.9em; margin: 8px 0;">Size: <span style="color: #5eb3ff; font-weight: 700;">{batch_size}</span> samples/batch</p>', unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<hr style="border: 0; height: 2px; background: linear-gradient(90deg, transparent, #64b4ff, transparent);margin: 30px 0;">', unsafe_allow_html=True)

# Training section
if st.session_state.training_data is not None:
    n_samples = len(st.session_state.training_data)
    
    if batch_size > n_samples:
        st.warning(f"⚠️ Batch size ({batch_size}) exceeds dataset size ({n_samples}). Auto-adjusting to {n_samples}.")
        batch_size = n_samples
    
    if st.button("🚀 Train Model", use_container_width=True, key="train_btn"):
        st.markdown('''
        <div class="card">
            <h2>⚡ Neural Network Training</h2>
            <p style="color: #a8d8ff; font-size: 0.95em;">Real-time model optimization in progress...</p>
        ''', unsafe_allow_html=True)
        
        X = st.session_state.training_data.iloc[:, 0].values.reshape(-1, 1)
        y = st.session_state.training_data.iloc[:, 1].values.reshape(-1, 1)
        
        # Normalize data
        X_mean, X_std = X.mean(), X.std()
        y_mean, y_std = y.mean(), y.std()
        
        X_std = X_std if X_std != 0 else 1
        y_std = y_std if y_std != 0 else 1
        
        X_norm = (X - X_mean) / X_std
        y_norm = (y - y_mean) / y_std
        
        # Store normalization parameters
        st.session_state.X_mean = X_mean
        st.session_state.X_std = X_std
        st.session_state.y_mean = y_mean
        st.session_state.y_std = y_std
        
        # Initialize parameters
        weights = np.random.randn(1, 1) * 0.01
        bias = np.zeros((1, 1))
        
        st.session_state.loss_history = []
        
        # Progress tracking
        progress_col, metric_col1, metric_col2 = st.columns([2, 1, 1])
        
        with progress_col:
            st.markdown('<p style="color: #64b4ff; font-weight: 600;">Training Progress</p>', unsafe_allow_html=True)
            progress_bar = st.progress(0)
            loss_display = st.empty()
        
        with metric_col1:
            epoch_display = st.empty()
        
        with metric_col2:
            grad_display = st.empty()
        
        for epoch in range(epochs):
            indices = np.random.permutation(n_samples)
            X_shuffled = X_norm[indices]
            y_shuffled = y_norm[indices]
            
            epoch_loss = 0
            epoch_grad = 0
            n_batches = max(1, n_samples // batch_size)
            
            for batch in range(n_batches):
                start = batch * batch_size
                end = min(start + batch_size, n_samples)
                
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]
                
                # Forward pass
                y_pred = X_batch @ weights + bias
                
                # Compute loss (MSE)
                batch_loss = np.mean((y_pred - y_batch) ** 2)
                epoch_loss += batch_loss
                
                # Compute gradients
                dw = (2 / len(X_batch)) * (X_batch.T @ (y_pred - y_batch))
                db = (2 / len(X_batch)) * np.sum(y_pred - y_batch)
                
                # Calculate gradient magnitude (extract scalar values from arrays)
                dw_scalar = float(dw.flatten()[0]) if hasattr(dw, 'flatten') else float(dw)
                db_scalar = float(db)
                epoch_grad = np.sqrt(dw_scalar**2 + db_scalar**2)
                
                # Update parameters
                weights -= learning_rate * dw
                bias -= learning_rate * db
            
            epoch_loss /= n_batches
            st.session_state.loss_history.append(epoch_loss)
            
            # Update displays
            progress = (epoch + 1) / epochs
            progress_bar.progress(progress)
            
            with epoch_display:
                st.metric("Epoch", f"{epoch + 1}/{epochs}")
            
            with loss_display:
                delta = st.session_state.loss_history[0] - epoch_loss if epoch > 0 else 0
                st.metric("Loss", f"{epoch_loss:.6f}", delta=f"-{delta:.6f}" if delta > 0 else f"{delta:.6f}")
            
            with grad_display:
                st.metric("Gradient", f"{epoch_grad:.6f}")
        
        st.session_state.weights = weights
        st.session_state.bias = bias
        st.session_state.model_trained = True
        
        st.markdown('</div>', unsafe_allow_html=True)
        st.success("✅ Model Training Complete!")

st.markdown('<hr style="border: 0; height: 2px; background: linear-gradient(90deg, transparent, #64b4ff, transparent);margin: 30px 0;">', unsafe_allow_html=True)

# Results section
if st.session_state.model_trained:
    st.markdown('''
    <div class="card">
        <h2>📊 Training Results & Model Summary</h2>
        <p style="color: #a8d8ff; font-size: 0.95em; margin-bottom: 20px;">Your model has been successfully trained and optimized</p>
        <div style="background: rgba(100, 180, 255, 0.08); padding: 14px; border-radius: 8px; margin-bottom: 20px; border-left: 3px solid #5eb3ff;">
            <p style="color: #a8d8ff; font-size: 0.88em; margin: 0;">
                📈 <strong>Model Performance:</strong> These metrics show how well your linear regression model learned the data patterns
            </p>
        </div>
    ''', unsafe_allow_html=True)
    
    # Metrics
    col1, col2, col3 = st.columns(3)
    
    loss_reduction = st.session_state.loss_history[0] - st.session_state.loss_history[-1]
    loss_reduction_pct = (loss_reduction / st.session_state.loss_history[0] * 100) if st.session_state.loss_history[0] != 0 else 0
    
    with col1:
        st.metric(
            "Final MSE Loss",
            f"{st.session_state.loss_history[-1]:.6f}",
            delta=f"{loss_reduction:.6f} reduction ({loss_reduction_pct:.1f}%)"
        )
    
    with col2:
        st.metric(
            "Weight",
            f"{st.session_state.weights[0, 0]:.6f}",
            label_visibility="visible"
        )
    
    with col3:
        st.metric(
            "Bias",
            f"{st.session_state.bias[0, 0]:.6f}",
            label_visibility="visible"
        )
    
    # Loss curve
    st.markdown('<h3 style="color: #64b4ff; margin: 20px 0;">Loss Over Epochs</h3>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(st.session_state.loss_history, linewidth=2.5, color='#64b4ff', label='MSE Loss')
    ax.fill_between(range(len(st.session_state.loss_history)), st.session_state.loss_history, alpha=0.2, color='#64b4ff')
    ax.set_xlabel("Epoch", fontsize=12, color='#a8d8ff')
    ax.set_ylabel("MSE Loss", fontsize=12, color='#a8d8ff')
    ax.set_title("Training Progress", fontsize=14, color='#64b4ff', fontweight='bold')
    ax.grid(True, alpha=0.2, color='#64b4ff')
    ax.set_facecolor('#1a2332')
    fig.patch.set_facecolor('#1a2332')
    ax.spines['bottom'].set_color('#64b4ff')
    ax.spines['left'].set_color('#64b4ff')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(colors='#a8d8ff')
    st.pyplot(fig, use_container_width=True)
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<div class="decoration-line"></div>', unsafe_allow_html=True)
    
    # Predictions
    st.markdown('''
    <div class="card">
        <h2>🔮 Make Predictions</h2>
        <p style="color: #a8d8ff; font-size: 0.95em; margin-bottom: 15px;">Use your trained model to generate predictions on new data</p>
        <div style="background: rgba(100, 180, 255, 0.08); padding: 14px; border-radius: 8px; margin-bottom: 20px; border-left: 3px solid #5eb3ff;">
            <p style="color: #a8d8ff; font-size: 0.88em; margin: 0;">
                🎯 <strong>Predictions:</strong> Enter feature values to see what your trained model predicts as the target value
            </p>
        </div>
    ''', unsafe_allow_html=True)
    
    pred_type = st.radio("Select prediction method:", ["📁 Upload CSV", "🎯 Manual Input"], horizontal=True)
    
    if pred_type == "📁 Upload CSV":
        test_file = st.file_uploader("Upload test data (CSV)", type="csv", key="test_data")
        if test_file:
            test_df = pd.read_csv(test_file)
            X_test = test_df.iloc[:, 0].values.reshape(-1, 1)
            X_test_norm = (X_test - st.session_state.X_mean) / st.session_state.X_std
            predictions_norm = X_test_norm @ st.session_state.weights + st.session_state.bias
            predictions = predictions_norm * st.session_state.y_std + st.session_state.y_mean
            
            results_df = pd.DataFrame({
                'Input': X_test.flatten(),
                'Prediction': predictions.flatten()
            })
            
            st.dataframe(results_df, use_container_width=True)
            
            csv = results_df.to_csv(index=False)
            st.download_button(
                label="⬇️ Download Predictions",
                data=csv,
                file_name="predictions.csv",
                mime="text/csv",
                use_container_width=True
            )
            
            # Visualization
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.scatter(X_test, predictions, s=100, alpha=0.6, color='#64b4ff', label='Predictions', edgecolors='#a8d8ff')
            ax.set_xlabel("Input", fontsize=12, color='#a8d8ff')
            ax.set_ylabel("Prediction", fontsize=12, color='#a8d8ff')
            ax.set_title("Predictions Visualization", fontsize=14, color='#64b4ff', fontweight='bold')
            ax.grid(True, alpha=0.2, color='#64b4ff')
            ax.legend(facecolor='#1a2332', edgecolor='#64b4ff', labelcolor='#a8d8ff')
            ax.set_facecolor('#1a2332')
            fig.patch.set_facecolor('#1a2332')
            ax.spines['bottom'].set_color('#64b4ff')
            ax.spines['left'].set_color('#64b4ff')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.tick_params(colors='#a8d8ff')
            st.pyplot(fig, use_container_width=True)
    
    else:
        st.markdown('''
        <p style="color: #5eb3ff; font-weight: 700; margin: 15px 0;">📝 Input Feature Value</p>
        <p style="color: #a8d8ff; font-size: 0.9em; margin-bottom: 12px;">Enter a feature value to generate a prediction using your trained model</p>
        ''', unsafe_allow_html=True)
        
        col1, col2 = st.columns([2.5, 1])
        
        with col1:
            manual_input = st.number_input(
                "Feature Value",
                value=0.0,
                step=0.1,
                label_visibility="collapsed"
            )
            st.caption(f"Input: {manual_input:.2f}")
        
        with col2:
            st.write("")
            if st.button("🎯 Predict", use_container_width=True, key="predict_btn"):
                X_manual = np.array([[manual_input]])
                X_manual_norm = (X_manual - st.session_state.X_mean) / st.session_state.X_std
                prediction_norm = X_manual_norm @ st.session_state.weights + st.session_state.bias
                prediction = prediction_norm * st.session_state.y_std + st.session_state.y_mean
                
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, rgba(10, 50, 30, 0.95) 0%, rgba(5, 35, 20, 0.95) 100%); border: 2px solid #4ade80; padding: 28px; border-radius: 12px; text-align: center; margin-top: 18px; box-shadow: 0 8px 30px rgba(74, 222, 128, 0.3);">
                    <p style="color: #a8d8ff; font-size: 0.9em; margin: 0; text-transform: uppercase; letter-spacing: 1.2px; font-weight: 700;">✓ Model Prediction</p>
                    <p style="color: #4ade80; font-size: 2.8em; font-weight: 900; margin: 14px 0; text-shadow: 0 0 25px rgba(74, 222, 128, 0.4); font-family: 'Courier New', monospace;">{prediction[0, 0]:.6f}</p>
                    <p style="color: #86efac; font-size: 0.88em; margin: 0;">Predicted Target Value</p>
                </div>
                """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

else:
    if st.session_state.training_data is None:
        st.markdown('''
        <div style="text-align: center; padding: 50px 20px;">
            <div class="card" style="background: linear-gradient(135deg, rgba(37, 99, 235, 0.08) 0%, rgba(30, 64, 175, 0.08) 100%); border: 2px dashed rgba(94, 179, 255, 0.35);">
                <p style="color: #5eb3ff; font-size: 1.4em; margin: 20px 0; font-weight: 700;">👉 Getting Started</p>
                <p style="color: #a8d8ff; font-size: 1.05em; margin: 15px 0; font-weight: 600;">Upload a CSV file to begin training</p>
                <p style="color: #7dc6ff; font-size: 0.96em; margin: 10px 0;">
                    <strong>Required Format:</strong> 2 columns - Feature (X) and Target (Y)
                </p>
                <div style="margin-top: 20px; padding-top: 20px; border-top: 1px solid rgba(94, 179, 255, 0.2);">
                    <p style="color: #7dc6ff; font-size: 0.9em; margin: 8px 0;">
                        💡 <strong>How it works:</strong> Upload data → Configure hyperparameters → Train model → Make predictions
                    </p>
                </div>
            </div>
        </div>
        ''', unsafe_allow_html=True)

# Footer with helpful information
st.markdown('''
<div style="text-align: center; padding: 35px 20px; margin-top: 60px; border-top: 1.5px solid rgba(94, 179, 255, 0.2);">
    <div style="margin-bottom: 20px;">
        <p style="color: #5eb3ff; font-size: 1.1em; font-weight: 700; margin: 0 0 12px 0;">🤖 Neural Trainer Pro</p>
        <p style="color: #a8d8ff; font-size: 0.9em; margin: 8px 0;">
            Advanced Linear Regression Training Platform | Real-time Model Optimization
        </p>
    </div>
    <div style="padding: 15px; background: rgba(94, 179, 255, 0.05); border-radius: 8px; border: 1px solid rgba(94, 179, 255, 0.15);">
        <p style="color: #7dc6ff; font-size: 0.85em; margin: 0;">
            <strong>📊 MSE Loss:</strong> Measures prediction error | <strong>⚖️ Weight:</strong> Feature coefficient | <strong>📍 Bias:</strong> Model intercept
        </p>
    </div>
    <p style="color: #547a9d; font-size: 0.8em; margin-top: 15px;">
        Built with Streamlit | Powered by NumPy & Matplotlib
    </p>
</div>
''', unsafe_allow_html=True)
