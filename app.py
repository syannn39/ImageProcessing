import streamlit as st
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from PIL import Image


# =========================
# COMMON PREPROCESSING
# =========================
def fix_image(img):
    img = np.array(img)

    if img.shape[-1] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)

    elif len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    else:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    return img.astype(np.uint8)

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="Pill Detection System", layout="wide")

st.title("💊 AI Pill Detection System")
st.caption("YOLO + Contour + Watershed Comparison System")

# =========================
# LOAD MODEL
# =========================
model = YOLO("best.pt")

# =========================
# SIDEBAR
# =========================
st.sidebar.title("⚙️ Control Panel")

mode = st.sidebar.radio("Mode", ["🗂️ Upload Image", "📸 Camera"])

st.sidebar.markdown("### Detection Methods")
methods = st.sidebar.multiselect(
    "Select Methods",
    ["YOLO", "Contour", "Watershed"],
    default=["YOLO"]
)

st.sidebar.markdown("### Parameters")

conf_threshold = st.sidebar.slider("YOLO Confidence", 0.1, 1.0, 0.5)
contour_area = st.sidebar.slider("Contour Min Area", 50, 2000, 100)
watershed_ratio = st.sidebar.slider("Watershed Sensitivity", 0.3, 0.8, 0.5)

# =========================
# YOLO
# =========================
def yolo_detect(img):
    results = model.predict(source=img, conf=conf_threshold)
    out = img.copy()
    count = 0

    for box in results[0].boxes:
        conf = float(box.conf[0])
        if conf > conf_threshold:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(out, (x1, y1), (x2, y2), (255, 0, 0), 2)
            count += 1

    return out, count

# =========================
# CONTOUR
# =========================
def contour_detect(img):

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # ⭐ Adaptive threshold
    thresh = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11, 2
    )

    # ⭐ Morphological close
    kernel = np.ones((3,3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    out = img.copy()
    count = 0

    for c in contours:
        area = cv2.contourArea(c)
        if area > contour_area:
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
            count += 1

    return out, count, thresh

# =========================
# WATERSHED
# =========================
def watershed_detect(img, watershed_ratio=0.5):
    # 1. Convert to Gray and Enhance Contrast
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray = clahe.apply(gray)

    # 2. Blur and Threshold (Otsu is great for the "A" grade)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 3. Clean up noise (Morphology)
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    
    # 4. Find Background (Dilate) and Foreground (Distance Transform)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)
    dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    
    # Use the ratio to find the "center peaks" of the pills
    _, sure_fg = cv2.threshold(dist, watershed_ratio * dist.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)

    # 5. Find the "Unknown" region (The boundaries)
    unknown = cv2.subtract(sure_bg, sure_fg)

    # 6. Label the objects
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1 # Add 1 so background is 1 instead of 0
    markers[unknown == 255] = 0 # Mark boundary areas as 0 (unknown)

    # 7. Apply Watershed (The digital knife)
    markers = cv2.watershed(img, markers.astype(np.int32))

    # 8. Visualization and Counting
    out = img.copy()
    out[markers == -1] = [0, 0, 255] # Draw red lines where pills were cut

    # SAFER COUNTING: Count unique IDs, ignoring -1 (boundary) and 1 (background)
    unique_markers = np.unique(markers)
    count = len([m for m in unique_markers if m > 1]) 

    return out, count, thresh

# =========================
# IMAGE MODE
# =========================
if mode == "🗂️ Upload Image":

    st.subheader("📊 Analysis Dashboard")

    file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

    if file is not None:

        image = Image.open(file).convert("RGB")
        img = fix_image(image)

        col1, col2, col3 = st.columns(3)

        results_table = []

        # YOLO
        if "YOLO" in methods:
            yolo_img, yolo_count = yolo_detect(img)

            with col1:
                st.markdown("### 🤖 YOLO")
                st.image(cv2.cvtColor(yolo_img, cv2.COLOR_BGR2RGB), use_container_width=True)
                st.metric("Count", yolo_count)

            results_table.append(["YOLO", yolo_count])

        # Contour
        if "Contour" in methods:
            contour_img, contour_count, thresh1 = contour_detect(img)

            with col2:
                st.markdown("### Contour")
                st.image(cv2.cvtColor(contour_img, cv2.COLOR_BGR2RGB), use_container_width=True)
                st.metric("Count", contour_count)

                with st.expander("Threshold"):
                    st.image(thresh1)

            results_table.append(["Contour", contour_count])

        # Watershed
        if "Watershed" in methods:
            water_img, water_count, thresh2 = watershed_detect(img, watershed_ratio)

            with col3:
                st.markdown("### Watershed")
                st.image(cv2.cvtColor(water_img, cv2.COLOR_BGR2RGB), use_container_width=True)
                st.metric("Count", water_count)

                with st.expander("Threshold"):
                    st.image(thresh2)

            results_table.append(["Watershed", water_count])

        # TABLE
        st.subheader("📊 Comparison Table")

        df = pd.DataFrame(results_table, columns=["Method", "Count"])
        st.dataframe(df, use_container_width=True)


# =========================
# SESSION STATE
# =========================
if "captured_frame" not in st.session_state:
    st.session_state.captured_frame = None

if "camera_running" not in st.session_state:
    st.session_state.camera_running = False

if "show_snapshot" not in st.session_state:
    st.session_state.show_snapshot = False


# =========================
# CAMERA MODE
# =========================
elif mode == "📸 Camera":

    st.subheader("Live Camera + Snapshot Analysis")

    colA, colB = st.columns(2)

    # =========================
    # BUTTONS (FIXED → CHECKBOX)
    # =========================
    camera_toggle = colA.checkbox(
        "🎥 Camera ON / OFF",
        value=st.session_state.camera_running
    )

    capture = colB.button("📸 Capture Frame")

    # sync checkbox state
    st.session_state.camera_running = camera_toggle

    if camera_toggle:
        st.session_state.show_snapshot = False

    # =========================
    # CAMERA FEED
    # =========================
    frame_placeholder = st.image([])

    cap = cv2.VideoCapture(0)

    while st.session_state.camera_running and camera_toggle:

        ret, frame = cap.read()
        if not ret:
            st.error("Camera not accessible")
            break

        live_frame = frame.copy()

        # YOLO live detection
        if "YOLO" in methods:
            live_frame, count = yolo_detect(live_frame)

            cv2.putText(
                live_frame,
                f"Pills: {count}",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

        frame_placeholder.image(
            cv2.cvtColor(live_frame, cv2.COLOR_BGR2RGB)
        )

        # =========================
        # CAPTURE EVENT
        # =========================
        if capture:
            st.session_state.captured_frame = frame.copy()
            st.session_state.camera_running = False
            st.session_state.show_snapshot = True
            break

    cap.release()


    # =========================
    # SNAPSHOT ANALYSIS
    # =========================
    if st.session_state.show_snapshot and st.session_state.captured_frame is not None:

        st.subheader("📊 Snapshot Results")

        img = st.session_state.captured_frame

        col1, col2, col3 = st.columns(3)

        # YOLO
        if "YOLO" in methods:
            yolo_img, yolo_count = yolo_detect(img)
            with col1:
                st.image(cv2.cvtColor(yolo_img, cv2.COLOR_BGR2RGB))
                st.metric("YOLO", yolo_count)

        # Contour
        if "Contour" in methods:
            contour_img, contour_count, _ = contour_detect(img)
            with col2:
                st.image(cv2.cvtColor(contour_img, cv2.COLOR_BGR2RGB))
                st.metric("Contour", contour_count)

        # Watershed
        if "Watershed" in methods:
            water_img, water_count, _ = watershed_detect(img, watershed_ratio)
            with col3:
                st.image(cv2.cvtColor(water_img, cv2.COLOR_BGR2RGB))
                st.metric("Watershed", water_count)

        # INFO
        st.info("Adjust sliders to update results automatically without recapturing.")