import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
from src.model import build_model
from src.gradcam import GradCAM, overlay_heatmap

# Page Config
st.set_page_config(page_title="OcuGuard AI", page_icon="👁️", layout="wide")

# Constants
CLASSES = ["Normal", "Cataract", "Glaucoma", "Retinoblastoma"]
MODEL_PATH = "models/best_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Medical Info Dictionary ---
MEDICAL_INFO = {
    "Normal": {
        "desc": "The retina appears healthy with no visible signs of pathology.",
        "action": "Routine eye exam recommended every 1-2 years.",
        "severity": "success"
    },
    "Cataract": {
        "desc": "Clouding of the lens in the eye which leads to a decrease in vision.",
        "action": "Consult an ophthalmologist. Surgery is a common treatment.",
        "severity": "warning"
    },
    "Glaucoma": {
        "desc": "A group of eye conditions that damage the optic nerve, vital for good vision.",
        "action": "Urgent consultation required to prevent irreversible vision loss.",
        "severity": "error"
    },
    "Retinoblastoma": {
        "desc": "A rare form of cancer that rapidly develops from the immature cells of a retina.",
        "action": "Immediate Oncological/Ophthalmic intervention required.",
        "severity": "error"
    }
}

# --- Helper Functions ---
@st.cache_resource
def load_trained_model():
    model = build_model(num_classes=4)
    # Map location handles loading CUDA model on CPU if necessary
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

def process_image(image):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0).to(DEVICE)

# --- UI Layout ---
st.sidebar.title("👁️ OcuGuard AI")
st.sidebar.info("Multi-Class Retinal Disease Detection System")

confidence_threshold = st.sidebar.slider("Confidence Threshold (%)", 0, 100, 50)
st.sidebar.markdown("---")
st.sidebar.markdown("### ⚠️ Disclaimer")
st.sidebar.caption("This tool is for educational/screening assistance only. It does NOT replace a professional medical diagnosis.")

st.title("Ocular Disease Analysis Dashboard")
st.write("Upload a fundus image to detect: **Cataract, Glaucoma, Retinoblastoma, or Normal**.")

uploaded_file = st.file_uploader("Choose a Fundus Image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    col1, col2 = st.columns([1, 1])
    
    with col1:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_container_width=True)
        
    with st.spinner("Analyzing Retina..."):
        # Prediction
        model = load_trained_model()
        input_tensor = process_image(image)
        
        with torch.no_grad():
            outputs = model(input_tensor)
            probs = F.softmax(outputs, dim=1)
            confidence, preds = torch.max(probs, 1)
            
        pred_class = CLASSES[preds.item()]
        conf_score = confidence.item() * 100
        
    # Results Display
    with col2:
        st.subheader("Analysis Results")
        
        if conf_score < confidence_threshold:
            st.warning(f"⚠️ Prediction Confidence ({conf_score:.1f}%) is below your threshold.")
        else:
            # Dynamic Status Color
            status_color = MEDICAL_INFO[pred_class]["severity"]
            if status_color == "success":
                st.success(f"**Prediction:** {pred_class}")
            elif status_color == "warning":
                st.warning(f"**Prediction:** {pred_class}")
            else:
                st.error(f"**Prediction:** {pred_class}")
                
            st.metric("Confidence Score", f"{conf_score:.2f}%")
            
            with st.expander("ℹ️ Medical Context", expanded=True):
                info = MEDICAL_INFO[pred_class]
                st.markdown(f"**Definition:** {info['desc']}")
                st.markdown(f"**Recommended Action:** {info['action']}")

    # --- Explainability (Grad-CAM) ---
    st.markdown("---")
    st.subheader("🧠 Model Explainability (Grad-CAM)")
    
    show_gradcam = st.checkbox("Enable 'X-Ray' Vision (Show Heatmap)", value=False)
    
    if show_gradcam:
        with st.spinner("Generating Heatmap..."):
            # Initialize GradCAM
            # Target layer for ResNet50 is usually layer4[-1]
            grad_cam = GradCAM(model, model.layer4[-1])
            
            heatmap, _ = grad_cam(input_tensor, preds.item())
            
            # Prepare original image for overlay (resize to 224x224)
            orig_resized = np.array(image.resize((224, 224))) / 255.0
            overlay = overlay_heatmap(orig_resized, heatmap)
            
            c1, c2, c3 = st.columns(3)
            with c1:
                st.image(orig_resized, caption="Original (Resized)", clamp=True, use_container_width=True)
            with c2:
                st.image(heatmap, caption="Attention Heatmap", clamp=True, use_container_width=True)
            with c3:
                st.image(overlay, caption="Overlay: Disease Focus", clamp=True, use_container_width=True)
                
            st.info("The heatmap highlights the regions (red/yellow) the AI focused on to make the diagnosis.")