import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import os
import pickle
from facenet_pytorch import MTCNN

# --- Model Definition ---
class FaceEmbeddingNet(nn.Module):
    def __init__(self, embedding_dim=128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64), 
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        self.embedding = nn.Linear(512, embedding_dim)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.embedding(x)
        return F.normalize(x, p=2, dim=1)

# --- Configuration & Initialization ---
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODEL_PATH = "face_embedding_model_cpu.pth"
EMBEDDINGS_FILE = "embeddings.pkl"
TRANSFORM = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor()
])

@st.cache_resource
def load_models():
    # Load Embedding Model
    model = FaceEmbeddingNet(embedding_dim=128)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    
    # Load MTCNN for face detection
    mtcnn = MTCNN(image_size=160, margin=20, post_process=False, device=DEVICE)
    
    return model, mtcnn

model, mtcnn = load_models()

def get_embedding(img):
    img_tensor = TRANSFORM(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        embedding = model(img_tensor)
    return embedding.cpu().numpy()

def load_db():
    if os.path.exists(EMBEDDINGS_FILE):
        with open(EMBEDDINGS_FILE, "rb") as f:
            return pickle.load(f)
    return {}

def save_db(db):
    with open(EMBEDDINGS_FILE, "wb") as f:
        pickle.dump(db, f)

# --- Streamlit UI ---
st.set_page_config(page_title="Biometric Authentication System", layout="wide")
st.title("🛡️ Biometric Authentication System")

menu = ["Home", "Enroll New User", "Test / Verify"]
choice = st.sidebar.selectbox("Menu", menu)

if choice == "Home":
    st.write("Welcome to the Biometric Authentication System.")
    st.write("This application allows you to enroll faces and verify them against the enrolled database.")
    
    db = load_db()
    st.subheader("Enrolled Users")
    if db:
        for name in db.keys():
            st.write(f"- {name}")
    else:
        st.info("No users enrolled yet.")

elif choice == "Enroll New User":
    st.subheader("User Enrollment")
    new_user_name = st.text_input("Enter User Name")
    uploaded_files = st.file_uploader("Upload Images (at least 3 recommended)", type=['jpg', 'jpeg', 'png'], accept_multiple_files=True)
    
    if st.button("Enroll"):
        if not new_user_name:
            st.error("Please enter a name.")
        elif not uploaded_files:
            st.error("Please upload images.")
        else:
            with st.spinner(f"Enrolling {new_user_name}..."):
                embeddings = []
                for uploaded_file in uploaded_files:
                    img = Image.open(uploaded_file).convert("RGB")
                    # Detect and crop face
                    face = mtcnn(img)
                    if face is not None:
                        # MTCNN returns a tensor, we need to convert it back to PIL for our transform
                        face_img = Image.fromarray(face.permute(1, 2, 0).byte().cpu().numpy())
                        emb = get_embedding(face_img)
                        embeddings.append(emb)
                    else:
                        st.warning(f"No face detected in {uploaded_file.name}. Skipping.")
                
                if embeddings:
                    mean_embedding = np.mean(embeddings, axis=0)
                    mean_embedding = mean_embedding / np.linalg.norm(mean_embedding)
                    
                    db = load_db()
                    db[new_user_name] = mean_embedding
                    save_db(db)
                    st.success(f"Successfully enrolled {new_user_name} with {len(embeddings)} images!")
                else:
                    st.error("Could not detect any faces in the uploaded images. Enrollment failed.")

elif choice == "Test / Verify":
    st.subheader("Face Verification")
    test_file = st.file_uploader("Upload Image to Verify", type=['jpg', 'jpeg', 'png'])
    threshold = st.slider("Similarity Threshold", 0.0, 1.0, 0.65)
    
    if test_file is not None:
        img = Image.open(test_file).convert("RGB")
        st.image(img, caption="Uploaded Image", width=300)
        
        if st.button("Verify"):
            db = load_db()
            if not db:
                st.error("No users enrolled in the database.")
            else:
                with st.spinner("Verifying..."):
                    face = mtcnn(img)
                    if face is not None:
                        face_img = Image.fromarray(face.permute(1, 2, 0).byte().cpu().numpy())
                        test_emb = get_embedding(face_img).squeeze()
                        
                        best_match = None
                        best_score = -1
                        
                        for name, db_embedding in db.items():
                            db_emb_tensor = torch.tensor(db_embedding).to(DEVICE)
                            test_emb_tensor = torch.tensor(test_emb).to(DEVICE)
                            score = F.cosine_similarity(test_emb_tensor.unsqueeze(0), db_emb_tensor.unsqueeze(0)).item()
                            
                            if score > best_score:
                                best_score = score
                                best_match = name
                        
                        st.write(f"**Best Match:** {best_match}")
                        st.write(f"**Similarity Score:** {best_score:.4f}")
                        
                        if best_score > threshold:
                            st.success(f"✅ VERIFIED: Welcome {best_match}!")
                        else:
                            st.error("❌ UNKNOWN: Access Denied.")
                    else:
                        st.error("No face detected in the uploaded image.")
