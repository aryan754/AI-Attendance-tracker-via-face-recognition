import os
import cv2
import torch
import numpy as np
from transformers import ViTImageProcessor, ViTModel
from PIL import Image

# ===========================================================
# 1) LOAD PRETRAINED VIT MODEL
# ===========================================================
def load_vit_model():
    print("Loading ViT model... chill bro it’s heavy 😭🔥")
    processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
    model = ViTModel.from_pretrained("google/vit-base-patch16-224")
    return processor, model


# ===========================================================
# 2) LOAD ALL KNOWN FACE IMAGES
# ===========================================================
def load_known_faces(base_path="D:/VIT Projects/AI Attendance tracker via face recognition/AI-Attendance-tracker-via-face-recognition/data/known_faces"):
    face_images = []
    labels = []

    for person_name in os.listdir(base_path):
        person_folder = os.path.join(base_path, person_name)
        face_path = os.path.join(person_folder, "face.jpg")

        if os.path.isfile(face_path):
            face_images.append(face_path)
            labels.append(person_name)

    print("Loaded known faces:", labels)
    return face_images, labels


# ===========================================================
# 3) CONVERT ANY IMAGE → EMBEDDING VECTOR (768-d)
# ===========================================================
def get_embedding_from_image(image_path, processor, model):
    img = Image.open(image_path).convert("RGB")
    
    inputs = processor(images=img, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)

    embedding = outputs.last_hidden_state[:, 0, :].numpy().flatten()
    return embedding


# ===========================================================
# 4) GENERATE EMBEDDINGS FOR ALL USERS
# ===========================================================
def generate_embeddings_for_known_faces(face_images, processor, model):
    embeddings = []

    for img_path in face_images:
        emb = get_embedding_from_image(img_path, processor, model)
        embeddings.append(emb)

    embeddings = np.array(embeddings)
    return embeddings


# ===========================================================
# 5) MAIN TEST AREA
# ===========================================================
if __name__ == "__main__":
    print("Running recognizer.py test...")

    # Load ViT
    processor, model = load_vit_model()

    # Load known faces
    face_images, labels = load_known_faces()

    print("Found", len(face_images), "known face images.")
    print("Labels:", labels)

    # Generate embeddings
    embeddings = generate_embeddings_for_known_faces(face_images, processor, model)

    print("Embedding shape:", embeddings.shape)
    print("First embedding (first 10 values):", embeddings[0][:10])
