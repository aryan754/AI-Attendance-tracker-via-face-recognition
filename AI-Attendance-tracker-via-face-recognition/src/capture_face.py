import cv2
import os

# Force proper camera backend (fixes invisible window issues on Windows)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Camera failed to start!")
    exit()

# Face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

output_folder = r"D:\VIT Projects\AI Attendance tracker via face recognition\AI-Attendance-tracker-via-face-recognition\data\known_faces\prathamesh"

os.makedirs(output_folder, exist_ok=True)

print("Press 'S' to save face | Press 'Q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Frame not received!")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))

    # Draw rectangles
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imshow("Face Capture Window", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):
        if len(faces) > 0:
            x, y, w, h = faces[0]
            face_img = frame[y:y+h, x:x+w]
            face_img = cv2.resize(face_img, (224, 224))
            save_path = os.path.join(output_folder, "face.jpg")
            cv2.imwrite(save_path, face_img)
            print(f"Saved: {save_path}")
        else:
            print("No face detected! Try again.")

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
