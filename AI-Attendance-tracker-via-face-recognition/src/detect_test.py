import cv2

# Path to the test image (CHANGE THIS)
# image_path = r"D:\VIT Projects\AI Attendance tracker via face recognition\AI-Attendance-tracker-via-face-recognition\data\test_images\test-image1.jpeg"   # known user
image_path = r"D:\VIT Projects\AI Attendance tracker via face recognition\AI-Attendance-tracker-via-face-recognition\data\test_images\unknown-test-image.jpeg"  # you can switch later

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 
                                     "haarcascade_frontalface_default.xml")

# Load the image
img = cv2.imread(image_path)
if img is None:
    print("Bro wtf, image not found at:", image_path)
    exit()

# Convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Detect faces
faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.2,
    minNeighbors=5,
    minSize=(80, 80)
)

print("Faces detected:", len(faces))

# Draw rectangles
for (x, y, w, h) in faces:
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

# Show the result
cv2.imshow("Face Detection Test", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
