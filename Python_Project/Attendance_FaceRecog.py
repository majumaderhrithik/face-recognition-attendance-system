import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime

# Base folder of this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Correct absolute paths
path = os.path.join(BASE_DIR, 'Faces')
attendance_file = os.path.join(BASE_DIR, 'Attendance.csv')

# Store loaded images and corresponding names
images = []
classNames = []


def load_images_and_names(folder_path):
    if not os.path.exists(folder_path):
        print(f"Error: Folder '{folder_path}' not found.")
        return [], []

    image_list = os.listdir(folder_path)
    print("Files found:", image_list)

    loaded_images = []
    loaded_names = []

    for file_name in image_list:
        file_path = os.path.join(folder_path, file_name)

        # Skip folders
        if not os.path.isfile(file_path):
            continue

        img = cv2.imread(file_path)

        # Skip unreadable images
        if img is None:
            print(f"Warning: Could not read image '{file_name}'. Skipping.")
            continue

        loaded_images.append(img)
        loaded_names.append(os.path.splitext(file_name)[0])

    return loaded_images, loaded_names


def findEncodings(images, names):
    encodeList = []
    validNames = []

    for img, name in zip(images, names):
        try:
            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            encodings = face_recognition.face_encodings(rgb_img)

            if len(encodings) == 0:
                print(f"Warning: No face found in image '{name}'. Skipping.")
                continue

            encodeList.append(encodings[0])
            validNames.append(name)

        except Exception as e:
            print(f"Error processing image '{name}': {e}")

    return encodeList, validNames


def markAttendance(name):
    # Create file if it doesn't exist
    if not os.path.exists(attendance_file):
        with open(attendance_file, 'w', newline='') as f:
            f.write("Name,Time\n")

    with open(attendance_file, 'r+') as f:
        myDataList = f.readlines()
        nameList = []

        for line in myDataList[1:]:  # skip header
            entry = line.strip().split(',')
            if len(entry) > 0:
                nameList.append(entry[0])

        if name not in nameList:
            now = datetime.now()
            dtString = now.strftime('%H:%M:%S')
            f.write(f"{name},{dtString}\n")
            print(f"Attendance marked for {name} at {dtString}")


# Load images
images, classNames = load_images_and_names(path)
print("Class Names:", classNames)

# Encode known faces
encodeListKnown, classNames = findEncodings(images, classNames)

if len(encodeListKnown) == 0:
    print("Error: No valid face encodings found in the Faces folder.")
    exit()

print("Encoding Complete")

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not access the camera.")
    exit()

while True:
    success, img = cap.read()

    if not success:
        print("Error: Failed to read from camera.")
        break

    # Resize frame for faster processing
    imgS = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

    # Detect faces and encode them
    facesCurFrame = face_recognition.face_locations(imgS)
    encodesCurFrame = face_recognition.face_encodings(imgS, facesCurFrame)

    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
        if len(encodeListKnown) == 0:
            name = "UNKNOWN"
        else:
            matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
            faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)

            if len(faceDis) == 0:
                name = "UNKNOWN"
            else:
                matchIndex = np.argmin(faceDis)

                if matches[matchIndex] and faceDis[matchIndex] < 0.50:
                    name = classNames[matchIndex].upper()
                    markAttendance(name)
                else:
                    name = "UNKNOWN"

        y1, x2, y2, x1 = faceLoc
        y1, x2, y2, x1 = y1 * 4, x2 * 4, y2 * 4, x1 * 4

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.rectangle(img, (x1, y2 - 35), (x2, y2), (0, 255, 0), cv2.FILLED)
        cv2.putText(
            img,
            name,
            (x1 + 6, y2 - 6),
            cv2.FONT_HERSHEY_COMPLEX,
            1,
            (255, 255, 255),
            2
        )

    cv2.imshow('Face Scan', img)

    # Press q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()