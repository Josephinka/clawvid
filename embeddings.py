import face_recognition
import os
import pickle

dataset_dir = "dataset"
known_encodings = []
known_names = []

for person in os.listdir(dataset_dir):
    person_path = os.path.join(dataset_dir, person)
    for img_name in os.listdir(person_path):
        image = face_recognition.load_image_file(os.path.join(person_path, img_name))
        encoding = face_recognition.face_encodings(image)[0]
        known_encodings.append(encoding)
        known_names.append(person)

with open("encodings.pickle", "wb") as f:
    pickle.dump({"encodings": known_encodings, "names": known_names}, f)
print("All faces encoded and saved!")
