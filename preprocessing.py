import cv2
import numpy as np
import pandas as pd
import os

labels_df = pd.read_csv("dataset/labels.csv")

video_sequences = []
labels = []

MAX_FRAMES = 30

for index, row in labels_df.iterrows():
    video_path = os.path.join("dataset/videos", row["video_name"])
    label = row["label"]

    cap = cv2.VideoCapture(video_path)
    frames = []
    count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (224, 224))
        frame = frame / 255.0
        frames.append(frame)
        count += 1

        if count == MAX_FRAMES:
            break

    cap.release()

    if len(frames) < MAX_FRAMES:
        continue

    video_sequences.append(np.array(frames))
    labels.append(label)

print("✅ Videos processed:", len(video_sequences))
print("✅ One video shape:", video_sequences[0].shape)

np.save("X_frames.npy", video_sequences)
np.save("y_labels.npy", labels)