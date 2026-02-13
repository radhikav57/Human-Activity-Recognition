import cv2
import os

RAW_VIDEO_PATH = "dataset/raw_videos"
OUTPUT_PATH = "dataset/extracted_frames"
MAX_IMAGES_PER_CLASS = 5000
FRAME_SKIP = 5
IMG_SIZE = 224

def extract_frames():

    classes = os.listdir(RAW_VIDEO_PATH)

    for class_name in classes:

        video_folder = os.path.join(RAW_VIDEO_PATH, class_name)
        output_folder = os.path.join(OUTPUT_PATH, class_name)

        os.makedirs(output_folder, exist_ok=True)

        image_count = 0
        print(f"\nProcessing class: {class_name}")

        for video_file in os.listdir(video_folder):

            video_path = os.path.join(video_folder, video_file)
            cap = cv2.VideoCapture(video_path)

            frame_count = 0

            while cap.isOpened():
                ret, frame = cap.read()

                if not ret or image_count >= MAX_IMAGES_PER_CLASS:
                    break

                if frame_count % FRAME_SKIP == 0:
                    frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
                    save_path = os.path.join(
                        output_folder,
                        f"{class_name}_{image_count}.jpg"
                    )
                    cv2.imwrite(save_path, frame)
                    image_count += 1

                frame_count += 1

            cap.release()

            if image_count >= MAX_IMAGES_PER_CLASS:
                break

        print(f"Extracted {image_count} images for {class_name}")

    print("\nAll classes processed successfully!")

if __name__ == "__main__":
    extract_frames()
