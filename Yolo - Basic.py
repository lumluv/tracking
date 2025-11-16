import sys
import numpy as np
from ultralytics import YOLO
import cv2
import cvzone 
from tkinter import Tk, Label, Button, Text, filedialog, messagebox, Frame
from PIL import Image, ImageTk
import math
import threading
from sort import Sort

# class names
classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
              "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
              "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
              "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
              "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
              "bottle", "wine glass", "cup","fork", "knife", "spoon", "bowl","banana", "apple",
              "sandwich", "orange", "broccoli", "carrot","hot dog", "pizza", "donut", "cake","chair",
              "sofa", "pottedplant","bed","diningtable","toilet","tvmonitor","laptop","mouse","remote",
              "keyboard","cell phone", "microwave","oven","toaster","sink","refrigerator","book","clock",
              "vase","scissors","teddy bear","hair drier","toothbrush"]


def process_video(video_path, mask_path, video_label, result_text):

    def run():
        cap = cv2.VideoCapture(video_path)
        model = YOLO("yolo11n.pt")
        tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

        mask = cv2.imread(mask_path, 0)
        if mask is None:
            messagebox.showerror("Lỗi", "Không đọc được mask!")
            return

        vehicle_count = {"car": 0, "motorbike": 0, "bicycle": 0, "truck": 0}
        counted_ids = {k: set() for k in vehicle_count}

        limits = [0, 500, 1200, 500]
        limits_2 = [0, 550, 1200, 550]

        while True:
            success, img = cap.read()
            if not success:
                break

            mask_rs = cv2.resize(mask, (img.shape[1], img.shape[0]))
            mask_rs = cv2.cvtColor(mask_rs, cv2.COLOR_GRAY2BGR)

            img_region = cv2.bitwise_and(img, mask_rs)
            results = model(img_region, stream=False)

            detections = np.empty((0, 5))
            boxes_info = []  

            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    cls_name = classNames[cls_id]

                    if cls_name in vehicle_count and conf > 0.3:
                        detections = np.vstack((detections, [x1, y1, x2, y2, conf]))
                        boxes_info.append([x1, y1, x2, y2, cls_name])

                        cvzone.cornerRect(img, (x1, y1, x2 - x1, y2 - y1))
                        cv2.putText(img, cls_name, (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            track_results = tracker.update(detections)

            for track in track_results:
                x1, y1, x2, y2, track_id = map(int, track)
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                matched_class = None
                for b in boxes_info:
                    if abs(b[0] - x1) < 20 and abs(b[1] - y1) < 20:
                        matched_class = b[4]
                        break

                cv2.circle(img, (cx, cy), 5, (0, 0, 255), -1)
                cv2.putText(img, f"ID {track_id}", (x1, y1 - 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

                if matched_class:
                    if limits[0] < cx < limits[2] and limits[1] - 8 < cy < limits[1] + 8:
                        if track_id not in counted_ids[matched_class]:
                            counted_ids[matched_class].add(track_id)
                            vehicle_count[matched_class] += 1

                    if limits_2[0] < cx < limits_2[2] and limits_2[1] - 8 < cy < limits_2[1] + 8:
                        if track_id not in counted_ids[matched_class]:
                            counted_ids[matched_class].add(track_id)
                            vehicle_count[matched_class] += 1

            cv2.line(img, (limits[0], limits[1]), (limits[2], limits[3]), (0, 0, 255), 4)
            cv2.line(img, (limits_2[0], limits_2[1]), (limits_2[2], limits_2[3]), (0, 255, 255), 4)

            # update counter
            result_text.delete("1.0", "end")
            for k, v in vehicle_count.items():
                result_text.insert("end", f"{k}: {v}\n")

            # update Tkinter
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            imgtk = ImageTk.PhotoImage(Image.fromarray(img_rgb))
            video_label.imgtk = imgtk
            video_label.config(image=imgtk)

        cap.release()

    threading.Thread(target=run, daemon=True).start()



# GUI
def start_interface():
    root = Tk()
    root.title("Nhận diện phương tiện giao thông")
    root.geometry("1920x1080")

    Label(root, text="Đường dẫn video:").grid(row=0, column=0, sticky="e")
    video_path_entry = Text(root, width=50, height=1)
    video_path_entry.grid(row=0, column=1)

    Label(root, text="Đường dẫn mask:").grid(row=1, column=0, sticky="e")
    mask_path_entry = Text(root, width=50, height=1)
    mask_path_entry.grid(row=1, column=1)

    def browse_video():
        p = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.avi")])
        video_path_entry.delete("1.0", "end")
        video_path_entry.insert("1.0", p)

    def browse_mask():
        p = filedialog.askopenfilename(filetypes=[("Image", "*.png *.jpg")])
        mask_path_entry.delete("1.0", "end")
        mask_path_entry.insert("1.0", p)

    Button(root, text="Chọn video", command=browse_video).grid(row=0, column=2)
    Button(root, text="Chọn mask", command=browse_mask).grid(row=1, column=2)

    video_frame = Frame(root, width=1200, height=700, bg="black")
    video_frame.grid(row=2, column=0, columnspan=2, pady=20)
    video_frame.grid_propagate(False)
    video_label = Label(video_frame)
    video_label.pack(fill="both", expand=True)

    result_text = Text(root, width=40, height=20)
    result_text.grid(row=2, column=2, padx=20)

    def start_processing():
        video = video_path_entry.get("1.0", "end").strip()
        mask = mask_path_entry.get("1.0", "end").strip()

        if not video or not mask:
            messagebox.showwarning("Thiếu dữ liệu", "Chưa chọn video hoặc mask")
            return

        process_video(video, mask, video_label, result_text)

    Button(root, text="Bắt đầu xử lý", command=start_processing).grid(row=3, column=1, pady=20)

    root.mainloop()


start_interface()
