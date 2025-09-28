import cv2
import time
from ultralytics import YOLO

#yolo11 ka model load kia
model = YOLO("yolov11n.pt")

# video ka path 
video_path = "test_videos/2.mp4"
cap = cv2.VideoCapture(video_path)

# variable inititalize kie for calculation
frame_count = 0
start_time = time.time()

# looping through video frames
while cap.isOpened():
  
    success, frame = cap.read()

    if success:
        # start timings
        frame_start_time = time.time()

        # Run YOLO11 tracking on the frame
        results = model.track(frame, classes=0, persist=True, save=True)

        # annotation
        annotated_frame = results[0].plot()

        # time calculate to process frame
        frame_process_time = time.time() - frame_start_time

        # Update frame count
        frame_count += 1

        # Calculate FPS
        elapsed_time = time.time() - start_time
        if elapsed_time > 0:
            fps = frame_count / elapsed_time
        else:
            fps = 0

       
        cv2.putText(annotated_frame, f"FPS: {fps:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Processing Time: {frame_process_time:.4f} s",
                    (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

          # Display the annotated frame
        cv2.imshow("YOLO11 Tracking", annotated_frame)

        # Break  loop agar 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    else:
       
        break


cap.release()
cv2.destroyAllWindows()
