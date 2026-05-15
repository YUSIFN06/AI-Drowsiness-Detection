import cv2 as cv
from ultralytics import YOLO
from pydantic import BaseModel
import logging

class DetectionResult(BaseModel):
    class_name: str
    confidence: float
    bbox: list[float] | None = None


class ObjectDetector:
    def __init__(self, model, conf_threshold=0.5):
        self.model = model
        self.conf_threshold = conf_threshold

    def detect(self, frame):
        results = self.model(frame)
        detections = []

        for result in results:
            for box in result.boxes:
                confidence = float(box.conf.cpu().numpy().flatten()[0])
                if confidence < self.conf_threshold:
                    continue

                class_index = int(box.cls.cpu().numpy().flatten()[0])
                class_name = result.names[class_index]
                bbox = box.xyxy.cpu().numpy().flatten().tolist()

                detections.append(
                    DetectionResult(
                        class_name=class_name,
                        confidence=confidence,
                        bbox=bbox,
                    )
                )

        return detections
    
def main():
    model = YOLO('best.pt')
    detector = ObjectDetector(model)

    cap = cv.VideoCapture(0)
    if not cap.isOpened():
        print("Unable to open camera.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame from camera.")
            break

        detections = detector.detect(frame)

        for detection in detections:
            print(f"Detected {detection.class_name} with confidence {detection.confidence:.2f}")
            if detection.bbox:
                x1, y1, x2, y2 = map(int, detection.bbox)
                cv.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv.putText(frame,
                           f"{detection.class_name} {detection.confidence:.2f}",
                           (x1, max(y1 - 10, 0)),
                           cv.FONT_HERSHEY_SIMPLEX,
                           0.5,
                           (0, 255, 0),
                           2)

        cv.imshow('Frame', frame)

        if cv.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv.destroyAllWindows()

if __name__ == "__main__":
    main()