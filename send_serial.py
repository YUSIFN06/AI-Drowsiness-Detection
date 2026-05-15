import cv2 as cv
from ultralytics import YOLO
from detect import DetectionResult, ObjectDetector
import serial
import logging

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S',
                    handlers=[logging.FileHandler("serial_sender.log", encoding="utf-8"),
                              logging.StreamHandler()])

logger = logging.getLogger("SerialSender")

class SerialSender:
    def __init__(self, port, baudrate=9600):
        self.port = port
        self.baudrate = baudrate
        self.ser = None

    def connect(self):
        try:
            self.ser = serial.Serial(self.port, self.baudrate, timeout=1)
            logger.info(f"Connected to serial port {self.port} at {self.baudrate} baud.")
        except serial.SerialException as e:
            logger.error(f"Failed to connect to serial port {self.port}: {e}")
            self.ser = None
        
    def send_detection(self, detection: DetectionResult):
        if not self.ser or not self.ser.is_open:
            logger.warning("Serial port is not open. Cannot send detection.")
            return

        if detection.class_name == "Drowsy":
            message = "S"
        elif detection.class_name == "Awake":
            message = "A"
        else:
            logger.info(f"Unknown class '{detection.class_name}'; not sending serial message.")
            return

        self.ser.write(message.encode('utf-8'))
        logger.info(f"Sent to serial: {message}")
        
    def disconnect(self):
        if self.ser and self.ser.is_open:
            self.ser.close()
            logger.info(f"Disconnected from serial port {self.port}.")      

def main():
    model = YOLO('best.pt')
    detector = ObjectDetector(model)

    sender = SerialSender(port='COM8', baudrate=9600)
    sender.connect()

    cap = cv.VideoCapture(0)
    if not cap.isOpened():
        logger.error("Unable to open camera.")
        sender.disconnect()
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            logger.warning("Failed to read frame from camera.")
            break

        detections = detector.detect(frame)
        sent = False

        for detection in detections:
            if detection.class_name in {"Drowsy", "Awake"}:
                sender.send_detection(detection)
                sent = True
                break

        if not sent:
            logger.debug("No Awake/Drowsy detection for this frame.")

        for detection in detections:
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
    sender.disconnect()


if __name__ == "__main__":
    main()