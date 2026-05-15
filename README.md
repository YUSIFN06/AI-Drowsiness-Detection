# AI-Drowsiness-Detection
This project implements an AI-based driver drowsiness detection system.

## Project Overview
This project implements an **AI-based driver drowsiness detection system**. It detects if the driver is sleepy using a webcam and sends signals to an Arduino to trigger a buzzer alert. The AI model is trained using **YOLOv8** for real-time sleep detection.

---

## Features
- Real-time drowsiness detection via webcam
- Serial communication with Arduino to trigger buzzer
- YOLOv8-based pre-trained AI model (`best.pt`) for sleep detection

---

## Code Overview

### `detect.py`
- Captures frames from the webcam.
- Uses the YOLOv8 pre-trained AI model (`best.pt`) to detect driver drowsiness.
- Sends `'S'` if the driver is sleeping, `'A'` if awake via Serial to Arduino.

### `send_serial.py`
- Handles Serial communication with Arduino.
- Ensures buzzer triggers immediately when AI detects sleepiness.