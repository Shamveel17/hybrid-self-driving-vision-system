# Real-Time Hybrid Vision System for Self-Driving Car Capabilities

## Project Overview

This project presents a real-time self-driving car vision and control simulation developed for the Digital Image Processing Complex Engineering Problem. The system combines classical image processing techniques with deep learning-based object detection to make basic autonomous driving decisions.

The main objective of the project is to detect road lanes, identify obstacles, analyze the driving environment, and generate a directional decision such as moving forward, turning left, turning right, slowing down, or stopping.

The project is designed to run on a PC using video input and display real-time visual feedback, including lane markings, object detection boxes, center-zone analysis, FPS, and final driving decisions.

---

## Main Features

- Real-time video processing
- Classical lane detection using image processing
- YOLOv8-based object detection
- Center-zone obstacle analysis
- Near-object detection based on bounding box area
- Lane offset calculation
- Rule-based decision-making engine
- FPS monitoring
- Dashboard-style output display
- Modular code structure for easy understanding and modification

---

## Technologies Used

- Python
- OpenCV
- NumPy
- Ultralytics YOLOv8
- Classical Digital Image Processing techniques

---

## Project Structure

```text
project/
│
├── main.py
├── lane_detection.py
├── object_detection.py
├── decision_engine.py
├── metrics.py
├── yolov8n.pt
├── README.md
│
└── data/