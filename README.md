# YOLO Document Layout Detector

This project implements a **production-ready document layout detection system** using **YOLOv11** to detect structural components in document images, including:

- Text blocks  
- Figures  
- Tables  

The system is designed with a complete deployment pipeline, including backend API development, containerization, and cloud integration.

---

## Key Features

- Custom-trained **YOLOv11** model for document structure detection  
- Flask-based REST API for inference  
- Bounding box visualization with confidence scores  
- Dark-themed web interface with side-by-side original and predicted image comparison  
- Dockerized application for environment consistency  
- AWS ECR integration for cloud-ready deployment  

---

## Tech Stack

- **Python**
- **Ultralytics YOLOv11**
- **OpenCV**
- **Flask**
- **Docker**
- **AWS ECR**

---

## Project Architecture

Client (Web UI)  
↓  
Flask API (/predict)  
↓  
YOLOv11 Inference Engine  
↓  
Annotated Image + JSON Response  

---

## Use Cases

- Document digitization pipelines  
- Automated document parsing  
- Intelligent document processing (IDP)  
- Layout-aware OCR preprocessing  
- Research in document AI  

