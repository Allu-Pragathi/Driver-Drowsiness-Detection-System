# 🚗 Driver Drowsiness Detection System

Driver Drowsiness Detection System is a real-time machine learning and computer vision solution designed to identify signs of driver fatigue through eye-blink and facial landmark tracking. The system analyzes video input from a webcam, detects prolonged eye closure, and triggers an alert to help prevent accidents caused by drowsiness. This project demonstrates the application of deep learning and computer vision for safety-critical real-world use cases.

---

## 🌟 Features
- Real-time monitoring of eye activity using webcam feed
- Eye Aspect Ratio (EAR) and CNN-based hybrid detection approach
- 94% model accuracy with smooth real-time inference
- Audio alarm triggered when drowsiness is detected
- Support for USB/laptop webcams
- Processed 10,000+ frame dataset for training

---

## 🧠 System Workflow
1. Face and eye regions are detected using OpenCV and Dlib’s 68 facial landmarks.
2. Eye Aspect Ratio (EAR) calculates eye closure level and blink duration.
3. CNN model classifies frames as “Drowsy” or “Alert”.
4. If EAR remains below threshold for a defined time, an alarm is triggered.

---

## 🛠 Technologies Used
| Category | Tools |
|----------|-------|
| Programming | Python |
| Computer Vision | OpenCV, Dlib |
| Deep Learning | TensorFlow / Keras, CNN |
| Scientific Computing | NumPy, Pandas |
| Visualization | Matplotlib |
| Hardware | Webcam |

---

## 📊 Model Performance
| Metric | Result |
|--------|--------|
| Dataset Size | 10,000+ images |
| Accuracy | **94%** |
| Latency | **~19 ms per frame** |

---

## 📂 Project Structure
Driver-Drowsiness-Detection/
│── dataset/
│── model/
│ └── drowsiness_cnn.h5
│── src/
│ ├── detect.py
│ ├── train_model.py
│ ├── utils.py
│── alarm.wav
│── requirements.txt
└── README.md


---

## 🚀 Installation
### Clone Repository
```bash
git clone https://github.com/yourusername/driver-drowsiness-detection.git
cd driver-drowsiness-detection
```

## Install Dependencies
```bash
pip install -r requirements.txt
```

## Run Application
```bash
python src/detect.py
```
## 📈 Future Improvements
---
- Yawn detection using mouth aspect ratio
- Multi-face detection for public transport scenarios
- ONNX / TensorRT optimization for edge deployment
- Mobile app extension using Flutter / React Native
- Cloud-based analytics dashboard
---

🌍 Real-World Impact
---
- According to international road safety studies, 20–30% of fatal road accidents occur due to driver fatigue.
- This project aims to enhance road safety through affordable, accessible technology that alerts drivers before accidents occur.
---
🧑‍💻 Author

Allu Pragathi

📧 Email: allupragathi@gmail.com

🔗 LinkedIn: [https://linkedin.com/in/allu-pragathi](https://www.linkedin.com/in/allu-pragathi-0a3362259/)

💻 GitHub: [https://github.com/allu-pragathi](https://github.com/Allu-Pragathi)
