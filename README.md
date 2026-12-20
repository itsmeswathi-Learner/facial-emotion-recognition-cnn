# 🎭 Facial Emotion Recogniser & Intelligence Hub

![Status](https://img.shields.io/badge/Status-Active-brightgreen)
![React](https://img.shields.io/badge/Frontend-React%20%2B%20Vite-blue)
![TensorFlow.js](https://img.shields.io/badge/AI-TensorFlow.js-orange)

A real-time Deep CNN-based Facial Emotion Recognition framework embedded within a fast, interactive web application. This platform identifies 7 universal human emotions instantly from a live camera feed while simultaneously monitoring for mobile phone usage/distraction.

### 🔗 Live Demo
Access the globally deployed application here: **[Facial Emotion Detection Public App](https://facial-emotion-detection-public-v2.vercel.app/)** *(No login required, works on laptops, desktops, and mobile browsers)*

## ✨ Key Features
- **Real-Time Emotion Tracking:** Instantly classifies live webcam frames into Angry, Disgust, Fear, Happy, Sad, Surprise, or Neutral.
- **Distraction & Mobile Usage Detection:** Alerts the user when a mobile phone is detected in the frame using COCO-SSD object detection.
- **AI Intelligence Hub Dashboard:**
  - **Emotion Insights Timeline:** A dynamically updating chart capturing the flow of emotions during the session.
  - **Confusion Matrix & Accuracy Graph:** Evaluates the internal benchmark logic in a highly stylized UI.
- **Privacy-First Processing:** 100% of the artificial intelligence logic runs directly inside your browser. No video streams are ever uploaded to a remote server.

## 📊 Model Results
Trained on FER2013 (7 emotion classes) and evaluated on the 7,178-image test set: **about 61.8% test accuracy** (4,436 of 7,178 images correct). Happy, Neutral and Sad are recognised best; Disgust and Fear are hardest because FER2013 has far fewer examples of them.

| Confusion Matrix | Training History (30 epochs) |
|---|---|
| ![Confusion Matrix](confusion_matrix.png) | ![Training History](training_history.png) |

## 🛠️ Technology Stack
* **Web Framework:** React.js, Vite
* **AI / ML Execution:** TensorFlow.js WebGL backend
* **Facial Analysis:** face-api.js (Landmarks & bounding boxes)
* **Object Detection:** COCO-SSD (Mobile detection)
* **Styling & UI:** Custom CSS, Recharts (Data Visualization), Lucide Icons
* **Deployment:** Vercel

## 🚀 Local Installation & Setup
If you want to run this application locally on your own machine, follow these steps:

### Prerequisites
- [Node.js](https://nodejs.org/) (v16 or higher)
- npm or yarn

### Steps
1. **Clone the repository:**
   ```bash
   git clone https://github.com/itsmeswathi-Learner/facial-emotion-recognition-cnn.git
   cd facial-emotion-recognition-cnn/fer-app
   ```

2. **Install all dependencies:**
   ```bash
   npm install
   ```

3. **Start the development server:**
   ```bash
   npm run dev
   ```

4. **Open in Browser:** 
   Navigate to `http://localhost:5173` in your web browser. Make sure you grant camera permissions!

## 🧠 Offline Model Training (Optional)
This project also includes offline Python scripts used to train the emotion model on the **FER2013** dataset.
- `train_model.py`: The Keras training script (VGG16 backbone with Batch Normalization and Dropout layers).
- The FER2013 dataset is not included in this repo because of its size. Download it from Kaggle and place it in `fer2013_data/train` and `fer2013_data/test`.

## 📄 License & Usage
This project is built for educational, research, and technical demonstration purposes. Suitable for integration into e-learning platforms, online proctoring, or driver monitoring systems.

---

## 💻 Core Code Snippets

### 1. Model Architecture (VGG16 Transfer Learning)
The offline training model uses Keras and TensorFlow to build an emotion classifier on top of the VGG16 backbone:

```python
# train_model.py - VGG16 transfer learning model
base_model = tf.keras.applications.VGG16(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)

# Freeze early layers, fine-tune the last 4
for layer in base_model.layers[:-4]:
    layer.trainable = False

model = models.Sequential([
    layers.Conv2D(3, (1, 1), padding='same', input_shape=(IMG_SIZE, IMG_SIZE, 1)),
    base_model,
    layers.Flatten(),
    layers.Dense(512, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.5),
    layers.Dense(256, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.3),
    layers.Dense(NUM_CLASSES, activation='softmax')
])
```

### 2. Real-Time Emotion Inference & Distraction Detection
The React application (`App.jsx`) uses `face-api.js` for facial bounding boxes and `COCO-SSD` to detect mobile phones in the webcam feed.

```javascript
// App.jsx - Real-Time AI Inference Loop
const dets = await faceapi.detectAllFaces(
    video,
    new faceapi.TinyFaceDetectorOptions({ inputSize: 416, scoreThreshold: 0.1 })
).withFaceLandmarks().withFaceExpressions();

if (dets && dets.length > 0) {
    const rawExps = dets[0].expressions;

    // Emotion Lock with EMA Smoothing...

    // Robust Mobile Detection with COCO-SSD
    if (cocoSsdModel) {
        const predictions = await cocoSsdModel.detect(video);
        const hasPhone = predictions.some(p => p.class === 'cell phone' && p.score > 0.6);
        if (hasPhone) setIsDistracted(true);
    }
}
```

### 3. Emotion Temporal Smoothing (EMA)
To prevent the UI from harshly flickering between emotions, the system applies an Exponential Moving Average (EMA) and dynamic threshold biasing to stabilize predictions:

```javascript
// App.jsx - EMA Smoothing Algorithm
const alpha = 0.85; // Convergence rate
const smoothed = {};

EMOTION_KEYS.forEach(k => {
    let score = rawExps[k] || 0;
    if (k === 'neutral') score *= 0.15; // Bias towards active emotions
    if (k === 'sad' || k === 'angry') score *= 1.5; // Sensitivity boost

    // Apply Exponential Moving Average
    smoothed[k] = alpha * score + (1 - alpha) * (smoothRef.current[k] || 0);
});
smoothRef.current = smoothed;
```

### 4. Eye Aspect Ratio (EAR) & Fatigue Monitoring
The system uses facial landmarks from `face-api.js` to calculate the Eye Aspect Ratio (EAR), detecting blinks and assessing user fatigue in real-time without requiring external hardware.

```javascript
// App.jsx - EAR Calculation & Blink Detection
const eyeEAR = eye =>
    (Math.hypot(eye[1].x - eye[5].x, eye[1].y - eye[5].y) +
     Math.hypot(eye[2].x - eye[4].x, eye[2].y - eye[4].y)) /
    (2 * Math.hypot(eye[0].x - eye[3].x, eye[0].y - eye[3].y));

const lm = det.landmarks;
const ear = (eyeEAR(lm.getLeftEye()) + eyeEAR(lm.getRightEye())) / 2;

setBlinkData(p => {
    let newCount = p.count;
    // Threshold for closed eyes
    if (ear < 0.22 && !blinkRef.current.isClosed) {
        newCount++;
        blinkRef.current.isClosed = true;
    } else if (ear > 0.26) {
        blinkRef.current.isClosed = false;
    }
    return { count: newCount };
});
```
