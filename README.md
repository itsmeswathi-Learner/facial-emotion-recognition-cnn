# 🎭 Real-Time Facial Emotion Recognition using Deep Learning

**A deep learning system that reads a live webcam feed, recognises 7 human emotions in real time, and flags mobile phone use for online exam proctoring.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?logo=react&logoColor=61DAFB)
![Published](https://img.shields.io/badge/Published-IJRASET-brightgreen)

🔗 **[Try the live demo](https://facial-emotion-detection-public-v2.vercel.app/)** (no login, works in your browser, allow camera access)
📄 **Published paper:** International Journal for Research in Applied Science & Engineering Technology (IJRASET), Paper ID **IJRASET80520**

---

## Overview

Recognising emotions from faces is hard: expressions are subtle, lighting changes, and datasets are noisy. This B.Tech final year project trains a deep learning model on the FER2013 dataset and wraps it in an application that works live from a webcam. It also adds mobile phone detection, so it can be used to monitor attention in online exams and classes.

## Highlights

- **7 emotions** recognised: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral
- **About 61.8% test accuracy** on the 7,178-image FER2013 test set (trained on 28,709 images)
- **Transfer learning** on a VGG16 backbone with data augmentation, compared against ResNet50 and EfficientNet-B0
- **Real-time** face detection and emotion output from a live webcam
- **Mobile phone detection** for proctoring and distraction monitoring
- **Privacy-first web app:** the browser version runs fully on the user's device, and no video is uploaded
- **Peer-reviewed publication** (IJRASET)

## How It Works

**1. Model training (Python)**
FER2013 face images are augmented (rotation, shift, shear, zoom, flip) and used to train a Keras model built on a VGG16 backbone with Batch Normalization and Dropout layers. Training logs, the confusion matrix and the accuracy curves are saved.

**2. Applications**
- **Python app (`app.py`, Gradio):** loads the trained Keras model and uses OpenCV's Haar Cascade to detect faces and classify the emotion.
- **Web app (`fer-app/`, React + TensorFlow.js):** runs in the browser using face-api.js for face and expression analysis and COCO-SSD for phone detection, with an emotion timeline dashboard.

## Results

| Confusion Matrix | Training History (30 epochs) |
|---|---|
| ![Confusion Matrix](confusion_matrix.png) | ![Training History](training_history.png) |

Happy, Neutral and Sad are recognised best. Disgust and Fear are hardest, because FER2013 has far fewer examples of them, and the model often confuses Fear with Angry, Sad and Surprise.

## Tech Stack

| Area | Tools |
|---|---|
| Model training | Python, TensorFlow, Keras, VGG16, scikit-learn, Matplotlib, Seaborn |
| Computer vision | OpenCV (Haar Cascade face detection) |
| Dataset | FER2013 (35,887 grayscale 48x48 images) |
| Web app | React, Vite, TensorFlow.js, face-api.js, COCO-SSD, Recharts |
| Python app | Gradio |
| Deployment | Vercel |

## Project Structure

| Path | What it is |
|---|---|
| `train_model.py` | Trains and evaluates the emotion model |
| `app.py` | Python app that runs the trained model |
| `fer-app/` | React web app (the live demo) |
| `models/` | Trained model file |
| `confusion_matrix.png`, `training_history.png` | Evaluation results |
| `project_documentation.md` | Full project report |

## Run It Locally

**Web app**
```bash
git clone https://github.com/itsmeswathi-Learner/facial-emotion-recognition-cnn.git
cd facial-emotion-recognition-cnn/fer-app
npm install
npm run dev
```
Open `http://localhost:5173` and allow camera access. Needs [Node.js](https://nodejs.org/) v16 or higher.

**Python app**
```bash
pip install -r requirements.txt
python app.py
```

**Retrain the model**
1. Download FER2013 (image folders version) from Kaggle.
2. Place it in `fer2013_data/train` and `fer2013_data/test` (not included here because of its size).
3. Run `python train_model.py`.

## Core Code

<details>
<summary><b>Click to view key code snippets</b></summary>

### Model architecture (VGG16 transfer learning)
```python
# train_model.py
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

### Real-time inference and phone detection
```javascript
// fer-app/src/App.jsx
const dets = await faceapi.detectAllFaces(
    video,
    new faceapi.TinyFaceDetectorOptions({ inputSize: 416, scoreThreshold: 0.1 })
).withFaceLandmarks().withFaceExpressions();

if (dets && dets.length > 0) {
    const rawExps = dets[0].expressions;

    if (cocoSsdModel) {
        const predictions = await cocoSsdModel.detect(video);
        const hasPhone = predictions.some(p => p.class === 'cell phone' && p.score > 0.6);
        if (hasPhone) setIsDistracted(true);
    }
}
```

### Emotion smoothing (exponential moving average)
Stops the output from flickering between emotions.
```javascript
const alpha = 0.85;
const smoothed = {};

EMOTION_KEYS.forEach(k => {
    let score = rawExps[k] || 0;
    if (k === 'neutral') score *= 0.15;
    if (k === 'sad' || k === 'angry') score *= 1.5;
    smoothed[k] = alpha * score + (1 - alpha) * (smoothRef.current[k] || 0);
});
smoothRef.current = smoothed;
```

### Eye Aspect Ratio (blink and fatigue monitoring)
```javascript
const eyeEAR = eye =>
    (Math.hypot(eye[1].x - eye[5].x, eye[1].y - eye[5].y) +
     Math.hypot(eye[2].x - eye[4].x, eye[2].y - eye[4].y)) /
    (2 * Math.hypot(eye[0].x - eye[3].x, eye[0].y - eye[3].y));

const ear = (eyeEAR(lm.getLeftEye()) + eyeEAR(lm.getRightEye())) / 2;
// ear < 0.22 counts as a closed eye, ear > 0.26 as open
```

</details>

## Possible Improvements

- Better accuracy on Fear and Disgust using class balancing and more data
- Faster real-time performance on low-end devices
- Combining face, voice and text for multimodal emotion recognition

## Team and Publication

Final year B.Tech project (Computer Science & Engineering, IoT), R.V.R. & J.C. College of Engineering, by **Swathi Lakshmi Gurram**, Vaishnavi Kowtarapu, Madhu Hasini and Srivaishnavi Barma.

Published in IJRASET, Paper ID **IJRASET80520**.

## License

Built for educational and research purposes.
