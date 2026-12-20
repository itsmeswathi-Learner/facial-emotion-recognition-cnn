# 🧠 Facial Emotion Recogniser - User Guide & Documentation

Welcome to the **Facial Emotion Recogniser**! This application is an advanced biometric suite designed to monitor your emotions, focus levels, and even your heart rate using nothing but your webcam.

This guide explains every feature of the app in simple terms, so you can understand exactly what is happening behind the scenes.

---

## 🌟 1. Facial Emotion Recognition
**What it does**: It looks at your face and tells you if you are feeling Happy, Sad, Angry, Neutral, or Surprised in real-time.

### 🔬 Working Principle: The "Grid of Dots"
Imagine your face is covered by a net of 68 invisible dots (landmarks).
- When you **smile**, the dots around your mouth move up and out.
- When you are **surprised**, the dots on your eyebrows shoot upward.
- When you are **angry**, the dots between your eyes pinch together.

**The Tech**: The AI has seen millions of photos of people making faces. It compares the "geometry" of your dots to its memory and says, "This looks 99% like a happy face!"

---

## 📱 2. Robust Mobile Detection
**What it does**: It detects if you are holding a mobile phone in front of the camera or holding it to your ear.

### 🔬 Working Principle: The "Electronic Eye" (COCO-SSD)
The system uses a separate AI model trained specifically to recognise objects.
- It doesn't just "guess"; it actually searches the video frames for the distinct shape of a **cell phone**.
- **Example**: Even if the phone is partially hidden by your hand, the AI recognizes the glass screen, the buttons, and the overall rectangle shape to confirm you are distracted.

---

## 🫀 3. Cardiac Pulse (rPPG)
**What it does**: It measures your heart rate (pulse) without you having to wear a watch or a chest strap.

### 🔬 Working Principle: The "Invisible Blush"
Every time your heart beats, blood is pumped into your face. This makes your skin change color by a tiny, tiny amount (mostly a shift in the Green color channel).
- You can't see this with your eyes, but the camera is very sensitive to light.
- **The Process**: The app looks at a small patch on your **forehead**. It measures how much green light is being reflected. As blood flows in and out with every beat, the "greenness" goes up and down.
- **Example**: If the graph is spiking, your heart is beating faster!

---

## 🎯 4. Attention Map & Gaze Tracking
**What it does**: It shows you exactly where your face is pointing and how much your attention is "drifting."

### 🔬 Working Principle: The "Flashlight Effect"
Think of your face as a flashlight pointing at the screen. 
- The system calculates the "Heatmap" by tracking the center point of your face.
- If you look down at your desk or away to a second monitor, the "dots" on the heatmap move away from the center.
- **Example**: A tight cluster of dots in the middle means you are highly focused on the camera/screen. Scattered dots mean you were looking all over the room!

---

## 😴 5. Biometric Indicators (Eye Fatigue)
**What it does**: It tells you if you are getting tired or if your eyes are strained.

### 🔬 Working Principle: The EAR (Eye Aspect Ratio)
The AI calculates a number called EAR by measuring the distance between your upper and lower eyelids.
- **Blinking**: When the distance becomes zero, it counts as a blink.
- **Fatigue**: If you start blinking very frequently, or if your eyes stay "half-closed" for a long time, the system detects "Eye Fatigue."
- **Visible Metric**: You can see your live **Eye Fatigue %** in the sidebar. If it stays high, the system will suggest a break.
- **Example**: If you haven't blinked in a minute, or if you are squinting, the app might suggest a "5-minute break."

---

## 📊 6. Session Intelligence Reports
**What it does**: After you finish a recording, it gives you a beautiful "Report Card" of your session.

### ⚖️ Working Principle: The "History Record"
While you are recording, the system saves a "snapshot" of your data every half-second:
- **Mobile Usage**: It logs the exact second you picked up your phone and the second you put it down.
- **Emotion Timeline**: It creates a chart showing how your mood changed (e.g., "Started Neutral, ended Happy").
- **Example**: If you want to know if you were distracted during a 1-hour study session, the report will show a section called "MOBILE USAGE SUMMARY" with a list like: *10:05 AM - 10:07 AM (2 minutes of usage).*

---

## 🚀 How to Get Started
1. **Initialize Scanner**: This loads the AI "brains" into your browser.
2. **Start Session**: Click this to begin tracking and recording data.
3. **Be Natural**: Go about your work. The system will monitor everything in the background.
4. **Stop & Review**: When you're done, click Stop. Your Full Session Intelligence Report will appear automatically!

---

*Made with ❤️ for high-precision biometric analysis.*
