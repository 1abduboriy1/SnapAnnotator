# SnapAnnotator: Edge Vision Pipeline Simulator

Hey friends! 👋 Welcome to **SnapAnnotator**. 

I built this project to simulate what it actually feels like to work with edge AI hardware pipelines (think Raspberry Pi + Coral, or a Jetson Nano). When working with edge devices, you realize quickly that computer vision isn't just magic—it's a strict pipeline: **Sensor → ISP → Memory → Inference → Action.** SnapAnnotator mimics this entire flow right on your laptop. You point your webcam, press spacebar, and a local Vision-Language Model (`moondream` running via `ollama`) rips through the frame to tell you what it sees. 

The best part? It parses the output and turns the detected objects into clickable UI buttons. Click an object, ask a question, and have a chat with your local AI about exactly what's sitting on your desk.

## The Tech Stack
* **Ollama (moondream)**: Local, offline, crazy-fast vision language inference.
* **OpenCV**: Acting as our camera sensor and ISP (handling the scaling and color space translation).
* **Tkinter**: Because terminal logs are boring and clicking buttons is fun.
* **Base64 + Requests**: Getting our frames from memory to the model.

## Getting Started

1. **Get Ollama running & grab the model.**
   Moondream is incredibly capable but super lightweight (~800 MB). Open your terminal and run:
   ```bash
   ollama pull moondream