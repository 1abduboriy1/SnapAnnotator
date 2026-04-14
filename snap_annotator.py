import cv2
import base64
import requests
import threading
import tkinter as tk
from tkinter import simpledialog, messagebox
from PIL import Image, ImageTk

# Configuration
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "moondream"

class SnapAnnotator:
    def __init__(self, root):
        self.root = root
        self.root.title("📸 SnapAnnotator | Edge AI Vision Pipeline")
        self.root.geometry("600x750")
        self.root.configure(bg="#1e1e1e")

        # UI Setup
        self.canvas = tk.Canvas(root, width=512, height=512, bg="black", highlightthickness=0)
        self.canvas.pack(pady=10)

        self.btn_capture = tk.Button(
            root, text="Capture Frame (Spacebar)", 
            command=self.capture_frame, 
            bg="#007acc", fg="white", font=("Arial", 12, "bold")
        )
        self.btn_capture.pack(pady=5)

        self.info_text = tk.Text(root, height=4, width=65, bg="#2d2d2d", fg="#d4d4d4", font=("Consolas", 10))
        self.info_text.pack(pady=5)
        self.info_text.insert(tk.END, "Waiting for capture...\nPress Space or click 'Capture'.")

        self.obj_frame = tk.Frame(root, bg="#1e1e1e")
        self.obj_frame.pack(pady=5)

        # Hardware/Pipeline State
        self.video_source = 0
        self.vid = cv2.VideoCapture(self.video_source)
        self.current_image_b64 = None
        self.delay = 15 # ms for webcam refresh

        # Bind spacebar
        self.root.bind('<space>', lambda e: self.capture_frame())
        
        # Start Sensor Feed
        self.update_sensor_feed()

    def update_sensor_feed(self):
        """Pipeline Step 1: Sensor Feed"""
        ret, frame = self.vid.read()
        if ret:
            # Pipeline Step 2: ISP (Image Signal Processing - basic color correction/resize)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_resized = cv2.resize(frame, (512, int(512 * (frame.shape[0] / frame.shape[1]))))
            
            # Display
            self.photo = ImageTk.PhotoImage(image=Image.fromarray(frame_resized))
            self.canvas.create_image(256, 256, image=self.photo, anchor=tk.CENTER)
            
        self.root.after(self.delay, self.update_sensor_feed)

    def capture_frame(self):
        """Pipeline Step 3: Memory & Pre-processing"""
        ret, frame = self.vid.read()
        if not ret: return

        # Resize to 512px max to prevent VLM bottleneck (Latency optimization)
        h, w = frame.shape[:2]
        scale = 512.0 / max(h, w)
        resized = cv2.resize(frame, (int(w * scale), int(h * scale)))

        # Encode to Base64
        _, buffer = cv2.imencode('.jpg', resized)
        self.current_image_b64 = base64.b64encode(buffer).decode('utf-8')

        # Update UI state
        self.info_text.delete(1.0, tk.END)
        self.info_text.insert(tk.END, "Inference running... (Sending frame to Moondream)")
        for widget in self.obj_frame.winfo_children():
            widget.destroy()

        # Pipeline Step 4: Inference (Async to avoid blocking UI)
        threading.Thread(target=self.run_inference, daemon=True).start()

    def run_inference(self):
        """Pipeline Step 4: Inference via Local VLM"""
        # Strictly structured prompt to force parsable output
        prompt = (
            "Analyze this image. First, provide a one-sentence description starting with 'Description:'. "
            "Then, provide a comma-separated list of 3 to 5 main objects visible, starting with 'Objects:'."
        )
        
        payload = {
            "model": MODEL,
            "prompt": prompt,
            "stream": False,
            "images": [self.current_image_b64]
        }

        try:
            response = requests.post(OLLAMA_URL, json=payload)
            response.raise_for_status()
            result = response.json().get("response", "")

            # Output Parsing
            description = "No description extracted."
            objects = []

            for line in result.split('\n'):
                if line.lower().startswith("description:"):
                    description = line.split(":", 1)[1].strip()
                elif line.lower().startswith("objects:"):
                    obj_str = line.split(":", 1)[1].strip()
                    objects = [o.strip() for o in obj_str.split(',') if o.strip()]

            # Fallback if model hallucinates formatting
            if not objects and len(result) > 0:
                description = result
                objects = ["Query Whole Image"]

            self.root.after(0, self.update_actions, description, objects)

        except Exception as e:
            self.root.after(0, self.show_error, str(e))

    def update_actions(self, description, objects):
        """Pipeline Step 5: Action (Update UI and prep follow-ups)"""
        self.info_text.delete(1.0, tk.END)
        self.info_text.insert(tk.END, f"Frame Description:\n{description}")

        tk.Label(self.obj_frame, text="Detected Objects (Click to ask!):", bg="#1e1e1e", fg="#007acc", font=("Arial", 10, "bold")).pack()
        
        btn_container = tk.Frame(self.obj_frame, bg="#1e1e1e")
        btn_container.pack(pady=5)

        for obj in objects:
            btn = tk.Button(
                btn_container, text=obj, 
                command=lambda o=obj: self.ask_followup(o),
                bg="#333333", fg="white", relief=tk.GROOVE
            )
            btn.pack(side=tk.LEFT, padx=3)

    def ask_followup(self, target_obj):
        question = simpledialog.askstring("Follow-up", f"What do you want to know about the '{target_obj}'?")
        if question:
            self.info_text.delete(1.0, tk.END)
            self.info_text.insert(tk.END, f"Asking Moondream about: {target_obj}...\n")
            threading.Thread(target=self.send_followup, args=(question,), daemon=True).start()

    def send_followup(self, question):
        payload = {
            "model": MODEL,
            "prompt": question,
            "stream": False,
            "images": [self.current_image_b64]
        }
        try:
            response = requests.post(OLLAMA_URL, json=payload)
            response.raise_for_status()
            answer = response.json().get("response", "")
            self.root.after(0, lambda: self.info_text.insert(tk.END, f"\nMoondream: {answer}"))
        except Exception as e:
            self.root.after(0, self.show_error, str(e))

    def show_error(self, err_msg):
        self.info_text.delete(1.0, tk.END)
        self.info_text.insert(tk.END, f"ERROR: Ensure Ollama is running & Moondream is pulled.\nDetails: {err_msg}")

    def __del__(self):
        if self.vid.isOpened():
            self.vid.release()

if __name__ == "__main__":
    root = tk.Tk()
    app = SnapAnnotator(root)
    root.mainloop()