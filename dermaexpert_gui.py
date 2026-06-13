# DermaExpert – Full Expert System with Rule-Based Advice for Acne Types

import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk, ImageOps
import numpy as np
from keras.models import load_model

# Load Teachable Machine model
model = load_model("keras_Model.h5", compile=False)
class_names = [
    line.strip().split(" ", 1)[1].lower() if " " in line else line.strip().lower()
    for line in open("labels.txt", "r").readlines()
]
label_aliases = {
    "cystic": "cystic acne",
    "whitehead": "whiteheads",
    "blackhead": "blackheads",
    "papule": "papules",
    "pustule": "pustules",
    "healthy": "healthy skin",
    "healthy_skin": "healthy skin",
    "fungal": "fungal acne",          
    "fungal_acne": "fungal acne"       
}


def classify_image(img_path):
    image = Image.open(img_path).convert("RGB")
    size = (224, 224)
    image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)
    image_array = np.asarray(image)
    normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1
    data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
    data[0] = normalized_image_array
    prediction = model.predict(data)
    index = np.argmax(prediction)
    class_name = class_names[index].strip().lower()
    acne_type = label_aliases.get(class_name, class_name)
    confidence = prediction[0][index]
    return acne_type, confidence

def get_advice(acne_type, symptoms, skin_type=None):
    s = set(symptoms)

    # WHITEHEADS
    if acne_type == "whiteheads":
        if not s:
            return "Use a salicylic acid cleanser and avoiding heavy creams to manage and prevent pore blockage."
        if s == {"burn"}:
            return "Whiteheads typically do not cause burning. Suggest rechecking input, and consult a dermatologist if discomfort persists."
        if s == {"pain"}:
            return "Whiteheads are usually not painful. Recommend reviewing other possible acne types, and consult a dermatologist."
        if s == {"itch"}:
            return "Whiteheads rarely cause itching. Recommend avoiding scratching the area, and consult a dermatologist if irritation continues."
        if s == {"burn", "pain"}:
            return "These symptoms are uncommon for whiteheads. Recommend stopping active treatments, and consult a dermatologist for further evaluation."
        if s == {"burn", "itch"}:
            return "These symptoms may indicate an allergic or irritant reaction. Recommend stopping current skincare, and consult a dermatologist."
        if s == {"pain", "itch"}:
            return "Monitor the condition closely. Recommend using soothing skincare, and consult a dermatologist as this may suggest misclassification or sensitivity."
        if s == {"burn", "pain", "itch"}:
            return "Discontinue all active skincare products, apply a calming barrier cream, and immediately consult a dermatologist—these combined symptoms may indicate severe irritation or infection."

     # FUNGAL ACNE
    elif acne_type == "fungal acne":
        if not s:
            return "Fungal acne usually presents with itchiness or tingling. If you're not experiencing any symptoms, monitor closely and re-check your input or diagnosis."
        if s == {"itch", "burn", "pain"}:
            return "You may be experiencing a severe case of fungal acne. Use an antifungal wash immediately, avoid all oil-based products, and consult a dermatologist for antifungal medication."
        if s == {"itch", "burn"}:
            return "Fungal acne with itching and burning can be relieved using an antifungal cleanser twice daily. Avoid heavy moisturizers and humid environments."
        if s == {"itch", "pain"}:
            return "This may be a misdiagnosed condition as fungal acne rarely causes pain. Use a sulfur-based cleanser for the itch, but also consider checking for cystic acne."
        if s == {"burn", "pain"}:
            return "Unusual burning and pain may signal a different condition. Use a mild antifungal cream, stop exfoliating products, and consult a dermatologist if the pain continues."
        if s == {"itch"}:
            return "Itching is the most common symptom of fungal acne. Use a ketoconazole-based cleanser daily and avoid sweating or occlusive clothing."
        if s == {"burn"}:
            return "Burning sensation may indicate irritation. Use a gentle antifungal cream and stop using products with alcohol or fragrances."
        if s == {"pain"}:
            return "Pain is not typical in fungal acne. Please double-check your acne type or consult a dermatologist to rule out bacterial or cystic acne."

    # BLACKHEADS
    elif acne_type == "blackheads":
        if not s:
            return "Use a salicylic acid cleanser and avoiding heavy creams to reduce clogged pores and prevent formation of more blackheads."
        if s == {"burn"}:
            return "Blackheads typically do not cause burning. Suggest rechecking input, and consult a dermatologist if irritation persists."
        if s == {"pain"}:
            return "Blackheads are not usually painful. Recommend consult a dermatologist if needed."
        if s == {"itch"}:
            return "Itching is uncommon with blackheads. Suggest monitoring for irritation, and consult a dermatologist if symptoms persist."
        if s == {"burn", "pain"}:
            return "These symptoms are atypical for blackheads. Recommend stopping any new skincare products, and consult a dermatologist."
        if s == {"burn", "itch"}:
            return "Possible allergic or irritant reaction. Suggest discontinuing harsh products, and consult a dermatologist."
        if s == {"pain", "itch"}:
            return "Review product use, avoid scratching, and consult a dermatologist as this combination is uncommon for blackheads."
        if s == {"burn", "pain", "itch"}:
            return "Stop all active treatments immediately, apply a calming product, and consult a dermatologist as symptoms do not match typical blackheads."

      # PAPULES
    elif acne_type == "papules":
        if not s:
            return "Use a gentle cleanser and non-comedogenic moisturizer to prevent further irritation."
        if s == {"burn"}:
            return "Stop active skincare products and applying a soothing cream with ingredients such as centella asiatica or aloe vera."
        if s == {"pain"}:
            return "Apply an over-the-counter anti-inflammatory gel and avoiding pressure or touching the area."
        if s == {"itch"}:
            return "Use calming, fragrance-free skincare products and advise not to scratch the skin to prevent damage or infection."
        if s == {"itch", "pain"}:
            return "Apply a soothing anti-inflammatory gel and avoid scratching or pressing the area, and use a cool compress to relieve both sensations."
        if s == {"pain", "burn"}:
            return "Stop any active treatments and applying a calming moisturizer with ceramides, and avoiding sun exposure or heat."
        if s == {"burn", "itch"}:
            return "Switch to hypoallergenic, fragrance-free skincare, apply a barrier-repair cream and rinse the face with cool water to reduce irritation."
        if s == {"itch", "pain", "burn"}:
            return "Stop all active skincare ingredients and using only calming and applying a cold compress."

      # PUSTULES
    elif acne_type == "pustules":
        if not s:
            return "Cleanse twice daily with a gentle, non-comedogenic face wash and using benzoyl peroxide to reduce bacterial buildup."
        if s == {"itch"}:
            return "Use a mild, fragrance-free cleanser and applying a soothing gel while avoiding scratching."
        if s == {"pain"}:
            return "Use a topical antibacterial treatment like benzoyl peroxide and avoiding pressure on the pustules."
        if s == {"burn"}:
            return "Stop any exfoliants or active ingredients, applying a calming moisturizer and rinsing with cool water."
        if s == {"itch", "pain"}:
            return "Use a gentle antibacterial treatment, avoid touching or picking the skin and apply a soothing product to reduce both inflammation and itch."
        if s == {"pain", "burn"}:
            return "Stop irritating products, using a healing cream with barrier-repair properties, and avoiding heat or sun exposure."
        if s == {"burn", "itch"}:
            return "Use a calming, hypoallergenic moisturizer and rinse with cool water to soothe skin."
        if s == {"itch", "pain", "burn"}:
            return "Stop all active skincare, applying a fragrance-free recovery cream, using cold compresses, and consulting a dermatologist to rule out skin barrier damage or allergic reactions."

     # CYSTIC ACNE
    elif acne_type in ["cystic", "cystic acne"]:
        if not s:
            return "Start a dermatologist-approved treatment plan with products like benzoyl peroxide or retinoids, and monitor closely, as cystic acne may develop deeper symptoms over time."
        if s == {"burn"}:
            return "Use a gentle cleanser, avoid scrubbing, apply a cold compress, and consult a dermatologist as burning may indicate irritation."
        if s == {"pain"}:
            return "Use an anti-inflammatory treatment (e.g., benzoyl peroxide), avoid popping the acne, and consult a dermatologist as cystic acne often causes deep painful lesions."
        if s == {"itch"}:
            return "Use a calming skincare product (e.g., niacinamide), avoid scratching the area, and monitor the condition but if itching persists, consult a dermatologist."
        if s == {"burn", "pain"}:
            return "Immediate use of a gentle cleanser, stop all active treatments temporarily, apply cold compress, and consult a dermatologist to prevent further damage."
        if s == {"burn", "itch"}:
            return "Stop any irritating skincare products, using hypoallergenic moisturizers, and consulting a dermatologist for possible allergic reaction or skin sensitivity."
        if s == {"pain", "itch"}:
            return "Apply a cold compress, using non-comedogenic soothing products, and seeking dermatologist advice as this may indicate inflammation."
        if s == {"burn", "pain", "itch"}:
            return "Discontinue all active skincare products, apply a calming barrier cream, and immediately consult a dermatologist as these combined symptoms may indicate severe irritation or infection."

    # HEALTHY SKIN
    elif acne_type == "healthy skin":
        if not s:
            return "Maintain a simple skincare routine with gentle cleanser, moisturizer, and sunscreen to support long-term skin health."
        if s == {"burn"}:
            return "Burning is not typical for healthy skin. Suggest rechecking recent product use, and consult a dermatologist if irritation continues."
        if s == {"pain"}:
            return "Pain is not normal for healthy skin. Recommend reviewing recent skincare or triggers, and consult a dermatologist if it persists."
        if s == {"itch"}:
            return "Itching may indicate dryness, allergy, or sensitivity. Suggest using a gentle moisturizer and consult a dermatologist if needed."
        if s == {"burn", "pain"}:
            return "These symptoms are not consistent with healthy skin. Recommend stopping new skincare products, and consult a dermatologist."
        if s == {"pain", "itch"}:
            return "This combination may signal irritation or a mild allergic reaction. Recommend using soothing products, and consult a dermatologist."
        if s == {"burn", "itch"}:
            return "This may be caused by product irritation. Suggest discontinuing potential irritants, and consult a dermatologist."
        if s == {"burn", "pain", "itch"}:
            return "Discontinue all skincare actives, apply a calming moisturizer, and consult a dermatologist as these symptoms are not typical for healthy skin."

    return "⚠ Unable to generate advice. Please check your input or consult a skin expert."

class DermaExpertGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("DermaExpert – Acne Diagnosis Expert System")
        self.image_path = ""

        self.frame = tk.Frame(root, padx=20, pady=20)
        self.frame.pack()

        tk.Label(self.frame, text="DermaExpert – AI & Rule-Based Skin Diagnosis", font=("Arial", 14, "bold")).pack(pady=10)
        tk.Button(self.frame, text="Upload Acne Image", command=self.upload_image, bg="#4CAF50", fg="white").pack(pady=10)
        self.image_preview = tk.Label(self.frame)
        self.image_preview.pack()

        tk.Label(self.frame, text="Select Symptoms:", font=("Arial", 12)).pack(pady=(15, 5))
        self.symptom_vars = {"pain": tk.IntVar(), "itch": tk.IntVar(), "burn": tk.IntVar()}
        for symptom in self.symptom_vars:
            tk.Checkbutton(self.frame, text=symptom.capitalize(), variable=self.symptom_vars[symptom]).pack(anchor="w")

        tk.Button(self.frame, text="Diagnose", command=self.diagnose, bg="#2196F3", fg="white").pack(pady=15)
        self.result_text = tk.Text(self.frame, height=12, width=60, wrap="word", fg="blue")
        self.result_text.pack(pady=10)
        self.result_text.config(state="disabled")

    def upload_image(self):
        file_path = filedialog.askopenfilename()
        if file_path:
            self.image_path = file_path
            img = Image.open(file_path)
            img.thumbnail((300, 300))
            img = ImageTk.PhotoImage(img)
            self.image_preview.config(image=img)
            self.image_preview.image = img

    def diagnose(self):
        selected_symptoms = [s for s, var in self.symptom_vars.items() if var.get() == 1]
        if not self.image_path:
            messagebox.showwarning("Missing Image", "Please upload an image.")
            return

        acne_type, confidence = classify_image(self.image_path)
        advice = get_advice(acne_type, selected_symptoms)
        if confidence < 0.7:
            advice += "\n\n⚠️ Warning: Prediction confidence is low. Please consult a dermatologist."
        result = (
            f"🤖 Predicted Acne Type: {acne_type}\n"
            f"🧠 Confidence: {confidence:.2f}\n\n"
            f"📋 Advice:\n{advice}"
        )
        self.result_text.config(state="normal")
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert(tk.END, result)
        self.result_text.config(state="disabled")

if __name__ == "__main__":
    root = tk.Tk()
    app = DermaExpertGUI(root)
    root.mainloop()
