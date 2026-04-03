import tkinter as tk
from tkinter import messagebox
import joblib

# 1. Load the "Saved Brain"
model = joblib.load('spam_model.pkl')
tfidf = joblib.load('tfidf_vectorizer.pkl')

def check_message():
    user_input = text_entry.get("1.0", "end-1c")
    if not user_input.strip():
        messagebox.showwarning("Input Error", "Please enter a message!")
        return
    
    # Transform and Predict
    data = tfidf.transform([user_input])
    prediction = model.predict(data)
    
    if prediction[0] == 1:
        result_label.config(text="⚠️ SPAM DETECTED", fg="red")
    else:
        result_label.config(text="✅ MESSAGE IS SAFE", fg="green")

# 2. Setup the Window
root = tk.Tk()
root.title("AI SMS Spam Detector")
root.geometry("400x300")

tk.Label(root, text="Enter SMS Message below:", font=("Arial", 12)).pack(pady=10)
text_entry = tk.Text(root, height=5, width=40)
text_entry.pack(pady=10)

check_btn = tk.Button(root, text="Scan Message", command=check_message, bg="blue", fg="white")
check_btn.pack(pady=10)

result_label = tk.Label(root, text="", font=("Arial", 14, "bold"))
result_label.pack(pady=20)

root.mainloop()