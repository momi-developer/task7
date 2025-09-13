# Fake News Detection with Evaluation + Tkinter GUI (fixed version)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tkinter import Tk, Label, Text, Button, END, Toplevel

# ---------------- STEP 1: Load Dataset ----------------
df = pd.read_csv("WELFake_Dataset.csv")
df = df.fillna('')

# Convert text column to string (important fix)
X = df['text'].astype(str)
y = df['label']

# ---------------- STEP 2: Split & Vectorize ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# TF-IDF with feature limit for speed
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7, max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# ---------------- STEP 3: Train Model ----------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# ---------------- STEP 4: Evaluation ----------------
y_pred = model.predict(X_test_tfidf)
acc = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, digits=3)
conf_matrix = confusion_matrix(y_test, y_pred)

# ---------------- STEP 5: Tkinter GUI ----------------
def check_news():
    input_text = text_box.get("1.0", END).strip()
    if input_text == "":
        result_label.config(text="Please enter some news text!", fg="orange")
        return
    
    input_tfidf = vectorizer.transform([input_text])
    prediction = model.predict(input_tfidf)
    
    if prediction[0] == 1:
        result_label.config(text="🚨 Fake News!", fg="red")
    else:
        result_label.config(text="✅ Real News!", fg="green")

# Show evaluation popup
def show_evaluation():
    eval_win = Toplevel(window)
    eval_win.title("Model Evaluation")
    eval_win.geometry("600x400")
    
    eval_text = f"""
    📊 Model Evaluation
    
    Accuracy: {acc:.3f}
    
    Classification Report:
    {report}
    
    Confusion Matrix:
    {conf_matrix}
    """
    
    lbl = Label(eval_win, text=eval_text, justify="left", font=("Consolas", 10))
    lbl.pack(padx=10, pady=10)

# Main Window
window = Tk()
window.title("Fake News Detection App")
window.geometry("600x500")
window.configure(bg="lightgray")

# Title
title = Label(window, text="📰 Fake News Detector", font=("Arial", 18, "bold"), bg="lightgray")
title.pack(pady=10)

# Text Box
text_box = Text(window, wrap="word", width=70, height=10, font=("Arial", 12))
text_box.pack(pady=10)

# Buttons
check_button = Button(window, text="Check News", command=check_news,
                      font=("Arial", 12, "bold"), bg="blue", fg="white")
check_button.pack(pady=5)

eval_button = Button(window, text="Show Evaluation", command=show_evaluation,
                     font=("Arial", 12, "bold"), bg="green", fg="white")
eval_button.pack(pady=5)

# Result Label
result_label = Label(window, text="", font=("Arial", 14, "bold"), bg="lightgray")
result_label.pack(pady=20)

# Run
window.mainloop()
