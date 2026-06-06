import pandas as pd
import tkinter as tk
from tkinter import ttk, messagebox
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# Load Dataset
data = pd.read_csv("student_placement_data.csv")

X = data[['CGPA', 'Internships', 'Projects', 'AptitudeScore']]
y = data['Placed']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Prediction Function
def predict():
    try:
        cgpa = float(cgpa_var.get())
        internships = int(internship_var.get())
        projects = int(project_var.get())
        aptitude = int(aptitude_var.get())

        result = model.predict([[cgpa, internships, projects, aptitude]])[0]

        try:
            probability = model.predict_proba(
                [[cgpa, internships, projects, aptitude]]
            )[0][1] * 100
        except:
            probability = 0

        prob_label.config(
            text=f"Placement Probability: {probability:.2f}%"
        )

        if result == 1:
            result_label.config(
                text="LIKELY TO BE PLACED",
                fg="green"
            )
        else:
            result_label.config(
                text="NOT LIKELY TO BE PLACED",
                fg="red"
            )

    except:
        messagebox.showerror(
            "Error",
            "Please enter valid data."
        )

# Clear Form
def clear():
    name_var.set("")
    roll_var.set("")
    dept_var.set("")
    cgpa_var.set("")
    internship_var.set("")
    project_var.set("")
    aptitude_var.set("")

    result_label.config(text="")
    prob_label.config(text="")

# Main Window
root = tk.Tk()
root.title("Student Placement Prediction System")
root.geometry("750x600")
root.configure(bg="#f0f4f7")

# Header
header = tk.Label(
    root,
    text="STUDENT PLACEMENT PREDICTION SYSTEM",
    font=("Arial", 20, "bold"),
    bg="#1e3d59",
    fg="white",
    pady=15
)
header.pack(fill="x")

# Form Frame
frame = tk.Frame(root, bg="white", padx=20, pady=20)
frame.pack(pady=20)

name_var = tk.StringVar()
roll_var = tk.StringVar()
dept_var = tk.StringVar()
cgpa_var = tk.StringVar()
internship_var = tk.StringVar()
project_var = tk.StringVar()
aptitude_var = tk.StringVar()

fields = [
    ("Student Name", name_var),
    ("Roll Number", roll_var),
    ("Department", dept_var),
    ("CGPA", cgpa_var),
    ("Internships", internship_var),
    ("Projects", project_var),
    ("Aptitude Score", aptitude_var)
]

for i, (label, var) in enumerate(fields):
    tk.Label(
        frame,
        text=label,
        font=("Arial", 11),
        bg="white"
    ).grid(row=i, column=0, padx=10, pady=8, sticky="w")

    tk.Entry(
        frame,
        textvariable=var,
        width=35
    ).grid(row=i, column=1, pady=8)

# Buttons
btn_frame = tk.Frame(root, bg="#f0f4f7")
btn_frame.pack()

tk.Button(
    btn_frame,
    text="Predict Placement",
    command=predict,
    bg="green",
    fg="white",
    width=20,
    font=("Arial", 11, "bold")
).grid(row=0, column=0, padx=10)

tk.Button(
    btn_frame,
    text="Clear",
    command=clear,
    bg="red",
    fg="white",
    width=15,
    font=("Arial", 11, "bold")
).grid(row=0, column=1)

# Result Area
result_label = tk.Label(
    root,
    text="",
    font=("Arial", 16, "bold"),
    bg="#f0f4f7"
)
result_label.pack(pady=20)

prob_label = tk.Label(
    root,
    text="",
    font=("Arial", 14),
    bg="#f0f4f7"
)
prob_label.pack()

root.mainloop()