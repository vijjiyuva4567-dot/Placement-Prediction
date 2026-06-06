from flask import Flask, request, render_template_string
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import os

app = Flask(__name__)

# ---------------- CREATE STATIC FOLDER ----------------

if not os.path.exists("static"):
    os.makedirs("static")

# ---------------- LOAD & CLEAN DATA ----------------

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

data = pd.read_csv("placementdata.csv")

# Data Cleaning

print("Original Shape:", data.shape)

data = data.drop_duplicates()
data = data.dropna()

print("After Cleaning:", data.shape)

# Features and Target

X = data[['CGPA', 'Internships', 'Projects', 'AptitudeScore']]
y = data['Placed']

# Train Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ---------------- DECISION TREE ----------------

dt_model = DecisionTreeClassifier(
    random_state=42
)

dt_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)

dt_accuracy = round(
    accuracy_score(y_test, dt_pred) * 100,
    2
)

# ---------------- KNN ----------------

knn_model = KNeighborsClassifier(
    n_neighbors=5
)

knn_model.fit(X_train, y_train)

knn_pred = knn_model.predict(X_test)

knn_accuracy = round(
    accuracy_score(y_test, knn_pred) * 100,
    2
)

# ---------------- RANDOM FOREST ----------------

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_accuracy = round(
    accuracy_score(y_test, rf_pred) * 100,
    2
)

print("Decision Tree Accuracy:", dt_accuracy)
print("KNN Accuracy:", knn_accuracy)
print("Random Forest Accuracy:", rf_accuracy)

# Use Random Forest for Prediction

model = rf_model
# ---------------- HOME PAGE ----------------

HOME_HTML = """

<!DOCTYPE html>
<html>

<head>

<title>Placement Prediction System</title>

<style>

*{
margin:0;
padding:0;
box-sizing:border-box;
font-family:Arial;
}

body{
height:100vh;
display:flex;
justify-content:center;
align-items:center;
background:linear-gradient(135deg,#141e30,#243b55);
}

.card{
width:500px;
padding:40px;
background:rgba(255,255,255,0.1);
backdrop-filter:blur(15px);
border-radius:20px;
box-shadow:0 8px 32px rgba(0,0,0,0.3);
color:white;
}

h1{
text-align:center;
margin-bottom:20px;
}

input{
width:100%;
padding:15px;
margin-top:12px;
border:none;
border-radius:10px;
font-size:16px;
}

button{
width:100%;
padding:15px;
margin-top:20px;
border:none;
border-radius:10px;
background:#00c6ff;
color:white;
font-size:18px;
cursor:pointer;
transition:0.3s;
}

button:hover{
background:#0072ff;
transform:scale(1.05);
}

</style>

</head>

<body>

<div class="card">

<h1>🎓 Placement Prediction</h1>

<form action="/predict" method="POST">

<input type="text"
name="name"
placeholder="Student Name"
required>

<input type="number"
step="0.1"
name="cgpa"
placeholder="CGPA"
required>

<input type="number"
name="internships"
placeholder="Internships"
required>

<input type="number"
name="projects"
placeholder="Projects"
required>

<input type="number"
name="aptitude"
placeholder="Aptitude Score"
required>

<button type="submit">

Predict Placement

</button>

</form>

</div>

</body>
</html>

"""

# ---------------- RESULT PAGE ----------------

RESULT_HTML = """

<!DOCTYPE html>
<html>

<head>

<title>Prediction Result</title>

<style>

body{
font-family:Arial;
background:#f4f6f9;
padding:20px;
}

.container{
width:900px;
margin:auto;
background:white;
padding:30px;
border-radius:20px;
box-shadow:0 8px 30px rgba(0,0,0,0.2);
}

h1,h2{
text-align:center;
color:#243b55;
}

.result{
padding:20px;
background:#eef3f7;
border-radius:15px;
margin-top:20px;
}

.bar{
height:30px;
background:#3498db;
border-radius:10px;
margin:10px 0;
color:white;
text-align:center;
line-height:30px;
}

img{
width:100%;
margin-top:20px;
border-radius:15px;
}

.recommend{
background:#fff3cd;
padding:15px;
border-radius:10px;
margin-top:20px;
}

a{
display:inline-block;
padding:12px 20px;
background:#3498db;
color:white;
text-decoration:none;
border-radius:10px;
margin-top:20px;
}

</style>

</head>

<body>

<div class="container">

<h1>Placement Prediction Result</h1>

<div class="result">

<h2>{{name}}</h2>

<h2>{{result}}</h2>

<h3>Probability: {{probability}}%</h3>
<h3>Decision Tree Accuracy : {{dt_accuracy}}%</h3>
<h3>KNN Accuracy : {{knn_accuracy}}%</h3>
<h3>Random Forest Accuracy : {{rf_accuracy}}%</h3>


<p>CGPA</p>
<div class="bar" style="width:{{cgpa*10}}%">
{{cgpa*10}}%
</div>

<p>Internships</p>
<div class="bar" style="width:{{internships*25}}%">
{{internships*25}}%
</div>

<p>Projects</p>
<div class="bar" style="width:{{projects*20}}%">
{{projects*20}}%
</div>

<p>Aptitude</p>
<div class="bar" style="width:{{aptitude}}%">
{{aptitude}}%
</div>

</div>

<div class="recommend">

<h3>AI Suggestions</h3>

<p>{{suggestion}}</p>

</div>

<h2>Student Performance Chart</h2>

<img src="/static/bar.png">

<h2>CGPA vs Aptitude Scatter Plot</h2>

<img src="/static/scatter.png">

<h2>Placement Distribution</h2>

<img src="/static/pie.png">

<h2>Model Accuracy Comparison</h2>

<img src="/static/accuracy.png">

<br>

<a href="/static/{{report_file}}" download>
Download Report
</a>

<br><br>

<a href="/">Go Back</a>

</div>

</body>
</html>

"""

# ---------------- HOME ROUTE ----------------

@app.route("/")
def home():
    return render_template_string(HOME_HTML)

# ---------------- PREDICT ROUTE ----------------

@app.route("/predict", methods=["POST"])
def predict():

    name = request.form["name"]
    cgpa = float(request.form["cgpa"])
    internships = int(request.form["internships"])
    projects = int(request.form["projects"])
    aptitude = int(request.form["aptitude"])

    input_data = pd.DataFrame(
        [[cgpa, internships, projects, aptitude]],
        columns=[
            'CGPA',
            'Internships',
            'Projects',
            'AptitudeScore'
        ]
    )

    # Decision Tree Prediction
    dt_prob = dt_model.predict_proba(input_data)
    dt_percentage = round(max(dt_prob[0]) * 100, 2)

    # KNN Prediction
    knn_prob = knn_model.predict_proba(input_data)
    knn_percentage = round(max(knn_prob[0]) * 100, 2)

    # Random Forest Prediction
    rf_prob = rf_model.predict_proba(input_data)
    rf_percentage = round(max(rf_prob[0]) * 100, 2)

    prediction = model.predict(input_data)

    probability = model.predict_proba(input_data)
    probability = round(max(probability[0]) * 100, 2)

    if prediction[0] == "Placed":
        result = "Student is likely to be PLACED"
    else:
        result = "Student is likely to be NOT PLACED"

    # AI Suggestions

    suggestion = ""

    if cgpa < 7.5:
        suggestion += "Improve CGPA. "

    if internships < 2:
        suggestion += "Complete more internships. "

    if projects < 3:
        suggestion += "Build additional projects. "

    if aptitude < 80:
        suggestion += "Practice aptitude tests. "

    if suggestion == "":
        suggestion = "Excellent profile. Keep improving technical skills."



    student_report = f"""STUDENT ANALYSIS REPORT

    Student Name : {name}

    CGPA         : {cgpa}
    Internships  : {internships}
    Projects     : {projects}
    Aptitude     : {aptitude}

    Decision Tree Prediction : {dt_percentage}%
    KNN Prediction           : {knn_percentage}%
    Random Forest Prediction : {rf_percentage}%

    Final Result
    ------------
    {result}

    Suggestions
    -----------
    {suggestion}
    """

    report_file = f"static/{name}_report.txt"

    with open(report_file, "w", encoding="utf-8") as file:
        file.write(student_report)
    # ---------------- BAR CHART ----------------

    categories = [
        'CGPA',
        'Internships',
        'Projects',
        'Aptitude'
    ]

    values = [
        cgpa * 10,
        internships * 25,
        projects * 20,
        aptitude
    ]

    plt.figure(figsize=(8,5))
    plt.bar(categories, values)
    plt.title("Student Performance")
    plt.tight_layout()
    plt.savefig("static/bar.png")
    plt.close()


    # ---------------- SCATTER PLOT ----------------

    placed = data[data['Placed'] == 'Placed']
    not_placed = data[data['Placed'] == 'Not Placed']

    plt.figure(figsize=(8,5))

    plt.scatter(
        placed['CGPA'].mean(),
        placed['AptitudeScore'].mean(),
        s=250,
        color='green',
        label='Placed Avg'
    )

    plt.scatter(
        not_placed['CGPA'].mean(),
        not_placed['AptitudeScore'].mean(),
        s=250,
        color='red',
        label='Not Placed Avg'
    )

    plt.scatter(
        cgpa,
        aptitude,
        s=300,
        color='blue',
        label='Current Student'
    )

    plt.xlabel("CGPA")
    plt.ylabel("Aptitude Score")
    plt.title("Student vs Placement Groups")
    plt.legend()

    plt.savefig("static/scatter.png")
    plt.close()
    # ---------------- PIE CHART ----------------

    placement_count = data['Placed'].value_counts()

    plt.figure(figsize=(6,6))

    plt.pie(
        placement_count,
        labels=placement_count.index,
        autopct="%1.1f%%"
    )

    plt.title("Placement Distribution")

    plt.savefig("static/pie.png")
    plt.close()

    # ---------------- ACCURACY CHART ----------------

    models = [
        "Decision Tree",
        "KNN",
        "Random Forest"
        ]

    accuracies = [
        dt_accuracy,
        knn_accuracy,
        rf_accuracy
        ]

    plt.figure(figsize=(8,5))

    plt.bar(models, accuracies)

    plt.title("Algorithm Accuracy Comparison")
    plt.ylabel("Accuracy (%)")

    plt.tight_layout()

    plt.savefig("static/accuracy.png")

    plt.close()

    return render_template_string(
        RESULT_HTML,
        name=name,
        result=result,
        probability=probability,
        dt_accuracy=dt_accuracy,
        knn_accuracy=knn_accuracy,
        rf_accuracy=rf_accuracy,
        dt_percentage=dt_percentage,
        knn_percentage=knn_percentage,
        rf_percentage=rf_percentage,
        report_file=f"{name}_report.txt",
        cgpa=cgpa,
        internships=internships,
        projects=projects,
        aptitude=aptitude,
        suggestion=suggestion
    )
    

# ---------------- RUN APP ----------------

if __name__ == "__main__":
    app.run(debug=True, port=5001)