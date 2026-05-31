from flask import Flask, request, jsonify, render_template
from ML2 import train_uploaded_dataset
import joblib
import numpy as np
import pandas as pd
from flask import request
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)

#Fixing upload loading issuee
UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

saved_file_path = None
current_dataset_name = "students.csv"
current_target_column = "G3"
if os.path.exists("target_column.pkl"):
    current_target_column = joblib.load("target_column.pkl")
# Load trained model
if os.path.exists("uploaded_student_model.pkl"):
    model = joblib.load("uploaded_student_model.pkl")
else:
    model = joblib.load("student_model.pkl")

if os.path.exists("uploaded_students.csv"):
    students = pd.read_csv("uploaded_students.csv", sep=";")
else:
    students = pd.read_csv("students.csv")
columns = joblib.load("columns.pkl")

# Categorization function
def categorize(score):
    if score >= 15:
        return "High"
    elif score >= 10:
        return "Medium"
    else:
        return "Low"

# Home route
@app.route('/')
def home():

    student_data = []

    for index, row in students.iterrows():
        student_data.append({
            "id": index,
            "name": f"Student {index}"
        })

    numeric_columns = students.select_dtypes(include=["number"]).columns

    if len(numeric_columns) > 0:
        main_score_column = numeric_columns[-1]
        average_g3 = round(students[main_score_column].mean(), 2)
        high_students = len(students[students[main_score_column] >= students[main_score_column].mean()])
    else:
        average_g3 = "N/A"
        high_students = "N/A"

    return render_template(
    "index.html",
    students=student_data,
    total_students=len(students),
    average_g3=average_g3,
    high_students=high_students,
    current_dataset=current_dataset_name
)


@app.route('/student/<int:student_id>')
def get_student(student_id):
    student = students.iloc[student_id]

    student_info = {}

    for column in students.columns[:8]:
        value = student[column]

        if pd.isna(value):
            value = "N/A"

        student_info[column] = str(value)

    return jsonify(student_info)

#Uploading Route
@app.route("/upload", methods=["GET", "POST"])
def upload_dataset():
    global saved_file_path, model, students
    
    columns = None
    preview_table = None
    row_count = None
    column_count = None

    if request.method == "POST":

        if "preview" in request.form:
            file = request.files["dataset"]

            filename = secure_filename(file.filename)
            saved_file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(saved_file_path)

            data = pd.read_csv(saved_file_path, sep=None, engine="python")

            columns = data.columns.tolist()
            preview_table = data.head().to_html(classes="data-table", index=False)
            row_count = data.shape[0]
            column_count = data.shape[1]

            return render_template(
                "upload.html",
                columns=columns,
                preview_table=preview_table,
                row_count=row_count,
                column_count=column_count
            )

        if "train" in request.form:
            target_column = request.form["target_column"]
            data_check = pd.read_csv(saved_file_path, sep=None, engine="python")

            if not pd.api.types.is_numeric_dtype(data_check[target_column]):
                return render_template(
            "upload.html",
              error="The selected target column must be numeric. Please choose a grade, score, or numeric result column."
            )
            if len(data_check) < 30:
             return render_template(
             "upload.html",
             error="The dataset must have at least 30 rows to train a reliable model."
             )
            missing_percent = (data_check.isnull().sum().sum() / (data_check.shape[0] * data_check.shape[1])) * 100

        if missing_percent > 30:
             return render_template(
         "upload.html",
         error="This dataset has too many missing values (over 30%). Please clean the dataset first."
           )
        
        duplicate_count = data_check.duplicated().sum()
        if duplicate_count > 0:
            return render_template(
        "upload.html",
        error=f"The dataset contains {duplicate_count} duplicate rows. Please remove duplicates first."
            )
        
        if data_check[target_column].nunique() < 2:
            return render_template(
        "upload.html",
        error="The target column must contain multiple different values."
    )


        global current_target_column
        current_target_column = target_column
        joblib.dump(current_target_column, "target_column.pkl")
        model, mae, r2 = train_uploaded_dataset(saved_file_path, target_column)

        students = pd.read_csv(saved_file_path, sep=None, engine="python")
        global current_dataset_name
        current_dataset_name = os.path.basename(saved_file_path)

        joblib.dump(model, "uploaded_student_model.pkl")
        students.to_csv("uploaded_students.csv", index=False)

        return render_template(
    "upload.html",
    mae=round(mae, 2),
    r2=round(r2, 2),
    success="Model trained successfully on uploaded dataset!",
    trained_rows=len(students),
    trained_columns=len(students.columns),
    trained_target=current_target_column
)

    return render_template("upload.html")

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    student_id = int(data["student_id"])

    student_row = students.iloc[[student_id]]

    X_student = student_row.drop(columns=[current_target_column])
    actual_value = student_row[current_target_column].iloc[0]

    prediction = model.predict(X_student)[0]

    if isinstance(prediction, np.ndarray):
        prediction = prediction[0]

    category = categorize(float(prediction))

    return jsonify({
        "target_column": current_target_column,
        "actual_value": round(float(actual_value), 2),
        "predicted_value": round(float(prediction), 2),
        "category": category
    })

if __name__ == '__main__':
    app.run(debug=True)
    

