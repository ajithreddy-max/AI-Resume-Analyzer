from flask import Flask, render_template, request
import os
from parser import extract_text
from similarity import calculate_similarity

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Auto create uploads folder
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":

        job_desc = request.form["job_desc"]
        files = request.files.getlist("resumes")

        results = []

        for file in files:
            if file.filename != "":
                path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
                file.save(path)

                text = extract_text(path)
                score = calculate_similarity(text, job_desc)

                results.append((file.filename, score))

        results = sorted(results, key=lambda x: x[1], reverse=True)

        return render_template("results.html", results=results)

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)