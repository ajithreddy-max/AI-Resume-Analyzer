from flask import Flask, render_template, request
import os
from parser import extract_text
from similarity import calculate_similarity, extract_keywords, preprocess_text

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

        # Extract job description keywords for suggestions
        job_clean = preprocess_text(job_desc)
        job_keywords = extract_keywords(job_clean)

        for file in files:
            if file.filename != "":
                path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
                file.save(path)

                text = extract_text(path)
                score = calculate_similarity(text, job_desc)

                # Generate suggestions for low scores
                suggestions = []
                if score < 50:
                    resume_clean = preprocess_text(text)
                    resume_keywords = extract_keywords(resume_clean)

                    # Find missing keywords
                    missing_keywords = set(job_keywords) - set(resume_keywords)

                    if missing_keywords:
                        suggestions.append(
                            f"Add these key skills: {', '.join(list(missing_keywords)[:10])}")

                    suggestions.extend([
                        "Include specific metrics and achievements",
                        "Add relevant project descriptions",
                        "Highlight certifications and training"
                    ])

                results.append((file.filename, score, suggestions))

        results = sorted(results, key=lambda x: x[1], reverse=True)

        return render_template("results.html", results=results, job_keywords=job_keywords[:15])

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)
