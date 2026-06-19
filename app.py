from flask import Flask, render_template, request
import joblib
import re
import pdfplumber
import os

from skills import skills_list
from required_skills import category_skills
from course_map import course_map

app = Flask(__name__)

# --------------------------------------------------
# Load Model
# --------------------------------------------------
model = joblib.load("models/resume_classifier.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")


# --------------------------------------------------
# Resume Cleaning
# --------------------------------------------------
def clean_resume(text):

    text = re.sub(r'http\S+|www\S+', ' ', text)
    text = re.sub(r'\S+@\S+', ' ', text)
    text = re.sub(r'[^a-zA-Z ]', ' ', text)

    return text.lower()


# --------------------------------------------------
# Home
# --------------------------------------------------
@app.route("/")
def home():
    return render_template("index.html")


# --------------------------------------------------
# Dashboard
# --------------------------------------------------
@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


# --------------------------------------------------
# Prediction
# --------------------------------------------------
@app.route("/predict", methods=["POST"])
def predict():

    if "resume" not in request.files:
        return "No file uploaded"

    file = request.files["resume"]

    if file.filename == "":
        return "No file selected"

    filename = file.filename.lower()

    # TXT FILE
    if filename.endswith(".txt"):

        try:
            resume_text = file.read().decode(
                "utf-8",
                errors="ignore"
            )

        except Exception:

            resume_text = file.read().decode(
                "latin-1",
                errors="ignore"
            )

    # PDF FILE
    elif filename.endswith(".pdf"):

        resume_text = ""

        try:

            with pdfplumber.open(file) as pdf:

                for page in pdf.pages:

                    text = page.extract_text()

                    if text:
                        resume_text += text + "\n"

        except Exception:
            return "Unable to read PDF file"

    else:
        return "Only TXT and PDF files are supported"

    # --------------------------------------------------
    # Check Extracted Resume Text
    # --------------------------------------------------
    print("\n================ RESUME TEXT ================\n")
    print(resume_text[:2000])
    print("\n=============================================\n")

    # --------------------------------------------------
    # Preprocessing
    # --------------------------------------------------
    cleaned_resume = clean_resume(resume_text)

    resume_vector = vectorizer.transform([cleaned_resume])

    # --------------------------------------------------
    # Prediction
    # --------------------------------------------------
    prediction = model.predict(resume_vector)

    predicted_category = prediction[0]

    # --------------------------------------------------
    # Confidence Score
    # --------------------------------------------------
    try:

        scores = model.decision_function(resume_vector)

        if len(scores.shape) > 1:

            confidence = round(
                (
                    scores.max() -
                    scores.min()
                )
                /
                (
                    abs(scores).max() + 1e-5
                )
                * 100,
                2
            )

        else:

            confidence = round(
                abs(scores[0]) * 10,
                2
            )

        confidence = min(confidence, 99)
        confidence = round(confidence, 2)

    except:

        confidence = 85

    # --------------------------------------------------
    # Skill Extraction
    # --------------------------------------------------
    found_skills = []

    resume_lower = resume_text.lower()

    for skill in skills_list:
        pattern = r"\b" + re.escape(skill.lower()) + r"\b"

        if re.search(pattern, resume_lower):
            found_skills.append(skill)
    found_skills = sorted(list(set(found_skills)))

    # --------------------------------------------------
    # Required Skills
    # --------------------------------------------------
    required_skills = category_skills.get(
        predicted_category,
        []
    )

    # --------------------------------------------------
    # Missing Skills
    # --------------------------------------------------
    missing_skills = []

    for skill in required_skills:

        if skill.lower() not in [
            s.lower() for s in found_skills
        ]:

            missing_skills.append(skill)

    # --------------------------------------------------
    # ATS Score
    # --------------------------------------------------
    if len(required_skills) > 0:

        matched_skills = len([
            skill for skill in required_skills
            if skill.lower() in [s.lower() for s in found_skills]
        ])

        ats_score = round(
            (matched_skills / len(required_skills))
            * 100
        )

    else:

        ats_score = min(
            len(found_skills) * 10,
            100
        )

    # Bonus score for resume quality
    if len(found_skills) >= 10:
        ats_score += 10
    elif len(found_skills) >= 5:
        ats_score += 5

    ats_score = min(ats_score, 100)

    # --------------------------------------------------
    # Resume Strength
    # --------------------------------------------------
    if ats_score >= 90:

        strength = "Excellent"

    elif ats_score >= 70:

        strength = "Good"

    elif ats_score >= 50:

        strength = "Average"

    else:

        strength = "Needs Improvement"

    # --------------------------------------------------
    # Course Recommendation
    # --------------------------------------------------
    recommended_courses = []

    for skill in missing_skills:

        if skill.lower() in course_map:

            recommended_courses.append(
                {
                    "skill": skill,
                    "course": course_map[skill.lower()]
                }
            )

    # --------------------------------------------------
    # Job Recommendation
    # --------------------------------------------------
    job_map = {

        "ACCOUNTANT": [
            "Accountant",
            "Tax Consultant",
            "Financial Auditor"
        ],

        "ADVOCATE": [
            "Legal Advisor",
            "Corporate Lawyer",
            "Litigation Associate"
        ],

        "HR": [
            "HR Executive",
            "Recruitment Specialist",
            "Talent Acquisition Manager"
        ],

        "FINANCE": [
            "Financial Analyst",
            "Investment Analyst",
            "Account Manager"
        ],

        "INFORMATION-TECHNOLOGY": [
            "Software Engineer",
            "Python Developer",
            "Cloud Engineer"
        ],

        "DESIGNER": [
            "UI UX Designer",
            "Graphic Designer",
            "Product Designer"
        ],

        "DIGITAL-MEDIA": [
            "SEO Specialist",
            "Digital Marketing Executive",
            "Content Strategist"
        ],

        "SALES": [
            "Sales Executive",
            "Business Development Executive",
            "Account Manager"
        ],

        "BANKING": [
            "Bank Officer",
            "Credit Analyst",
            "Relationship Manager"
        ]
    }

    recommended_jobs = job_map.get(
        predicted_category,
        [
            "Analyst",
            "Executive",
            "Consultant"
        ]
    )

    # --------------------------------------------------
    # AI Career Insight
    # --------------------------------------------------
    if ats_score >= 85:

        career_insight = (
            "Excellent profile match. Your resume already contains most of the important skills expected for this domain."
        )

    elif ats_score >= 60:

        career_insight = (
            "Good profile. Learning the missing skills shown below can significantly improve interview chances."
        )

    else:

        career_insight = (
            "Several important domain skills are missing. Completing recommended courses can substantially improve ATS performance."
        )

    # --------------------------------------------------
    # Render
    # --------------------------------------------------
    return render_template(
        "result.html",
        prediction=predicted_category,
        skills=found_skills,
        ats_score=ats_score,
        confidence=confidence,
        strength=strength,
        recommended_skills=missing_skills,
        recommended_jobs=recommended_jobs,
        recommended_courses=recommended_courses,
        career_insight=career_insight
    )


# --------------------------------------------------
# Run
# --------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True) 