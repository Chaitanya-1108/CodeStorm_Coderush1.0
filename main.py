import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from fastapi import FastAPI, Depends
from app.models import Submission
from app.stylometry import compare_style
from app.ai_detection import detect_ai_text
from app.plagiarism import check_plagiarism
from app.auth import get_current_user

app = FastAPI()

@app.post("/submit")
def submit_paper(submission: Submission, user=Depends(get_current_user)):
    style_result = compare_style(user.id, submission.text)
    ai_result = detect_ai_text(submission.text)
    plagiarism_result = check_plagiarism(submission.text)

    return {
        "stylometry": style_result,
        "ai_detection": ai_result,
        "plagiarism": plagiarism_result
    }
