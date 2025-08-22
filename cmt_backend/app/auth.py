from fastapi import HTTPException

def get_current_user():
    # Dummy user for now
    return {"id": "student123"}

def load_student_profile(student_id):
    return {"avg_len": 15.2, "pos_freq": {"NOUN": 30, "VERB": 20}}
