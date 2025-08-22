import sqlite3
import os

# Ensure the data folder exists
os.makedirs(os.path.join("..", "data"), exist_ok=True)

db_path = os.path.join("..", "data", "cmt.db")
conn = sqlite3.connect(db_path)
cursor = conn.cursor()

# Create submissions table
cursor.execute("""
CREATE TABLE IF NOT EXISTS submissions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_title TEXT,
    content TEXT,
    originality_score INTEGER,
    ai_probability INTEGER,
    plagiarism_risk INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
""")

conn.commit()
conn.close()
print(f"Database initialized at {db_path}")
