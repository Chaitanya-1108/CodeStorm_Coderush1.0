import sqlite3
import os

# Always point to ../data/cmt.db relative to this file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
db_path = os.path.join(BASE_DIR, "../../data/cmt.db")

# Connect (creates file if it doesn’t exist)
conn = sqlite3.connect(db_path)
cursor = conn.cursor()

# Create submissions table
cursor.execute("""
CREATE TABLE IF NOT EXISTS submissions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_title TEXT NOT NULL,
    content TEXT NOT NULL,
    originality_score INTEGER,
    ai_probability INTEGER,
    plagiarism_risk INTEGER,
    submitted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
""")

print("✅ Database and table created successfully at:", db_path)

conn.commit()
conn.close()
