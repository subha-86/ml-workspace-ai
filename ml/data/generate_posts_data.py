import random
import csv
import os

os.makedirs("ml/data", exist_ok=True)

FILE_PATH = "ml/data/posts_engagement.csv"

roles = ["admin", "member", None]
texts = [
    "Server downtime postmortem",
    "Team lunch pics 🎉",
    "What do you think about async work?",
    "Weekly update",
    "🚨 Incident resolved",
    "Policy update – please read",
    "",
    None,
    "Office event photos 📸",
    "Release deployed successfully"
]

with open(FILE_PATH, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "post_text",
        "author_role",
        "post_length",
        "contains_question",
        "contains_media",
        "posting_hour",
        "days_since_post",
        "engagement_score"
    ])

    for _ in range(200):
        text = random.choice(texts)
        role = random.choice(roles)

        writer.writerow([
            text,
            role,
            None if random.random() < 0.3 else (len(text) if text else None),
            None if random.random() < 0.3 else (1 if text and "?" in text else 0),
            None if random.random() < 0.3 else random.randint(0, 1),
            None if random.random() < 0.2 else random.randint(0, 23),
            None if random.random() < 0.2 else random.randint(0, 30),
            max(0, int(random.gauss(25, 15)))
        ])

print("Synthetic post engagement data generated ✅")
