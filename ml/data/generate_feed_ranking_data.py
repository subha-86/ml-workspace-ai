import csv
import random
import os

os.makedirs("ml/data", exist_ok=True)

FILE_PATH = "ml/data/feed_ranking.csv"

with open(FILE_PATH, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "engagement_score",
        "toxicity_score",
        "author_role",
        "posting_hour",
        "days_since_post",
        "manual_boost",
        "feed_rank_score"
    ])

    for _ in range(400):
        engagement = random.uniform(0, 50)
        toxicity = random.uniform(0, 1)
        role = random.choice(["admin", "member"])
        hour = random.randint(0, 23)
        days = random.randint(0, 10)
        manual_boost = random.choice([0, 0, 0, 1])

        # Synthetic ground truth ranking logic
        score = (
            0.6 * engagement
            - 20 * toxicity
            + (10 if role == "admin" else 0)
            + (5 if manual_boost else 0)
            - 2 * days
        )

        writer.writerow([
            round(engagement, 2),
            round(toxicity, 3),
            role,
            hour,
            days,
            manual_boost,
            round(max(score, 0), 2)
        ])

print("Feed ranking dataset generated ✅")
