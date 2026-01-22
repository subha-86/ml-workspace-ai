import csv
import random
import os

os.makedirs("ml/data", exist_ok=True)

FILE_PATH = "ml/data/toxicity_messages.csv"

toxic_texts = [
    "you are stupid",
    "this is bullshit",
    "what the hell is this",
    "fix this damn thing",
    "are you blind???",
    "idiot",
    "this is crap",
    "WTF is going on",
    "shut up",
]

neutral_texts = [
    "please review this",
    "can you check this?",
    "meeting rescheduled",
    "thanks for the update",
    "deploy completed",
    "good work team",
    "let me know your thoughts",
    "",
    None,
    "👍"
]

roles = ["admin", "member", None]

with open(FILE_PATH, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "text",
        "sender_role",
        "caps_ratio",
        "exclamation_count",
        "toxic_label"
    ])

    for _ in range(300):
        is_toxic = random.random() < 0.4
        text = random.choice(toxic_texts if is_toxic else neutral_texts)

        caps_ratio = random.uniform(0, 1)
        exclamations = random.randint(0, 5)

        writer.writerow([
            text,
            random.choice(roles),
            caps_ratio if random.random() > 0.2 else None,
            exclamations if random.random() > 0.2 else None,
            1 if is_toxic else 0
        ])

print("Toxicity dataset generated ✅")
