
from datetime import date, datetime, timedelta
import pandas as pd


def generate_study_plan(subjects, weak_subjects, hours_per_day, exam_date):

    # Convert subject inputs into lists
    if isinstance(subjects, str):
        subjects = [s.strip() for s in subjects.split(",") if s.strip()]

    if isinstance(weak_subjects, str):
        weak_subjects = [s.strip() for s in weak_subjects.split(",") if s.strip()]

    if not subjects:
        raise ValueError("Please enter at least one subject.")

    # Validate study hours
    hours_per_day = int(hours_per_day)

    if not 1 <= hours_per_day <= 12:
        raise ValueError("Study hours must be between 1 and 12.")

    # Convert examination date
    if isinstance(exam_date, str):
        exam_date = datetime.strptime(exam_date, "%Y-%m-%d").date()

    if exam_date <= date.today():
        raise ValueError("Please enter a future examination date.")

    # Match weak subjects with entered subjects
    weak_lower = [s.lower() for s in weak_subjects]

    priority_subjects = (
        [s for s in subjects if s.lower() in weak_lower]
        + [s for s in subjects if s.lower() not in weak_lower]
    )

    records = []
    current_date = date.today()
    day_number = 0

    while current_date < exam_date:

        for session in range(hours_per_day):

            subject_index = (day_number + session) % len(priority_subjects)
            subject = priority_subjects[subject_index]

            if subject.lower() in weak_lower:
                task = "Revise weak topics and practise questions"
            else:
                task = "Study new topics and revise notes"

            records.append({
                "Date": current_date.strftime("%d-%m-%Y"),
                "Day": current_date.strftime("%A"),
                "Session": session + 1,
                "Subject": subject,
                "Duration": "1 hour",
                "Task": task
            })

        current_date += timedelta(days=1)
        day_number += 1

    return pd.DataFrame(records)
