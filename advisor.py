
def generate_study_advice(student_data, risk_level="Unknown"):

    advice = []

    attendance = float(student_data["attendance"])
    marks = float(student_data["average_marks"])
    assignments = float(student_data["assignment_completion"])
    hours = float(student_data["weekly_study_hours"])

    # Attendance recommendations
    if attendance < 75:
        advice.append(
            "Your attendance is below 75%. "
            "Try to attend classes regularly and avoid unnecessary absences."
        )
    else:
        advice.append(
            "Your attendance is satisfactory. "
            "Continue attending classes regularly."
        )

    # Academic performance recommendations
    if marks < 40:
        advice.append(
            "Your academic marks need improvement. "
            "Revise basic concepts and practise questions daily."
        )
    elif marks < 60:
        advice.append(
            "Your academic performance has room for improvement. "
            "Focus on difficult topics and practise more questions."
        )
    else:
        advice.append(
            "Your academic performance is good. "
            "Continue revising and practising regularly."
        )

    # Assignment recommendations
    if assignments < 60:
        advice.append(
            "Your assignment completion is low. "
            "Prepare a task list and complete pending assignments on time."
        )
    else:
        advice.append(
            "You are maintaining a reasonable assignment completion rate. "
            "Try to submit all assignments before deadlines."
        )

    # Study hours recommendations
    if hours < 5:
        advice.append(
            "Your weekly study hours are low. "
            "Gradually increase your study time with a daily routine."
        )
    else:
        advice.append(
            "Maintain your study routine and use your study time effectively."
        )

    # Dropout risk recommendations
    if str(risk_level).lower() in ["high", "high risk"]:
        advice.append(
            "Your predicted dropout risk is high. "
            "Consider speaking with your faculty mentor "
            "for additional academic support."
        )

    return advice
