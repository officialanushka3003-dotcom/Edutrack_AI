import os
from openai import OpenAI


def get_chat_response(
    question,
    student_context="No student information provided.",
    chat_history=None
):
    if chat_history is None:
        chat_history = []

    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        return "OpenRouter API key is not configured."

    try:
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            timeout=45.0,
            max_retries=0
        )

        messages = [
            {
                "role": "system",
                "content": f"""
You are Edutrack AI, an intelligent AI Student Advisor.

Help students with:
- Academic questions
- Study planning
- Learning difficulties
- Programming doubts
- Career guidance
- Improving academic performance

Student Information:
{student_context}

Instructions:
1. Use simple English.
2. Give practical and personalized answers.
3. Be supportive and encouraging.
4. Never invent student marks or attendance.
5. Answer the student's actual question.
"""
            }
        ]

        for message in chat_history[-10:]:
            if message.get("role") in ["user", "assistant"]:
                messages.append({
                    "role": message["role"],
                    "content": message["content"]
                })

        messages.append({
            "role": "user",
            "content": question
        })

        response = client.chat.completions.create(
            model="openrouter/free",
            messages=messages,
            temperature=0.7,
            max_tokens=500
        )

        answer = response.choices[0].message.content

        if not answer:
            return "The AI returned an empty response. Please try again."

        return answer

    except Exception as error:
        print("Chatbot error:", str(error))
        return f"AI chatbot error: {str(error)}"