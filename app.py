from flask import Flask, render_template, request, Response
import requests
import json

app = Flask(__name__)

OLLAMA_URL = "http://localhost:11434/api/generate"

# Store conversation history
conversation_history = []

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    global conversation_history

    user_message = request.json["message"]

    # Add user message to history
    conversation_history.append(f"Student: {user_message}")

    # Limit memory to last 6 exchanges (to prevent overload)
    if len(conversation_history) > 12:
        conversation_history = conversation_history[-12:]

    # Build conversation prompt
    full_prompt = f"""
You are College Admission Support, a formal and professional assistant.

Maintain context and respond according to previous conversation.

Conversation History:
{chr(10).join(conversation_history)}

Assistant:
"""

    payload = {
        "model": "llama3:8b-instruct-q4_0",
        "prompt": full_prompt,
        "stream": True,
        "options": {
            "num_predict": 350,
            "temperature": 0.6
        }
    }

    def generate():
        assistant_reply = ""

        with requests.post(OLLAMA_URL, json=payload, stream=True) as response:
            for line in response.iter_lines():
                if line:
                    data = json.loads(line.decode("utf-8"))
                    if "response" in data:
                        chunk = data["response"]
                        assistant_reply += chunk
                        yield chunk

        # Save assistant reply to history
        conversation_history.append(f"Assistant: {assistant_reply}")

    return Response(generate(), content_type="text/plain")

if __name__ == "__main__":
    app.run(debug=True)
