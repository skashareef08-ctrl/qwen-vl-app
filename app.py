from email.mime import image
import os

from click import prompt
from flask import Flask, request, jsonify, render_template_string
from openai import OpenAI

app = Flask(__name__)

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ.get("OPENROUTER_API_KEY"),
)

HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Qwen2.5-VL App</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        body { font-family: sans-serif; max-width: 600px; margin: 40px auto; padding: 20px; }
        input, textarea, button { width: 100%; margin-top: 10px; padding: 10px; box-sizing: border-box; }
        button { background: #007bff; color: white; border: none; cursor: pointer; border-radius: 5px; }
        #result { margin-top: 20px; padding: 15px; background: #eee; border-radius: 5px; white-space: pre-wrap; }
    </style>
</head>
<body>
    <h2>Qwen2.5-VL Live Demo</h2>
    <input type="file" id="imgInput" accept="image/*">
    <textarea id="prompt" placeholder="Ask something about the image..."></textarea>
    <button onclick="submitData()">Submit</button>
    <div id="result">Result will appear here...</div>

    <script>
        async function submitData() {
            const file = document.getElementById('imgInput').files[0];
            const prompt = document.getElementById('prompt').value;
            const resDiv = document.getElementById('result');
            if (!file) return alert("Select an image first!");

            resDiv.innerText = "Analyzing...";
            const reader = new FileReader();
            reader.onload = async function() {
                const base64 = reader.result;
                const res = await fetch('/predict', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({ image: base64, prompt: prompt })
                });
                const data = await res.json();
                resDiv.innerText = data.output || data.error;
            };
            reader.readAsDataURL(file);
        }
    </script>
</body>
</html>
"""

@app.route("/")
def home():
    return render_template_string(HTML)

@app.route("/predict", methods=["POST"])
def predict():
    response = client.chat.completions.create(
            model="google/gemma-4-26b-a4b-it:free",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image}},
                    ],
                }
            ],
        )

    try:
        response = client.chat.completions.create(
           model="google/gemma-3-27b-it:free",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image}},
                    ],
                }
            ],
        )
        return jsonify({"output": response.choices[0].message.content})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))