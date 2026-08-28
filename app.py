import os
import base64
import io
from flask import Flask, request, jsonify, render_template_string
from google import genai
from google.genai import types
from PIL import Image

app = Flask(__name__)

# Reads GEMINI_API_KEY from environment variables
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Vision AI App</title>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>
        body { font-family: sans-serif; max-width: 600px; margin: 40px auto; padding: 20px; }
        input, textarea, button { width: 100%; margin-top: 10px; padding: 10px; box-sizing: border-box; }
        button { background: #007bff; color: white; border: none; cursor: pointer; border-radius: 5px; font-weight: bold; }
        #result { margin-top: 20px; padding: 15px; background: #f0f0f0; border-radius: 5px; white-space: pre-wrap; min-height: 50px; }
    </style>
</head>
<body>
    <h2>AI Vision App</h2>
    <input type="file" id="imgInput" accept="image/*">
    <textarea id="prompt" rows="3" placeholder="Ask a question about the image..."></textarea>
    <button id="btn" onclick="submitData()">Submit</button>
    <div id="result">Result will appear here...</div>

    <script>
        async function submitData() {
            const file = document.getElementById('imgInput').files[0];
            const prompt = document.getElementById('prompt').value;
            const resDiv = document.getElementById('result');
            const btn = document.getElementById('btn');

            if (!file) return alert("Please select an image first!");

            btn.disabled = true;
            resDiv.innerText = "Analyzing image...";

            const reader = new FileReader();
            reader.onload = async function() {
                try {
                    const base64 = reader.result.split(',')[1];
                    const res = await fetch('/predict', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({ 
                            image: base64, 
                            mimeType: file.type || 'image/jpeg',
                            prompt: prompt 
                        })
                    });
                    const data = await res.json();
                    resDiv.innerText = data.output || data.error || "No response received.";
                } catch (err) {
                    resDiv.innerText = "Network Error: " + err.message;
                } finally {
                    btn.disabled = false;
                }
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
    data = request.json or {}
    image_b64 = data.get("image")
    mime_type = data.get("mimeType", "image/jpeg")
    prompt = data.get("prompt") or "Describe this image in detail."

    if not image_b64:
        return jsonify({"error": "No image uploaded."}), 400

    try:
        image_bytes = base64.b64decode(image_b64)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                prompt
            ]
        )
        return jsonify({"output": response.text})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))