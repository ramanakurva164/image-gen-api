from flask import Flask, request, send_file, jsonify
from diffusers import StableDiffusionPipeline
import torch
import io, os

# Detect device
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

# Load model once when app starts
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=dtype
).to(device)

app = Flask(__name__)

@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "✅ Stable Diffusion API is running!"})

@app.route("/generate", methods=["POST"])
def generate():
    try:
        data = request.get_json()
        prompt = data.get("prompt", "")
        if not prompt:
            return jsonify({"error": "Missing prompt"}), 400

        # Generate image
        image = pipe(prompt).images[0]

        # Send as PNG
        img_io = io.BytesIO()
        image.save(img_io, format="PNG")
        img_io.seek(0)
        return send_file(img_io, mimetype="image/png")

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
