from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse, HTMLResponse
import uvicorn
from io import BytesIO
from PIL import Image
import torch
from torchvision import transforms
from model import CRNN
import os

app = FastAPI()

MODEL_PATH = 'crnn_final.pth'

# ------------------------------
# 1️⃣ Root Route
# ------------------------------
@app.get("/", response_class=HTMLResponse)
async def home():
    return """
    <html>
        <head><title>Handwriting Recognition API</title></head>
        <body style='font-family:sans-serif; text-align:center; margin-top:50px;'>
            <h1>✍️ Handwriting Recognition API</h1>
            <p>Server is running successfully!</p>
            <p>Use <a href='/docs'>/docs</a> to test the endpoints.</p>
        </body>
    </html>
    """

# ------------------------------
# 2️⃣ Load Model on Startup
# ------------------------------
@app.on_event('startup')
async def load_model():
    global model_device, model, transform, idx_to_char

    model_device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = CRNN().to(model_device)

    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=model_device))
        model.eval()
        print("✅ Model loaded successfully.")
    else:
        print("⚠️ Warning: model file not found. Place crnn_final.pth in workspace.")

    # Same preprocessing as used in training
    transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((32, 32)),   # ← change this line
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])


    # Character mapping (adjust if needed)
    chars = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!@#$%^&*()")
    idx_to_char = {i: c for i, c in enumerate(chars)}

# ------------------------------
# 3️⃣ Prediction Helper
# ------------------------------
import torch.nn.functional as F

def predict_from_image(model, image, device='cpu'):
    model.eval()
    image = transform(image).unsqueeze(0).to(device)  # (1, 1, H, W)

    with torch.no_grad():
        outputs = model(image)  # (seq_len, batch, n_classes)
        probs = F.log_softmax(outputs, 2)  # for stability
        preds = probs.argmax(2)  # (seq_len, batch)
        preds = preds.squeeze(1).cpu().numpy()  # remove batch dim

    # CTC-style greedy decoding
    decoded = []
    prev_char = -1
    for p in preds:
        if p != prev_char and p != 0:  # skip blanks and repeats
            decoded.append(idx_to_char.get(p, '?'))
        prev_char = p

    text = ''.join(decoded)
    return [text if text else "(no text detected)"]

# ------------------------------
# 4️⃣ Prediction Route
# ------------------------------
@app.post('/predict')
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    pil = Image.open(BytesIO(data)).convert('L')
    texts = predict_from_image(model, pil, device=model_device)
    return JSONResponse({'text': texts[0]})

# ------------------------------
# 5️⃣ Optional Training Route
# ------------------------------
@app.post('/train')
async def train_endpoint(train_dir: str = Form(...), epochs: int = Form(10)):
    try:
        # You can import your train_loop() here if defined in another file
        from train import train_loop
        train_loop(train_dir, epochs=epochs)
        return {'status': 'ok', 'message': 'training completed or checkpoint saved as crnn_final.pth'}
    except Exception as e:
        return {'status': 'error', 'message': str(e)}

# ------------------------------
# 6️⃣ Run Server
# ------------------------------
if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=8000)
