import os, io, base64, requests, torch, uvicorn
import torchvision.transforms as T
from PIL import Image
from fastapi import FastAPI, Request

app = FastAPI()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

weights_path = "weights/model.pt"
if os.path.exists(weights_path):
    weights = torch.load(weights_path, map_location=device, weights_only=True)
else:
    weights = torch.randn(3, 912, 912, dtype=torch.float32, device=device)

transform = T.Compose([T.Resize((912, 912)), T.ToTensor()])

@app.get(os.environ.get("AIP_HEALTH_ROUTE", "/health"))
def health(): return {}

@app.post(os.environ.get("AIP_PREDICT_ROUTE", "/predict"))
async def predict(req: Request):
    preds = []
    for i in (await req.json()).get("instances", []):
        try:
            if "image_url" in i:
                img = Image.open(io.BytesIO(requests.get(i["image_url"], timeout=5, headers={"User-Agent": "Mozilla/5.0"}).content)).convert("RGB")
            else:
                img = Image.open(io.BytesIO(base64.b64decode(i.get("image_b64", i.get("b64", ""))))).convert("RGB")
            out = transform(img).to(device) * weights
            preds.append({"mean": out.mean().item(), "device": str(device)})
        except Exception as e:
            preds.append({"error": str(e)})
    return {"predictions": preds}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("AIP_HTTP_PORT", 8080)))
