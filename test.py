import subprocess, requests, io, base64
from PIL import Image

config = {}
with open("config.env") as f:
    for line in f:
        if "=" in line:
            k, v = line.strip().split("=", 1)
            config[k] = v

with open("endpoint.env") as f:
    endpoint_id = f.read().strip().split("=")[1]

token = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()
url = f"https://{config['REGION']}-aiplatform.googleapis.com/v1/projects/{config['PROJECT_ID']}/locations/{config['REGION']}/endpoints/{endpoint_id}:predict"
headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

print(f"Testing URL Image on {endpoint_id}...")
res1 = requests.post(url, headers=headers, json={"instances": [{"image_url": "https://upload.wikimedia.org/wikipedia/commons/a/a3/June_odd-eyed-cat.jpg"}]})
print(res1.json())

print("\nTesting Base64 Image...")
img = Image.new('RGB', (200, 200), color='green')
buf = io.BytesIO()
img.save(buf, format='JPEG')
b64 = base64.b64encode(buf.getvalue()).decode('utf-8')
res2 = requests.post(url, headers=headers, json={"instances": [{"image_b64": b64}]})
print(res2.json())
