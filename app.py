from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
import torch
import torch.nn as nn
import os
from torchvision import transforms
from PIL import Image
from transformers import ViTModel

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
class CNNBlock(nn.Module):
    def __init__(self):
        super(CNNBlock, self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(128 * 28 * 28, 128), nn.ReLU()
        )

    def forward(self, x):
        return self.model(x)

class CNNViTModel(nn.Module):
    def __init__(self, num_classes):
        super(CNNViTModel, self).__init__()
        self.cnn = CNNBlock()
        self.vit = ViTModel.from_pretrained("google/vit-base-patch16-224-in21k")
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(128 + 768, num_classes)

    def forward(self, x):
        cnn_feat = self.cnn(x)
        vit_out = self.vit(pixel_values=x).last_hidden_state
        vit_feat = self.pool(vit_out.transpose(1, 2)).squeeze(-1)
        combined = torch.cat([cnn_feat, vit_feat], dim=1)
        return self.fc(combined)

model = CNNViTModel(num_classes=4)  # Update with your number of classes
model.load_state_dict(torch.load(r'C:\Users\dellinspiron\Desktop\brain_tumor_webapp\model\vit_cnn_best_model.pth', map_location=DEVICE))
model.eval().to(DEVICE)

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

CLASSES = ["glioma", "meningioma", "no_tumor", "pituitary"]  # Update this

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files['image']
        if file:
            filename = secure_filename(file.filename)
            path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(path)

            # Prediction
            image = Image.open(path).convert('RGB')
            image = transform(image).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                output = model(image)
                _, pred = torch.max(output, 1)
                label = CLASSES[pred.item()]
            return render_template('index.html', label=label, image_url=path)

    return render_template('index.html', label=None)

if __name__ == '__main__':
    app.run(debug=True)
