from fastapi import APIRouter, UploadFile, File, HTTPException, status
import io
import torch
from torchvision import transforms
import torch.nn as nn
from PIL import Image


fashion_app = APIRouter(prefix='/fashion', tags=['Fashion'])

class FashionCNN(nn.Module):
  def __init__(self):
    super().__init__()
    self.conv_block = nn.Sequential(
        nn.Conv2d(1, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Dropout(0.25),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Dropout(0.25),
    )
    self.fc = nn.Sequential(
        nn.Flatten(),
        nn.Linear(64 * 7 * 7, 128),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(128, 10)
    )

  def forward(self, x):
    x = self.conv_block(x)
    x = self.fc(x)
    return x

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))

])


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = FashionCNN()
model.load_state_dict(torch.load('fashion_model.pth', map_location=device))
model.to(device)
model.eval()


@fashion_app.post('/predict/')
async def check_fashion(file: UploadFile = File(...)):
    try:
        fashion_data = await file.read()

        if not fashion_data:
            raise HTTPException(status_code=400, detail='File dont added')

        img = Image.open(io.BytesIO(fashion_data))
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(img_tensor)
            pred = y_pred.argmax(dim=1).item()

        return {'Answer': pred}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


