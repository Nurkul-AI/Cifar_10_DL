import streamlit as st
import requests
from PIL import Image
from fastapi import UploadFile, File, FastAPI, HTTPException
import io
import uvicorn
import torch
from torchvision import transforms
import torch.nn as nn
from PIL import Image



transforms = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((32, 32)),
    transforms.ToTensor()
])


class CheckCifar10(nn.Module):
    def __init__(self):
        super().__init__()

        self.first = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

        )
        self.second = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.first(x)
        x = self.second(x)
        return x





device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = CheckCifar10()

model.load_state_dict(
    torch.load('model_cifar_nur.pth', map_location=device)
)

model.to(device)
model.eval()


class_names = [

    'airplane',
    'automobile',
    'bird',
    'cat',
    'deer',
    'dog',
    'frog',
    'horse',
    'ship',
    'truck'

]



file = st.file_uploader('Upload image', type=['png', 'jpg', 'jpeg'])

if file is None:
    st.warning('Image not found')
else:
    img = Image.open(file)
    st.image(img)

    if st.button('Check'):
        file_bytes = file.getvalue()
        img = Image.open(io.BytesIO(file_bytes))

        image_tensor = transforms(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(image_tensor)
            pred = torch.argmax(y_pred, dim=1).item()

        st.success(f'Answer: {class_names[pred]}')