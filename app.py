import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import gradio as gr

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 16 * 16, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = SimpleCNN(num_classes=10).to(device)
model.load_state_dict(torch.load("animal_cnn.pth", map_location=device))
model.eval()

classes = ['it', 'ot', 'fil', 'kapalak', 'tovuq', 'mushuk', 'sigir', 'qoy', 'orgimchak', 'olmaxon']

def predict(image):
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor()
    ])
    img = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(img)
        probs = F.softmax(outputs, dim=1)[0]
    return {classes[i]: float(probs[i]) for i in range(len(classes))}

gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(),
    title="Animals10 Image Recognition",
    description="Rasm yuklang — model hayvon turini bashorat qiladi."
).launch(share=True)
