# ------------------------- 1 -------------------------

# """
#     NN bu suniy neyron tarmoq, odamlarning miyasi qanday ishlasa shunga taqlid qilgan holda ishlaydi
# u malumotlar orasidagi murakkab bogliqliklarni topadi va ularni bashorat tasniflash yoki
# tanish vazifalarida qiladi. 
#     NN bir nechta layerlardan iborat 
#     1. Input Layerda malumot kiradi.
#     2. Hidden Layerda bu qatlamlarda hisob-kitoblar bajariladi, model organadi.
#     3. Output Layerda natija chiqadi.
#     Har bir qatlam neyronlardan tashkil topgan, har bir neyron oziga kirgan qiymatlarni weightlarini 
# va bias yordamida ozgartiradi.
# """

# ------------------------- 2 -----------------------------

# """
# Multi-Head Attention bu modelning turli joylarga etibor qaratish imkonini beradi.
# Oddiy attention faqat bitta joyga etibor beradi multi-head esa bir vaqtning ozida bir nechta joylarga etibor qarata 
# oladi.

# MultiHeadAttention uchta asosiy vektorni ishlatadi:
# Q (Query) — model nimani qidiryapti
# K (Key) — modelda nimalar bor
# V (Value) — haqiqiy malumot qiymatlari
# """

# class SimpleMultiHeadAttention(nn.Module):
#     def __init__(self, embed_dim: int, num_heads: int):
#         super().__init__()
#         assert embed_dim % num_heads == 0, "embed_dim num_heads ga bo'linishi shart"
#         self.embed_dim = embed_dim
#         self.num_heads = num_heads
#         self.dk = embed_dim // num_heads  # har bir head o'lchami

#         self.Wq = nn.Linear(embed_dim, embed_dim, bias=False)
#         self.Wk = nn.Linear(embed_dim, embed_dim, bias=False)
#         self.Wv = nn.Linear(embed_dim, embed_dim, bias=False)

#         self.Wo = nn.Linear(embed_dim, embed_dim, bias=False)

#     def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
#         B, S, E = x.shape
#         x = x.view(B, S, self.num_heads, self.dk)   
#         x = x.transpose(1, 2)                        
#         return x

#     def _combine_heads(self, x: torch.Tensor) -> torch.Tensor:
#         B, H, S, dk = x.shape
#         x = x.transpose(1, 2).contiguous()          
#         x = x.view(B, S, H * dk)                    
#         return x

#     def forward(self, x: torch.Tensor):
#         B, S, E = x.shape

#         Q = self.Wq(x)  
#         K = self.Wk(x)  
#         V = self.Wv(x)  

#         Q = self._split_heads(Q)  
#         K = self._split_heads(K)  
#         V = self._split_heads(V)  

#         scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.dk ** 0.5)

#         attn = F.softmax(scores, dim=-1) 

#         context = torch.matmul(attn, V)   

#         context = self._combine_heads(context)

#         out = self.Wo(context)

#         return out, attn


# """
# embed_dim — kirish vektorining uzunligi (masalan, 16)
# num_heads — nechta head parallel ishlashini bildiradi
# Wq, Wk, Wv — kiruvchi malumotdan mos ravishda Query, Key, Value proyeksiyalarni hosil qiladi
# Wo — barcha headlardan birlashtirilgan kontekstni yakuniy chiqishga otkazadi
# _split_heads funksiyasi Q, K, V ni headlar boyicha ajratib beradi
# B batch, S sequence length, H head soni, dk har bir headning olchami
# _combine_heads funksiyasi headlar bilan ishlash tugagandan song ularni yana
# birlashtiradi shunda model chiqishi dastlabki embedding olchamiga qaytadi
# forward() — asosiy hisoblash uyerda barcha hisob kitoblar boladi
# Q, K, V hosil qilib keyin headlarga bolib chiqamiz 
# attention scoreda query va keylar oxshashligini topamiz raqam kotta bob ketmasligi uchun bolamiz
# Softmax orqali normalizatsiya qilinadi har bir qator boyicha summasi 1 bolgan ehtimollar 
# chiqadi — bu attention weight
# har bir query token uchun tegishli V qiymatlar attention ogirliklari bilan yigiladi.
# barcha headlarning natijalarini birlashtiriladi
# Wo bilan chiqish qayta proyeksiya qilinadi
# out — modelning chiqishi, (B, S, E) shaklda boladi
# attn — har bir head uchun attention ogirliklari (B, H, S, S)shaklda boladi
# """

# ------------------------- 3 ---------------------------

# train_model.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

data_dir = "/home/ilkhomov/.cache/kagglehub/datasets/alessiocorrado99/animals10/versions/2/raw-img"

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])
dataset = ImageFolder(root=data_dir, transform=transform)
trainloader = DataLoader(dataset, batch_size=32, shuffle=True)
classes = dataset.classes
print("Classes:", classes)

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
model = SimpleCNN(num_classes=len(classes)).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(5):
    running_loss = 0.0
    for imgs, labels in trainloader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"Epoch [{epoch+1}/2], Loss: {running_loss/len(trainloader):.4f}")

torch.save(model.state_dict(), "animal_cnn.pth")
print("Model 'animal_cnn.pth' sifatida saqlandi.")
