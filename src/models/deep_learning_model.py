import torch
import torch.nn as nn
import torch.optim as optim

class SimpleMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1)
        )
    def forward(self, x):
        return self.net(x)

def train_dl_model(X_train, y_train, epochs=20):
    input_dim = X_train.shape[1]
    model = SimpleMLP(input_dim)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    
    X_filled = X_train.fillna(0)
    X_t = torch.tensor(X_filled.values, dtype=torch.float32)
    y_t = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)
    
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        out = model(X_t)
        loss = criterion(out, y_t)
        loss.backward()
        optimizer.step()
    model.eval()
    return model

def predict_dl_model(model, X_test):
    X_filled = X_test.fillna(0)
    X_t = torch.tensor(X_filled.values, dtype=torch.float32)
    with torch.no_grad():
        preds = model(X_t).numpy().flatten()
    return preds
