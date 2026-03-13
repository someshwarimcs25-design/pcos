import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os

class PCOSClassifier(nn.Module):
    def __init__(self, input_size=4, hidden_size=16, output_size=1):
        super(PCOSClassifier, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)

def generate_synthetic_data(num_samples=1000):
    # Features: [count, avg_area, avg_diameter, peripheral_ratio]
    # Normal cases
    normal_count = np.random.randint(2, 9, size=(num_samples // 2, 1))
    normal_area = np.random.uniform(5.0, 15.0, size=(num_samples // 2, 1))
    normal_dia = np.random.uniform(2.0, 5.0, size=(num_samples // 2, 1))
    normal_pratio = np.random.uniform(0.1, 0.4, size=(num_samples // 2, 1))
    normal_labels = np.zeros((num_samples // 2, 1))
    
    normal_data = np.hstack((normal_count, normal_area, normal_dia, normal_pratio))
    
    # PCOS cases
    pcos_count = np.random.randint(12, 35, size=(num_samples // 2, 1))
    pcos_area = np.random.uniform(1.0, 8.0, size=(num_samples // 2, 1))
    pcos_dia = np.random.uniform(1.0, 3.5, size=(num_samples // 2, 1))
    pcos_pratio = np.random.uniform(0.6, 1.0, size=(num_samples // 2, 1))
    pcos_labels = np.ones((num_samples // 2, 1))
    
    pcos_data = np.hstack((pcos_count, pcos_area, pcos_dia, pcos_pratio))
    
    X = np.vstack((normal_data, pcos_data))
    y = np.vstack((normal_labels, pcos_labels))
    
    # Needs scaling but we will keep it simple and just do it dynamically in app.py if needed
    # Actually, scaling is important for MLPs. We will assume the inputs are pre-scaled in app.py
    # Let's scale the data here so we have some mean/std
    
    X_mean = np.mean(X, axis=0)
    X_std = np.std(X, axis=0)
    X_scaled = (X - X_mean) / (X_std + 1e-8)
    
    return torch.tensor(X_scaled, dtype=torch.float32), torch.tensor(y, dtype=torch.float32), X_mean, X_std

def train_model():
    X, y, X_mean, X_std = generate_synthetic_data(2000)
    
    dataset = TensorDataset(X, y)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    model = PCOSClassifier()
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    
    epochs = 100
    for epoch in range(epochs):
        for inputs, targets in dataloader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
        if (epoch+1) % 20 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")
            
    # Save the model and normalization params
    torch.save({
        'model_state_dict': model.state_dict(),
        'means': X_mean,
        'stds': X_std
    }, 'pcos_classifier.pt')
    
    print("Model saved to pcos_classifier.pt")
    
if __name__ == '__main__':
    train_model()
