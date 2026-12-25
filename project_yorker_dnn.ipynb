# Numerical computation
import numpy as np

# Data manipulation
import pandas as pd

# PyTorch
import torch
import torch.nn as nn
import torch.optim as optim

# Dataset handling
from torch.utils.data import TensorDataset, DataLoader

# Data visualization
import matplotlib.pyplot as plt

# Dataset splitting
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


data=np.load("project_yorker_dataset_exact50.npz")
X=data['X']
Y=data['Y']

X_train, X_temp, Y_train, Y_temp = train_test_split(
    X, Y, test_size=0.30, random_state=42
)

X_val, X_test, Y_val, Y_test = train_test_split(
    X_temp, Y_temp, test_size=0.50, random_state=42
)

scaler_X=StandardScaler()
scaler_Y=StandardScaler()

X_train=scaler_X.fit_transform(X_train)
X_test=scaler_X.transform(X_test)
X_val=scaler_X.transform(X_val)

Y_train = scaler_Y.fit_transform(Y_train)
Y_val = scaler_Y.transform(Y_val)
Y_test = scaler_Y.transform(Y_test)

X_train = torch.tensor(X_train, dtype=torch.float32)
Y_train = torch.tensor(Y_train, dtype=torch.float32)

X_val = torch.tensor(X_val, dtype=torch.float32)
Y_val = torch.tensor(Y_val, dtype=torch.float32)

X_test = torch.tensor(X_test, dtype=torch.float32)
Y_test = torch.tensor(Y_test, dtype=torch.float32)

train_dataset=TensorDataset(X_train,Y_train)
val_dataset=TensorDataset(X_val,Y_val)
test_dataset=TensorDataset(X_test,Y_test)

torch.manual_seed(42)
np.random.seed(42)

train_loader=DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader=DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False,

)
test_loader=DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,

)


model = nn.Sequential(
    nn.Linear(5,1024),
    nn.ReLU(),

    nn.Linear(1024,512),
    nn.ReLU(),

    nn.Linear(512, 2)
)

loss_function=nn.MSELoss()
optimizer=optim.Adam(
    model.parameters(),
    lr=0.001,
)
train_losses = []
val_losses = []
epoch_loss=0

#Training Loop
for epoch in range(1012):

 model.train()
 total_loss=0

 for X_batch, Y_batch in train_loader:

     optimizer.zero_grad()
     prediction=model(X_batch)
     loss=loss_function(prediction,Y_batch)
     loss.backward()
     optimizer.step()
     total_loss+=loss.item()*X_batch.size(0)

 epoch_loss=total_loss/len(train_dataset)

#Validation Loop
 model.eval()
 val_loss=0
 with torch.no_grad():
  for X_batch,Y_batch in val_loader:
    prediction=model(X_batch)
    loss=loss_function(prediction,Y_batch)
    val_loss+=loss.item()*X_batch.size(0)


 val_loss/=len(val_dataset)
 train_losses.append(epoch_loss)
 val_losses.append(val_loss)

import matplotlib.pyplot as plt

import matplotlib.pyplot as plt

plt.figure(figsize=(9,5))

plt.plot(train_losses, label='Training Loss')
plt.plot(val_losses, label='Validation Loss')

plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.title('Training vs Validation Loss')
plt.legend()
plt.grid(True)

plt.show()

# Testing the model
model.eval()

test_loss = 0
predictions = []
actual_values = []

with torch.no_grad():
    for X_batch, Y_batch in test_loader:

        prediction = model(X_batch)

        loss = loss_function(prediction, Y_batch)
        test_loss += loss.item() * X_batch.size(0)

        predictions.append(prediction)
        actual_values.append(Y_batch)

test_loss /= len(test_dataset)

# Combine all batches
predictions = torch.cat(predictions, dim=0)
actual_values = torch.cat(actual_values, dim=0)

print(f"Test MSE Loss: {test_loss:.6f}")

print("Predictions shape:", predictions.shape)
print("Actual values shape:", actual_values.shape)
pred_np = predictions.numpy()
actual_np = actual_values.numpy()

# Reverse standardisation
pred_np = scaler_Y.inverse_transform(pred_np)
actual_np = scaler_Y.inverse_transform(actual_np)

# Absolute errors
errors = np.abs(pred_np - actual_np)

# Mean Absolute Error
mae = np.mean(errors, axis=0)

# Root Mean Squared Error
rmse = np.sqrt(np.mean((pred_np - actual_np)**2, axis=0))

print(f"X MAE: {mae[0]:.4f} m")
print(f"Y MAE: {mae[1]:.4f} m")

print(f"X RMSE: {rmse[0]:.4f} m")
print(f"Y RMSE: {rmse[1]:.4f} m")

import matplotlib.pyplot as plt
import numpy as np

# Convert tensors to NumPy
actual_scaled = Y_test.cpu().numpy()
predicted_scaled = predictions.cpu().numpy()

# Convert back to physical units (metres)
actual = scaler_Y.inverse_transform(actual_scaled)
predicted = scaler_Y.inverse_transform(predicted_scaled)

# Create plots
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# X coordinate
axes[0].scatter(actual[:, 0], predicted[:, 0], alpha=0.6)

x_min = min(actual[:, 0].min(), predicted[:, 0].min())
x_max = max(actual[:, 0].max(), predicted[:, 0].max())

axes[0].plot([x_min, x_max], [x_min, x_max],
             'r--', label='Perfect prediction')

axes[0].set_xlabel('Actual X (m)')
axes[0].set_ylabel('Predicted X (m)')
axes[0].set_title('Actual vs Predicted X')
axes[0].legend()
axes[0].grid(True)

# H coordinate
axes[1].scatter(actual[:, 1], predicted[:, 1], alpha=0.6)

h_min = min(actual[:, 1].min(), predicted[:, 1].min())
h_max = max(actual[:, 1].max(), predicted[:, 1].max())

axes[1].plot([h_min, h_max], [h_min, h_max],
             'r--', label='Perfect prediction')

axes[1].set_xlabel('Actual H (m)')
axes[1].set_ylabel('Predicted H (m)')
axes[1].set_title('Actual vs Predicted H')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()


# Residual = Predicted - Actual
x_error = predicted[:, 0] - actual[:, 0]

plt.figure(figsize=(10, 5))

plt.scatter(actual[:, 0], x_error, alpha=0.6)

plt.axhline(0, color='red', linestyle='--',
            label='Zero error')

plt.xlabel('Actual X (m)')
plt.ylabel('Prediction Error (m)')
plt.title('Horizontal Prediction Residuals')
plt.legend()
plt.grid(True)
plt.show()

bins = [0, 5, 10, 15, 20, 25, 30, 40]

for i in range(len(bins)-1):

    mask = (
        (actual[:, 0] >= bins[i]) &
        (actual[:, 0] < bins[i+1])
    )

    if np.sum(mask) > 0:
        mae = np.mean(np.abs(x_error[mask]))

        print(
            f"{bins[i]}-{bins[i+1]} m: "
            f"MAE = {mae:.4f} m "
            f"(n={np.sum(mask)})"
        )
        X_test_original = scaler_X.inverse_transform(
    X_test.detach().cpu().numpy()
)

Y_test_original = scaler_Y.inverse_transform(
    Y_test.detach().cpu().numpy()
)

X_analytical = (
    X_test_original[:, 0] *
    X_test_original[:, 4]
)

X_actual = Y_test_original[:, 0]

analytical_mae = np.mean(
    np.abs(X_analytical - X_actual)
)

print("Exact-50 Analytical X MAE:", analytical_mae)


print("Input scaler mean:", scaler_X.mean_)
print("Target scaler mean:", scaler_Y.mean_)

