"""Train a neural network with one hidden layer to learn the XOR truth table."""

import torch
from torch import nn


def main():
    torch.manual_seed(7)
    torch.set_num_threads(1)

    inputs = torch.tensor([
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ])
    targets = torch.tensor([[0.0], [1.0], [1.0], [0.0]])

    model = nn.Sequential(
        nn.Linear(2, 4),
        nn.Tanh(),
        nn.Linear(4, 1),
    )
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

    model.train()
    for epoch in range(1, 1001):
        optimizer.zero_grad()
        probabilities = torch.sigmoid(model(inputs))
        loss = loss_fn(probabilities, targets)
        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % 200 == 0:
            print(f"Epoch {epoch:4d} | MSE {loss.item():.6f}")

    model.eval()
    with torch.no_grad():
        probabilities = torch.sigmoid(model(inputs))
        predictions = (probabilities >= 0.5).int()

    print("\nXOR truth table")
    print("x1  x2  target  P(1)    prediction")
    for pair, target, probability, prediction in zip(
        inputs.int().tolist(),
        targets.int().flatten().tolist(),
        probabilities.flatten().tolist(),
        predictions.flatten().tolist(),
    ):
        x1, x2 = pair
        print(f"{x1:2d}  {x2:2d}  {target:6d}  {probability:.4f}  {prediction:10d}")


if __name__ == "__main__":
    main()
