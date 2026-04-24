import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np


device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}", flush=True)


class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.gate_scores = nn.Parameter(torch.ones(out_features, in_features) * 3.0)

    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores)
        return F.linear(x, self.weight * gates, self.bias)


class SelfPruningNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = PrunableLinear(3072, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.fc2 = PrunableLinear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.fc3 = PrunableLinear(256, 10)

    def forward(self, x):
        x = x.view(x.size(0), 3072)
        x = self.fc1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.fc2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.fc3(x)
        return x


def sparsity_loss(model):
    total = 0.0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            total = total + torch.sigmoid(module.gate_scores).sum()
    return total


def get_sparsity(model, threshold=0.05):
    total_gates = 0
    pruned_gates = 0

    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores)
            pruned_gates += (gates < threshold).sum().item()
            total_gates += gates.numel()

    if total_gates == 0:
        return 0.0

    return 100.0 * pruned_gates / total_gates


def evaluate(model):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in testloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            predictions = outputs.argmax(dim=1)
            total += labels.size(0)
            correct += (predictions == labels).sum().item()

    return 100.0 * correct / total


def collect_gate_values(model):
    gate_values = []

    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores).detach().cpu().numpy().ravel()
            gate_values.append(gates)

    if not gate_values:
        return np.array([])

    return np.concatenate(gate_values)


def train_model(lambda_val, epochs=10):
    model = SelfPruningNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        running_ce_loss = 0.0

        for inputs, labels in trainloader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            ce_loss = criterion(outputs, labels)
            loss = ce_loss + lambda_val * sparsity_loss(model)
            loss.backward()
            optimizer.step()

            running_ce_loss += ce_loss.item()

        avg_ce_loss = running_ce_loss / len(trainloader)
        accuracy = evaluate(model)
        sparsity = get_sparsity(model)
        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"CE loss: {avg_ce_loss:.4f} | "
            f"Sparsity: {sparsity:.2f}% | "
            f"Accuracy: {accuracy:.2f}%",
            flush=True,
        )

    gate_values = collect_gate_values(model)
    print(
        f"Gate min: {gate_values.min():.4f} | Gate mean: {gate_values.mean():.4f}",
        flush=True,
    )

    final_acc = evaluate(model)
    final_sparsity = get_sparsity(model)
    return model, final_acc, final_sparsity


trainloader = None
testloader = None


def main():
    global trainloader, testloader

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )

    trainset = torchvision.datasets.CIFAR10(
        root="./data",
        train=True,
        download=True,
        transform=transform,
    )
    trainloader = torch.utils.data.DataLoader(
        trainset,
        batch_size=64,
        shuffle=True,
        num_workers=0,
    )

    testset = torchvision.datasets.CIFAR10(
        root="./data",
        train=False,
        download=True,
        transform=transform,
    )
    testloader = torch.utils.data.DataLoader(
        testset,
        batch_size=64,
        shuffle=False,
        num_workers=0,
    )

    print("Data loaded.", flush=True)

    lambdas = [0.0001, 0.001, 0.01]
    results = []

    for lambda_val in lambdas:
        print(f"\nTraining model with lambda = {lambda_val}", flush=True)
        model, final_acc, final_sparsity = train_model(lambda_val, epochs=10)
        results.append(
            {
                "lambda": lambda_val,
                "model": model,
                "accuracy": final_acc,
                "sparsity": final_sparsity,
            }
        )

    print("\nSummary", flush=True)
    print("Lambda | Test Accuracy | Sparsity %", flush=True)
    for result in results:
        print(
            f"{result['lambda']:<6} | "
            f"{result['accuracy']:<13.2f} | "
            f"{result['sparsity']:.2f}",
            flush=True,
        )

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for axis, result in zip(axes, results):
        gate_values = collect_gate_values(result["model"])
        axis.hist(gate_values, bins=50, color="steelblue", edgecolor="black", alpha=0.8)
        axis.axvline(0.05, color="red", linestyle="--", linewidth=2)
        axis.set_xlim(0.0, 1.0)
        axis.set_xlabel("Gate value")
        axis.set_ylabel("Count")
        axis.set_title(
            f"lambda={result['lambda']}\n"
            f"acc={result['accuracy']:.2f}% | sparsity={result['sparsity']:.2f}%"
        )

    fig.tight_layout()
    fig.savefig("gate_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Plot saved as gate_distribution.png", flush=True)


if __name__ == "__main__":
    main()
