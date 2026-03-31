import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.models as models
from matplotlib import pyplot as plt
from torchvision import transforms
import os

def save_model(model, filename):
    """Saves the model's learned weights to a file."""
    torch.save(model.state_dict(), filename)
    print(f"Model saved to {filename}")

def load_model(model, filename, device):
    """Loads the weights back into the model blueprint."""
    # map_location ensures it loads correctly whether you are on CPU or GPU
    model.load_state_dict(torch.load(filename, map_location=device))
    print(f"Model loaded from {filename}")


class CNN(nn.Module):
    def __init__(self, in_channels=1, image_size=28):
        super(CNN, self).__init__()

        # Layer 1
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=16, kernel_size=3)
        # Layer 2
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3)

        # Pooling (Used by both layers)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        final_map_size = ((image_size - 2) // 2 - 2) // 2

        # The voting layer automatically adjusts based on the math
        self.fc1 = nn.Linear(in_features=32 * final_map_size * final_map_size, out_features=10)

    def forward(self, x):
        # Block 1
        x = self.conv1(x)
        x = F.relu(x)
        x = self.pool(x)

        # Block 2
        x = self.conv2(x)
        x = F.relu(x)
        x = self.pool(x)

        # Flatten dynamically
        x = x.view(x.size(0), -1)

        x = self.fc1(x)
        return x


def load_data(dataset_name, batch_size=64):
    """Downloads and prepares the specified dataset."""
    base_transform = transforms.Compose([transforms.ToTensor()])
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p = 0.5),
        transforms.RandomRotation(10),
        transforms.ToTensor()
    ])


    if dataset_name == "MNIST":
        train_set = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=base_transform)
        test_set = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=base_transform)

    elif dataset_name == "FashionMNIST":
        train_set = torchvision.datasets.FashionMNIST(root='./data', train=True, download=True, transform=train_transform)
        test_set = torchvision.datasets.FashionMNIST(root='./data', train=False, download=True, transform=base_transform)

    elif dataset_name == "CIFAR10":
        train_set = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=train_transform)
        test_set = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=base_transform)

    else:
        raise ValueError("Dataset not supported!")

    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True)
    return train_loader, test_set


def train_model(model, train_loader, criterion, optimizer, epochs, device):
    """Trains the CNN model over a specified number of epochs."""
    model.train()

    for epoch in range(epochs):
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch {epoch + 1}/{epochs}, Loss: {running_loss / len(train_loader):.4f}")


def test_and_visualize(model, test_set, device, classes, num_images=5):
    """Picks random images from the test set and visualizes the predictions."""
    model.eval()
    indices = [random.randint(0, len(test_set) - 1) for _ in range(num_images)]
    fig, axes = plt.subplots(1, num_images, figsize=(15, 3))

    with torch.no_grad():
        for i, idx in enumerate(indices):
            image, label = test_set[idx]
            image_tensor = image.unsqueeze(0).to(device)

            output = model(image_tensor)
            predicted_label = torch.argmax(output).item()

            ax = axes[i]

            # Fix for PyTorch vs Matplotlib dimension mismatch
            if image.shape[0] == 1:
                img_to_plot = image.squeeze().numpy()
                ax.imshow(img_to_plot, cmap='gray')
            else:
                img_to_plot = image.numpy().transpose(1, 2, 0)
                ax.imshow(img_to_plot)

            color = 'green' if predicted_label == label else 'red'
            # Use the classes list to translate the math into words
            ax.set_title(f"Pred: {classes[predicted_label]}\nTrue: {classes[label]}", color=color)
            ax.axis('off')

    plt.tight_layout()
    # Notice we removed plt.show() from here so the loop doesn't pause!


def calculate_accuracy(model, test_set, device):
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=64)
    model.eval()

    correct_guesses = 0
    total_images = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            # 1. Get the raw votes
            outputs = model(images)

            # 2. Extract the final prediction (index of the highest vote)
            predictions = torch.argmax(outputs, dim=1)

            # 3. Update our tallies
            total_images += labels.size(0)
            correct_guesses += (predictions == labels).sum().item()

    return (correct_guesses / total_images) * 100


def plt_accuracies(accuracies):
    # Extract the names and scores into standard lists
    model_names = list(accuracies.keys())
    model_scores = list(accuracies.values())

    # Create a new figure for the bar chart
    plt.figure(figsize=(10, 6))

    # Color the custom models blue and the ResNet models orange
    colors = ['blue', 'blue', 'blue', 'orange', 'orange', 'orange']
    plt.bar(model_names, model_scores, color=colors)

    # Add labels to make it clear
    plt.title("Custom CNN vs. ResNet-18 Final Accuracy")
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 100)  # Lock the Y-axis from 0 to 100%

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")

    criterion = nn.CrossEntropyLoss()

    digits_resnet = models.resnet18()
    clothes_resnet = models.resnet18()
    planes_resnet = models.resnet18()

    digits_resnet.fc = nn.Linear(digits_resnet.fc.in_features, 10)
    digits_resnet.conv1 = nn.Conv2d(in_channels=1, out_channels=64, kernel_size=7, stride=2, padding=3, bias=False)

    clothes_resnet.fc = nn.Linear(clothes_resnet.fc.in_features, 10)
    clothes_resnet.conv1 = nn.Conv2d(in_channels=1, out_channels=64, kernel_size=7, stride=2, padding=3, bias=False)

    planes_resnet.fc = nn.Linear(planes_resnet.fc.in_features, 10)



    models_to_train = {
        "Digits": {
            "model": CNN(in_channels=1, image_size=28).to(device),
            "dataset": "MNIST",
            "epochs": 3,
            "classes": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
            "filename": "digits_cnn.pth"
        },
        "Clothes": {
            "model": CNN(in_channels=1, image_size=28).to(device),
            "dataset": "FashionMNIST",
            "epochs": 5,
            "classes": ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"],
            "filename": "clothes_cnn.pth"
        },
        "Planes": {
            "model": CNN(in_channels=3, image_size=32).to(device),
            "dataset": "CIFAR10",
            "epochs": 8,
            "classes": ["Plane", "Car", "Bird", "Cat", "Deer", "Dog", "Frog", "Horse", "Ship", "Truck"],
            "filename": "planes_cnn.pth"
        },
        "Digits ResNet": {
            "model": digits_resnet.to(device),
            "dataset": "MNIST",
            "epochs": 3,
            "classes": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
            "filename": "digits_resnet.pth"
        },
        "Clothes ResNet": {
            "model": clothes_resnet.to(device),
            "dataset": "FashionMNIST",
            "epochs": 5,
            "classes": ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"],
            "filename": "clothes_resnet.pth"
        },
        "Planes ResNet": {
            "model": planes_resnet.to(device),
            "dataset": "CIFAR10",
            "epochs": 8,
            "classes": ["Plane", "Car", "Bird", "Cat", "Deer", "Dog", "Frog", "Horse", "Ship", "Truck"],
            "filename": "planes_resnet.pth"
        }
    }


    accuracies = {}
    for name, info in models_to_train.items():
        print(f"--- Processing {name} Model ---")

        _, test_set = load_data(dataset_name=info["dataset"], batch_size=64)  # Load test set to determine filename

        if os.path.exists(info["filename"]):
            # Scenario A: We already have the brain
            load_model(info["model"], info["filename"], device)
        else:
            # Scenario B: We need to train from scratch
            train_loader, _ = load_data(dataset_name=info["dataset"], batch_size=64)
            optimizer = optim.Adam(info["model"].parameters(), lr=0.001)

            train_model(info["model"], train_loader, criterion, optimizer, info["epochs"], device)
            save_model(info["model"], info["filename"])  # Save it for next time!

        # Finally, test and visualize (runs for both scenarios)
        accuracies[name] = calculate_accuracy(info["model"], test_set, device)
        test_and_visualize(info["model"], test_set, device, classes=info["classes"], num_images=5)
        print("\n")

    # Show all 3 graphs simultaneously at the very end of the script
    plt_accuracies(accuracies)
    plt.show()


if __name__ == '__main__':
    main()

# models training:
# --- Processing Digits Model ---
# Epoch 1/3, Loss: 0.2648
# Epoch 2/3, Loss: 0.0807
# Epoch 3/3, Loss: 0.0610

# --- Processing Clothes Model ---
# Epoch 1/5, Loss: 0.6788
# Epoch 2/5, Loss: 0.4764
# Epoch 3/5, Loss: 0.4292
# Epoch 4/5, Loss: 0.3983
# Epoch 5/5, Loss: 0.3779

# --- Processing Planes Model ---
# Epoch 1/8, Loss: 1.6695
# Epoch 2/8, Loss: 1.3831
# Epoch 3/8, Loss: 1.2847
# Epoch 4/8, Loss: 1.2285
# Epoch 5/8, Loss: 1.1808
# Epoch 6/8, Loss: 1.1372
# Epoch 7/8, Loss: 1.1071
# Epoch 8/8, Loss: 1.0796

# --- Processing Digits ResNet Model ---
# Epoch 1/3, Loss: 0.1340
# Epoch 2/3, Loss: 0.0598
# Epoch 3/3, Loss: 0.0444

# --- Processing Clothes ResNet Model ---
# Epoch 1/5, Loss: 0.4935
# Epoch 2/5, Loss: 0.3689
# Epoch 3/5, Loss: 0.3295
# Epoch 4/5, Loss: 0.3082
# Epoch 5/5, Loss: 0.2909

# --- Processing Planes ResNet Model ---
# Epoch 1/8, Loss: 1.4520
# Epoch 2/8, Loss: 1.1009
# Epoch 3/8, Loss: 0.9439
# Epoch 4/8, Loss: 0.8501
# Epoch 5/8, Loss: 0.7733
# Epoch 6/8, Loss: 0.7197
# Epoch 7/8, Loss: 0.6691
# Epoch 8/8, Loss: 0.6240