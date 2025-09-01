from model import FoodClassifier
import torch
import torchvision.transforms as transforms
from dataset import FoodDataset, dataLoader
from model import FoodClassifier


if __name__ == "__main__":
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
    ])


    test_folder = "../data/UECFOOD256_split_dataset/val"
    test_dataset = FoodDataset(test_folder, transform)
    test_loader = dataLoader(test_dataset, batch_size = 32, shuffle = True, num_workers = 2)

    # Recreate the model architecture
    model = FoodClassifier(num_classes=255)
    # Load the saved weights
    model.load_state_dict(torch.load("last_food_model.pth"))
    # Set to evaluation mode (important for inference)
    model.eval()
    print("Loaded Model")

    #start evaluation
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            _, predicted = outputs.max(1)
            total+= labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = 100 * correct / total
    print(f"Test Accuracy: {accuracy:.2f}%")