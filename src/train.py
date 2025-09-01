import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms

import time

import matplotlib.pyplot as plt
import pandas as pd

from dataset import FoodDataset, dataLoader
from model import FoodClassifier

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    # transforms.RandomHorizontalFlip(),
    # transforms.RandomRotation(),
    transforms.ToTensor(),
])

# #--testing
# dataset = FoodDataset(data_dir = '../data/UECFOOD256_split_dataset/train', transform = transform)
# dataLoader = dataLoader(dataset, 32, True)
# my_model = FoodClassifier(num_classes = 255)
#
# my_images = None
# my_labels = None
# for images, labels in dataLoader:
#     my_images = images
#     my_labels = labels# e.g. torch.Size([32, 3, 128, 128])
#     break  # stop after first batch
# example_out = my_model(my_images)

if __name__ == "__main__":

    train_folder = "../data/UECFOOD256_split_dataset/train"
    valid_folder = "../data/UECFOOD256_split_dataset/val"

    train_dataset = FoodDataset(train_folder, transform)
    val_dataset = FoodDataset(valid_folder, transform)

    train_loader = dataLoader(train_dataset, batch_size = 32, shuffle = True, num_workers = 2)
    val_loader = dataLoader(val_dataset, batch_size = 32, shuffle = False, num_workers = 2)

    num_epoch = 20
    train_losses, val_losses = [], []

    model = FoodClassifier(num_classes = 255)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(model.parameters(), lr = 0.001)

    best_val_loss = float('inf')

    for epoch in range(num_epoch):
        #set the model to train
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
        train_loss = running_loss / len(train_loader.dataset)
        train_losses.append(train_loss)

        #Validation phase
        model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                outputs = model(images)
                loss = criterion(outputs, labels)
                running_loss += loss.item() * images.size(0)

                #check accuracy
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        val_acc = correct / total
        val_loss = running_loss / len(val_loader.dataset)
        val_losses.append(val_loss)

        print(f"Val Accuracy: {val_acc:.2%}")
        print(f"Epoch {epoch+1}/{num_epoch} - Train loss: {train_loss}, Val Loss: {val_loss}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "best_food_model.pth")

    torch.save(model.state_dict(), "last_food_model.pth")