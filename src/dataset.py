
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms


from torchvision.datasets import ImageFolder


class FoodDataset(Dataset):
    def __init__(self, data_dir, transform = None):
        # Load dataset (RadioML, npz, or custom format)
        self.data = ImageFolder(data_dir, transform=transform)

    def __len__(self):
        return len(self.data)


    def __getitem__(self, idx):
        return self.data[idx]

    @property
    def classes(self):
        return self.data.classes


def dataLoader(dataset: FoodDataset, batch_size: int, shuffle = True, num_workers = 0) -> DataLoader:
    return DataLoader(dataset, batch_size = batch_size, shuffle = shuffle, num_workers = num_workers)



