from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
import os
from PIL import Image
from torchvision.transforms import ToTensor, Resize, Compose
class AnimalDataset(Dataset):
    def __init__(self,root,train=True,transform=None):
        self.transform = transform
        if train:
            mode ="train_img"
        else:
            mode ="test_img"
        self.root = os.path.join(root,mode)
        # print(os.listdir(self.root))
        self.categories = ['butterfly', 'cat', 'chicken', 'cow', 'dog', 'elephant', 'horse', 'sheep', 'spider', 'squirrel']
        self.images_path = []
        self.labels = []
        for i, categories in enumerate(self.categories):
            data_files_path = os.path.join(self.root,categories)
            for file_name in os.listdir(data_files_path):
                file_path = os.path.join(data_files_path, file_name)
                self.images_path.append(file_path)
                self.labels.append(i)
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        image_path = self.images_path[idx]
        image = Image.open(image_path).convert('RGB')
        # image = cv2.imread(image_path)
        if self.transform:
            image = self.transform(image)
        label = self.labels[idx]
        return image,label
if __name__ == '__main__':
    root = "animals"
    transform = Compose([
        Resize((200,200)),
        ToTensor(),
    ])
    epochs = 10
    dataset = AnimalDataset(root, train = True,transform=transform)
    training_dataloader = DataLoader(
        dataset=dataset,
        batch_size=8,
        num_workers=4,
        shuffle=True,
        drop_last=True
    )
    for epoch in range(epochs):
        for image, labels in training_dataloader:
            print(image.shape)
            print(labels)

    # images, labels = dataset.__getitem__(8234)
    # images.show()
    # cv2.imshow("image",images)
    # cv2.waitKey(0)
    # print(labels)
