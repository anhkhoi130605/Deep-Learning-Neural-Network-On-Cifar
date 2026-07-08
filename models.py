import torch
import torch.nn as nn
class SimpleNeuralNetWork(nn.Module):
    def __init__(self,num_classes = 10) -> None:
        super().__init__()
        self.flatten = nn.Flatten()

        self.fc1 = nn.Sequential(
            nn.Linear(in_features=3 * 32 * 32, out_features=256),
            nn.ReLU(),
            nn.Linear(in_features=256, out_features=512),
            nn.ReLU(),
            nn.Linear(in_features=512, out_features=1024),
            nn.ReLU(),
            nn.Linear(in_features=1024, out_features=512),
            nn.ReLU(),
            nn.Linear(in_features=512, out_features=num_classes),
            nn.ReLU()  # activation function
        )

    def forward(self, x):
        x = self.flatten(x)
        x=self.fc1(x)
        return x
if __name__ == '__main__':
    model = SimpleNeuralNetWork()
    input_data = torch.randn(8, 3, 32, 32)
    # if torch.cuda.is_available():
    #     model = model.cuda()
    #     input_data = input_data.cuda()
    while True:
      result = model(input_data)
