import torch.nn as nn





cnn = nn.Sequential(
    nn.Conv2d(1,8,3),
    nn.ReLU(),
    nn.Conv2d(8,16,3),
    nn.ReLU(),
    nn.Flatten(),
    nn.Linear(9216,16),
    nn.ReLU(),
    nn.Linear(16,16),
    nn.ReLU(),
    nn.Linear(16,10)
)


