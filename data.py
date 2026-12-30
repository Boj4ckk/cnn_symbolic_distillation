import torch
import torchvision
from torchvision.transforms.functional import to_pil_image


mnist_dataset_path = 'cnn_distilation/Cnn_distilation_experiment/MNIST/raw'



full_train_dataset = torchvision.datasets.MNIST(
    root=mnist_dataset_path,
    download=True,
    train=True,
    transform=torchvision.transforms.ToTensor()
)
train_dataset_split,eval_dataset_split = torch.utils.data.random_split(
    dataset=full_train_dataset,
    lengths=[55000,5000],
    generator=torch.manual_seed(0)
)


test_dataset = torchvision.datasets.MNIST(
    root=mnist_dataset_path,
    download=True,
    train=False,
    transform=torchvision.transforms.ToTensor()
)

