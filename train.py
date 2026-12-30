

from dataclasses import asdict, dataclass
import torch.nn as nn 
import torch
from torch.optim.lr_scheduler import StepLR
    

from model import cnn
from data import train_dataset_split, test_dataset
import json
import argparse


@dataclass
class Config:
    name: str = "baseline"
    lr: float = 0.01
    momentum: float = 0.9
    epochs: int = 5
    step_size: int = 2
    gamma: float= 0.5
    batch_size: int = 5
    seed: int = 0

def parse() -> Config:
    p = argparse.ArgumentParser()
    for k, v in asdict(Config()).items():         
        p.add_argument(f"--{k}", type=type(v), default=v)
    return Config(**vars(p.parse_args()))

def main():

    cfg = parse()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(cnn.parameters(),lr=cfg.lr,momentum=cfg.momentum) # momentum = inertia, remember last gradiant 

    scheduler = StepLR(optimizer,step_size=cfg.step_size,gamma=cfg.gamma)

    dataloader = torch.utils.data.DataLoader(
        dataset=train_dataset_split,
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=torch.manual_seed(cfg.seed),

    )
    history = {
        'step_loss': [],
        'epoch_loss': []
    }
    
    for epoch in range(cfg.epochs):
        cnn.train()
        total = 0
        
        print(f'Epoch: {epoch}\n')
        for batch_idx ,(image,label) in enumerate(dataloader):
            optimizer.zero_grad()
            output = cnn(image)
            loss = loss_fn(output,label)
            loss.backward()
            optimizer.step()
            history['step_loss'].append(loss.item()) # loss.item() mean of the loss in the whole batch
            total += loss.item() * len(image) # compute the total loss of the batch
            if batch_idx % 500 == 0: # print each 500 batches

                print(f"Batch idx: {batch_idx}, loss: {loss.item()}")
                
        history['epoch_loss'].append(total/ len(train_dataset_split))
        scheduler.step()
        

    return history






if __name__ == "__main__":
    from pathlib import Path

    cfg = parse()
    print(cfg)
    out = Path(__file__).parent /  "checkpoints"
    out.mkdir(exist_ok=True)

    history = main()
    torch.save(cnn.state_dict(), out/ f"{cfg.name}.pt")

    training_metadata = {
        'config': {
            'seed': cfg.seed,
            'epoch': cfg.epochs,
            'optimizer' : {
                "lr": cfg.lr,
                "momentum": cfg.momentum,
            },
            'scheduler': {
                "step_size":cfg.step_size,
                "gamma": cfg.gamma,
            },
            'batch_size':cfg.batch_size
        },
        'history':history

    }
    (out / f'{cfg.name}.json').write_text(json.dumps(training_metadata, indent=2))

