import torch

def confusion_matrix(model, loader): 
    cm = torch.zeros(10,10, dtype=torch.int)
    model.eval()
    with torch.no_grad():
        for x,y in loader:
            for t, p in zip(y, model(x).argmax(1)):
                cm[t,p] +=1

    return cm
