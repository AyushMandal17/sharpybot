from model import NNUE
from dataset import ChessDataset
from torch.utils.data import DataLoader, random_split
import argparse
import torch
import torch.nn as nn
import os

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    parser = argparse.ArgumentParser(description="Supervised training against White-perspective evaluation labels.")
    parser.add_argument("--csv", default="lichess-evals.csv")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    dataset = ChessDataset(args.csv)
    if len(dataset) < 2:
        parser.error("at least two labeled positions are required")
    held_out = max(1, len(dataset) // 10)
    train, validation = random_split(dataset, [len(dataset) - held_out, held_out],
                                     generator=torch.Generator().manual_seed(17))
    dataloader = DataLoader(train, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(validation, batch_size=args.batch_size)

    model = NNUE().to(device)

    if os.path.exists("model.pt"):
        model.load_state_dict(torch.load("model.pt", weights_only=True))
        print("Resumed from checkpoint")
    else:
        print("Saved Weights not found, creating new model.pt")

    loss = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.00005)


    num_epoch = args.epochs
    
    for epoch in range(num_epoch):
        totalLoss = 0.0
        for b_idx, (features, score) in enumerate(dataloader):
            features = features.to(device)
            score = score.to(device)

            #forward pass
            score_pred = model(features)

            #loss 
            l = loss(score_pred, score)

            #zero gradiants
            optimizer.zero_grad()

            # gradiants
            l.backward()

            #update weights
            optimizer.step()
            
            totalLoss += l.item()
            
            if b_idx % 10 == 0:
                print(f"epoch {epoch+1} | batch {b_idx}/{len(dataloader)} | loss: {l.item():.4f}")
                
        print(f"epoch {epoch+1} | loss: {totalLoss / len(dataloader):.5f}")
        with torch.no_grad():
            val_loss = sum(loss(model(x.to(device)), y.to(device)).item() * len(y)
                           for x, y in val_loader) / len(validation)
        print(f"validation MSE: {val_loss:.5f}")
        torch.save(model.state_dict(), "model.pt")
   
