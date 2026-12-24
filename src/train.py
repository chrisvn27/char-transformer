import torch
from data import get_batch, vocabulary, encoder, decoder
from model import Transformer
import json

device = "cuda" if torch.cuda.is_available() else "cpu"

torch.manual_seed(42)

def train_model(model, optim, window_size, batch_size=64):
    model.train()
    optim.zero_grad()
    data_batch = get_batch(batch_size, window_size ,train=True)
    x_batch , y_batch = data_batch
    x_batch, y_batch = x_batch.to(device), y_batch.to(device)
    _, loss = model(x_batch,y_batch)
    loss.backward()
    optim.step()

    return loss.item()


@torch.no_grad()
def estimate_loss(model, window_size, batch_size=64, n_batches=100):
    model.eval()
    batches_train = []
    batches_val = []
    for _ in range(n_batches):
        x_batch_train, y_batch_train = get_batch(batch_size, window_size,train=True)
        x_batch_train, y_batch_train = x_batch_train.to(device), y_batch_train.to(device)
        _, loss_train = model(x_batch_train, y_batch_train)
        batches_train.append(loss_train.item())
        x_batch_val, y_batch_val = get_batch(batch_size, window_size,train=False)
        x_batch_val, y_batch_val = x_batch_val.to(device), y_batch_val.to(device)
        _, loss_val = model(x_batch_val, y_batch_val)
        batches_val.append(loss_val.item())

    loss_batch_train = torch.tensor(batches_train).mean().item()
    loss_batch_val = torch.tensor(batches_val).mean().item()

    model.train()

    return  loss_batch_train, loss_batch_val


if __name__ == "__main__":

    print(device)

    steps = 8000
    lr = 0.002
    window_size = 128
    n_embd = 256 
    head_n = 4
    layers = 4
    dropout = 0.2

    loss_train = []
    loss_val = []
    best_val = torch.inf
    evals_since_best = 0
    patience = 10

    steps_logged =[]
    best_step = 0    
    run_name = f"transformer_n{n_embd}_h{head_n}_L{layers}_p{dropout}_lr{lr}"

    model_transformer = Transformer(len(vocabulary), n_embd, window_size, head_n, layers, dropout).to(device)
    optim_transformer = torch.optim.AdamW(model_transformer.parameters(), lr= lr)

    n_params = sum(p.numel() for p in model_transformer.parameters())
    print(f"Parameters: {n_params:,}")

    init_train, init_val = estimate_loss(model_transformer, window_size)
    print(f"Initial (Transfomer): train loss = {init_train:.4f}, val loss = {init_val:.4f}")

    for s in range(steps):
        _ = train_model(model_transformer, optim_transformer, window_size, batch_size=64)

        if s % 100 == 0 :
            train_avg_loss, val_avg_loss = estimate_loss(model_transformer, window_size)
            if val_avg_loss < best_val:
                best_val = val_avg_loss
                torch.save(model_transformer.state_dict(), run_name + '.pth')
                evals_since_best = 0
                best_step = s
            else:
                evals_since_best += 1

            steps_logged.append(s)
            loss_train.append(train_avg_loss)
            loss_val.append(val_avg_loss)
            
            print(f"(Transfomer) Step {s}: train loss = {train_avg_loss:.4f}, val loss = {val_avg_loss:.4f}")
            
            if evals_since_best >= patience:
                break

    
    results = {
    "config": {"steps": steps, "lr": lr, "window_size": window_size, "n_embd": n_embd,
                "n_heads": head_n, "layers": layers, "dropout": dropout},
    "steps": steps_logged,
    "train": loss_train,
    "val": loss_val,
    "best_val": best_val,
    "best_step": best_step,
    }
    with open( run_name + ".json", "w") as f:
        json.dump(results, f)

    state_dict = torch.load(run_name + '.pth', weights_only= True)
    model_transformer.load_state_dict(state_dict)

    context = "To be, or not to be, that is the question:"
    ctx_enc = encoder(context)
    ctx_enc = torch.tensor(ctx_enc, dtype=torch.int64).unsqueeze(0)
    ctx_enc = ctx_enc.to(device)

    model_transformer.eval()
    pred = model_transformer.generate(ctx_enc,120)
    print(decoder(pred[0].tolist()))

