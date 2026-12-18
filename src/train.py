import torch
from data import get_batch, vocabulary, encoder, decoder
from model import BigramLanguageModel, Transformer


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

    model_bigram = BigramLanguageModel(len(vocabulary)).to(device)
    optim = torch.optim.AdamW(model_bigram.parameters(), lr=lr)

    loss_train = []
    loss_val = []
    best_val = torch.inf
    evals_since_best = 0
    patience = 10


    init_train , init_val = estimate_loss(model_bigram, window_size)
    print(f"Initial (Bigram): train loss = {init_train:.4f}, val loss = {init_val:.4f}")

    # for s in range(steps):
    #     _ = train_model(model_bigram, optim, window_size, batch_size=64)

    #     if s % 100 == 0:
    #         train_avg_loss, val_avg_loss = estimate_loss(model_bigram, window_size)
    #         loss_train.append(train_avg_loss)
    #         loss_val.append(val_avg_loss)

    #         print(f"(Bigram) Step {s}: train loss = {train_avg_loss:.4f}, val loss = {val_avg_loss:.4f}")

    # torch.save(model_bigram.state_dict(), 'bigram_128windowsize.pth')

    state_dict = torch.load('bigram_128windowsize.pth', weights_only=True)
    model_bigram.load_state_dict(state_dict)

    context = "To be, or not to be, that is the question:"
    ctx_enc = encoder(context)
    ctx_enc = torch.tensor(ctx_enc, dtype=torch.int64).unsqueeze(0)
    ctx_enc = ctx_enc.to(device)
    pred = model_bigram.generate(ctx_enc,120)
    print(decoder(pred[0].tolist()))

    model_transformer = Transformer(len(vocabulary), n_embd, window_size, head_n, layers, dropout).to(device)
    optim_transformer = torch.optim.AdamW(model_transformer.parameters(), lr= lr)

    loss_train = []
    loss_val = []

    init_train, init_val = estimate_loss(model_transformer, window_size)
    print(f"Initial (Transfomer): train loss = {init_train:.4f}, val loss = {init_val:.4f}")

    for s in range(steps):
        _ = train_model(model_transformer, optim_transformer, window_size, batch_size=64)

        if s % 100 == 0 :
            train_avg_loss, val_avg_loss = estimate_loss(model_transformer, window_size)
            if val_avg_loss < best_val:
                best_val = val_avg_loss
                torch.save(model_transformer.state_dict(), 'transformer_lr0p002_256embdsize_dropout0p2_4lyrs.pth')
                evals_since_best = 0
            else:
                evals_since_best += 1

            loss_train.append(train_avg_loss)
            loss_val.append(val_avg_loss)
            
            print(f"(Transfomer) Step {s}: train loss = {train_avg_loss:.4f}, val loss = {val_avg_loss:.4f}")
            
            if evals_since_best >= patience:
                break


    state_dict = torch.load('transformer_lr0p002_256embdsize_dropout0p2_4lyrs.pth', weights_only= True)
    model_transformer.load_state_dict(state_dict)

    model_transformer.eval()
    pred = model_transformer.generate(ctx_enc,120)
    print(decoder(pred[0].tolist()))

