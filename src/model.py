import torch
import torch.nn as nn
import torch.nn.functional as F



class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, vocab_size)
        self.vocab_size = vocab_size


    def forward(self, x, y=None):
        logits = self.embedding(x)
        if y is None:
            loss = None
        else: 
            flat_logits = logits.view(-1,self.vocab_size)
            flat_y = y.view(-1)
            loss = F.cross_entropy(flat_logits, flat_y)

        return logits, loss

    @torch.no_grad()
    def generate(self, context, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(context)
            last = logits[:,-1,:]
            probs = F.softmax(last, dim=-1)
            next_char = torch.multinomial(probs,1)
            context = torch.cat((context, next_char), dim = 1)

        return context


class Transformer(nn.Module):

    def __init__(self, V, n_embd, window_size, head_size):
        super().__init__()
        self.window_size = window_size
        self.embedding = nn.Embedding(V, n_embd)
        self.position_embedding = nn.Embedding(window_size, n_embd)
        self.head = Head(n_embd, window_size, head_size)
        self.lm_head = nn.Linear(head_size, V)

    def forward(self, x, y=None):
        B, T = x.shape
        tok = self.embedding(x)
        pos = self.position_embedding(torch.arange(T))
        x = tok + pos
        x = self.head(x)
        logits = self.lm_head(x)
        if y is None:
            loss = None

        else:          
            flat_logits = logits.view(-1, logits.shape[2])
            flat_y = y.view(-1)
            loss = F.cross_entropy(flat_logits, flat_y) 
        
        return logits, loss

    @torch.no_grad()
    def generate(self, context, max_new_tokens):
        for _ in range(max_new_tokens):
            cropped = context[:, -self.window_size:]
            logits, _ = self(cropped)
            last = logits[:, -1, :]
            probs = F.softmax(last, dim=1)
            next_char = torch.multinomial(probs, 1)
            context = torch.cat((context, next_char), dim = 1)
        return context

        

class Head(nn.Module):

    def __init__(self, n_embd, window_size,head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias= False)
        self.register_buffer("tril", torch.tril(torch.ones(window_size,window_size)))


    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        scores = q @ k.transpose(-2,-1) / k.shape[-1] ** 0.5
        mask = self.tril[:T, :T] == 0
        scores_masked = scores.masked_fill(mask, float('-inf'))
        w = F.softmax(scores_masked, dim=-1)
        v = self.value(x)
        out = w @ v

        return out


if __name__ == "__main__":
    from data import vocabulary, get_batch
    model = BigramLanguageModel(len(vocabulary))
    x, y = get_batch(4,True)
    logits, loss = model(x, y)
    print(logits.shape, loss.item())

    from data import decoder
    ctx = torch.zeros((1,1), dtype=torch.long)
    out = model.generate(ctx,100)
    print(decoder(out[0].tolist()))

    m = Transformer(65, 32, 8, 16)
    x = torch.randint(0, 65, (4, 8))
    y = torch.randint(0, 65, (4, 8))
    logits, loss = m(x, y)
    print(logits.shape, loss.item())
    print(sum(p.numel() for p in m.parameters()))   # compare with the table: 4977
    out = m.generate(torch.zeros(1, 1, dtype=torch.long), 20)
    print(out.shape)