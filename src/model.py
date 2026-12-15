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

    def __init__(self, V, n_embd, window_size, n_heads, layers, dropout=0.0):
        super().__init__()
        self.window_size = window_size
        self.embedding = nn.Embedding(V, n_embd)
        self.position_embedding = nn.Embedding(window_size, n_embd)
        self.block = nn.Sequential(*[Block(n_embd, window_size, n_heads, dropout) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, V)

    def forward(self, x, y=None):
        B, T = x.shape
        tok = self.embedding(x)
        pos = self.position_embedding(torch.arange(T).to(x.device))
        x = tok + pos
        x = self.block(x)
        x = self.ln_f(x)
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

    def __init__(self, n_embd, window_size,head_size, dropout):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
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
        w = self.dropout(w)
        v = self.value(x)
        out = w @ v

        return out


class Multihead(nn.Module):

    def __init__(self, n_embd, window_size, n_heads, dropout):
        super().__init__()
        assert n_embd % n_heads == 0, f"n_embd ({n_embd}) must be divisible by n_heads ({n_heads})" 
        self.dropout = nn.Dropout(p = dropout)
        self.head_size = n_embd // n_heads 
        self.heads = nn.ModuleList([Head(n_embd, window_size, self.head_size, dropout) for _ in range(n_heads)])
        self.projection = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        ycat = []
        for head in self.heads:
            ycat.append(head(x))    
        ycat = torch.cat(ycat, dim= 2)
        projection = self.projection(ycat)
        return self.dropout(projection)
    
class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.network = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd)
        )

    def forward(self, x):
        x = self.network(x)
        return self.dropout(x)

class Block(nn.Module):
    def __init__(self,n_embd, window_size, n_heads, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = Multihead(n_embd, window_size, n_heads, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffn = FeedForward(n_embd, dropout)

    def forward(self,x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x

if __name__ == "__main__":
    from data import vocabulary, get_batch
    model = BigramLanguageModel(len(vocabulary))
    x, y = get_batch(batch_size=4, train= True)
    logits, loss = model(x, y)
    print(logits.shape, loss.item())

    from data import decoder
    ctx = torch.zeros((1,1), dtype=torch.long)
    out = model.generate(ctx,100)
    print(decoder(out[0].tolist()))

    model = Transformer(65, 32, 128, 4, 3, dropout=0.5)
    x = torch.randint(0, 65, (4, 8))
    y = torch.randint(0, 65, (4, 8))
    logits, loss = model(x, y)
    logits, loss = model(x, y)
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is None:
            print("no grad:", name)
    print(logits.shape, loss.item())                # (4, 8, 65), loss near 4.2
    print(sum(p.numel() for p in model.parameters()))   
    out = model.generate(torch.zeros(1, 1, dtype=torch.long), 200)
    print(out.shape)                                # (1, 201): longer than the window

    model = Transformer(65, 32, 128, 4, 3, dropout=0.5)
    model.eval()
    a = model(x)[0]
    b = model(x)[0]
    print(torch.equal(a,b))
    model.train()
    a = model(x)[0]
    b = model(x)[0]
    print(torch.equal(a,b))