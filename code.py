#opening the file containg our corpus 

with open("llm_from_scratch/input.txt", 'r' , encoding="utf-8") as f:
    text = f.read()

#simple tokenising with indexes obtained from sorting the individual characters in the corpus
print(len(text))
chars= sorted(list(set(text)))
vocab_size=len(chars)
print(''.join(chars))
print(vocab_size)

#encoder and decoder functions to get the index value of each character  
def encoder(str):
    str_to_int = {char:i for i, char in enumerate(chars)}
    enc_num = [str_to_int[c] for c in str]
    return enc_num

def decoder(num):
    int_to_str = {i:char for i, char in enumerate(chars)}
    dec_str = ''.join(int_to_str[j] for j in num) 
    return dec_str

#using torch libraries to deal with data

import torch    
data= torch.tensor(encoder(text), dtype=torch.long)

#splitting data into train and test data
n= int(0.9*len(data))
train_data=data[:n]
test_data=data[n:]

#initialixong the hyper parameters
torch.manual_seed(1337)
batch_size = 32
block_size = 8
max_iters=3000
eval_interval=300
learning_rate=1e-2
device="cuda" if torch.cuda.is_available() else 'cpu'
eval_iters=200
n_embed=32


# splitting the training data into batches to be used as context(inputs) and targets(outputs) during training

def get_batch(split):
    data=train_data if split=="train" else test_data
    ix=torch.randint(len(data) - block_size ,(batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x, y 

# #below code helpd visualise the context and taarget pairs

# xb, yb = get_batch("train")
# for b in range(batch_size):
#     for t in range(block_size):
#         input_context = xb[b, :t+1]
#         target= yb[b,t]
#         print(f"for the context {input_context.tolist()} the target is {target}") 

@torch.no_grad()

# creatting a function that estmates loss taking the mean of losses over evaluated iterationns
def estimate_loss():
    out={}
    model.eval()
    for split in ['train', 'val']:
        losses=torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y =get_batch(split)
            logits, loss = model(X,Y)
            losses[k]=loss.item()
        out[split]=losses.mean()
    model.train()
    return out   


import torch.nn as nn
from torch.nn import functional as F
torch.manual_seed(1337)

#using an inbuilt bigram language model to predict and train the model

class BigramLanguageModel (nn.Module):
    def __init__(self ):
        super().__init__()
        #initiating a random embedding table that looks up relation of each token to other tokens
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    # A funtion that returns all the logits(relation of a token to all the other tokens) and loss 
    def forward(self, idx, targets=None):
        logits=self.token_embedding_table(idx)

        if targets is None:
            loss = None
        else: 
            B,T,C = logits.shape
            logits=logits.view(B*T,C)
            targets=targets.view(B*T)
            loss= F.cross_entropy(logits, targets)
        return logits, loss
        
    # A forward pass function that generatesd next set of tokens without context
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, loss = self(idx)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next=torch.multinomial(probs, num_samples=1)
            idx=torch.cat((idx, idx_next), dim=1)
        return idx

#initiating the model for our batch and calculating the loss  
model=BigramLanguageModel()
m=model.to(device)


#using an inbuilt optimizer function to optimize(trian) to get better embeddings
optimizer=torch.optim.AdamW(m.parameters(), lr=learning_rate)

#training loop for the model 
for iter in range(max_iters):
    if iter%eval_interval==0:
        losses=estimate_loss()
        print(f" for {iter} iterations: train loss is {losses['train']:.4f}, test data loss {losses['val']:.4f} ")
    xb,yb=get_batch("train")
    logits, loss = model(xb,yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()



print(decoder(m.generate(idx= torch.zeros((1,1), dtype=torch.long, device=device), max_new_tokens=500)[0].tolist()))

