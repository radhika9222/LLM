# import torch
# import torch.nn as nn
# from torch.nn import functional as F
# torch.manual_seed(1337)
# B,T,C= 4,8,32
# x=torch.randn(B,T,C)
# head_size=16
# key=nn.Linear(C, head_size,bias=False)
# query=nn.Linear(C, head_size, bias=False)
# k=key(x)
# q=query(x)
# wei=q@k.transpose(-2,-1)
# tril=torch.tril(torch.ones(T,T))
# #wei=torch.zeros((T,T))
# wei=wei.masked_fill(tril==0, float('-inf'))
# wei=F.softmax(wei,dim=1)
# out=wei@x
# print(out)

out='helloworld'
with open("llm_from_scratch/generated_text.txt", 'w' , encoding="utf-8") as f:
    f.write(out)