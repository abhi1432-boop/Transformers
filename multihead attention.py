import math 
import torch
import torch.nn.functional as F

x = torch.randn(10, 32)

h = 4 #4 heads of size 8, meaning 8 embeddings

#below is the weight matrices we multiply our inputs by so we can get our query, key, and value vectors

W_Q = [torch.randn(32,8) for _ in range(h)] # so 4 random W_Q weight of matrices of size (32,8)
W_K = [torch.randn(32,8) for _ in range(h)] 
W_V = [torch.randn(32,8) for _ in range(h)] 

#ok now onto calculating K, Q, and V
outputs = []

for i in range(h): #so for every iteration of h we compute Q, K, and V and we add it to output right
    Q = x @ W_Q[i]
    K = x @ W_K[i]
    V = x @ W_V[i]

    scores = Q @ K.T #same old comparing every words query vector against every words Key vector for similarity
    scores = scores/math.sqrt(8)#scale by Ks embedding dimension
    total = F.softmax(scores, dim=-1)
    head_output = total @ V
    outputs.append(head_output)
#now we concatenate across all 4 across the embedding dimension

output = torch.cat(outputs, dim=-1)

print(output.shape)
    