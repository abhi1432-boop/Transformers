
import torch
import math
import torch.nn.functional as F

#so lets take our input first which is just x

x = torch.randn(6,16) #also here there are 6 words/tokens and each word has 16 embeddings

#now we need our weight matrices that will be tweaked in training obviously and but for now

W_Q = torch.randn(16, 5)
W_K = torch.randn(16, 5)
W_V = torch.randn(16, 5)

#now that we have these lets compute our query, key, and value vectors for every single word

Q = x @ W_Q #just our dot product we are multiplying the weights by the input 
K = x @ W_K 
V = x @ W_V

scores = Q @ K.T # must transpose for matrix multiplication and now for every single Query vector we have a key vector in relation to it
#print(scores.shape)

#scale down now
scores = scores/math.sqrt(5) #scale down by square root of however many vector embeddings are in K which is [6,16].product [16,5]
#giving you [6,5]

# now we softmax to make it a probability out of 1
total = F.softmax(scores, dim=-1)

#print(total[1].sum()) # to check if the rows sum up to 1 

output = total @ V

print(output.shape)

