import math 
import torch
import torch.nn.functional as F

#ok first we want to create a 10 token array with 32 embeddings so (10, 32)
# and x is our input 
x = torch.randn(10, 32)

#ok now we want to initialize our weight matrices that we multiply by our inputs to in the next step get out Query, Value, and Key vectors

W_Q = torch.randn(32, 8) #make sure you dont get a shape error
W_K = torch.randn(32, 8)
W_V = torch.randn(32, 8)

#now we make our query, value, and key vectors using dot product which is just @ with pytorch

Q = x @ W_Q
K = x @ W_K
V = x @ W_V

#now that we have all the pieces we want to compute the attention layer which is multiplying every words query vector against every words key vector

scores = Q @ K.T #transpose because the matrices wont dot product unless insides are same and we are doing dot product to find similarity where query vector and key vector to compute attention

#now we scale down by the number of embeddings scores has so lets just see
scores = scores/math.sqrt(8) # scores has 8 embeddings

#now we can softmax and the probabilities will be better distributed

total = F.softmax(scores, dim=-1)

#sum of rows should be 1

print(total[0].sum()) # checks out

#now we calculate the output
output = total @ V# we do this because we are multiplying content by the attention weights 

print(output)