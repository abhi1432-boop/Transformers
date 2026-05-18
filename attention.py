import torch
import math
import torch.nn.functional as F
#print(torch.__version__)


x = torch.randn(6,16) # this is our input word which is 6 tokens right and each word is represented by 16 numbers(embedding dimension)
#print("Shape of x:", x.shape)
#print("x looks like:\n", x)
W_Q = torch.randn(16,16) #these 3 are the weight matrices, what you multiply by the input to get your, query vector, key vector, and value vector
W_K = torch.randn(16,16)
W_V = torch.randn(16,16)

#print("W_Q_ Shape:", W_Q.shape)
Q = x @ W_Q #these are your query, key, and value vectors which are made from multiplying your input times your weight matrices
K = x @ W_K
V = x @ W_V

#print(Q.shape)

scores = Q @ K.T

#print("scores shape:", scores.shape)

scores = scores/math.sqrt(16) # scale down because softmax ignores everything when values of score are high

#print("scores after scaling:\n:", scores)

weights = F.softmax(scores, dim =-1) # makes it a probability with softmax function where rows add up to 1 in probability
#print("weights shape:", weights.shape)

#print("first row sums to:", weights[2].sum())

output = weights @ V

print(output.shape)
