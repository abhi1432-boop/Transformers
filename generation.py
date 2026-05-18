import torch
import math
import torch.nn.functional as F

d_model = 8 #embedding dimension
vocab_size = 10 #only 10 tokens possible

#these are the randomly initialized weights

W_Q = torch.randn(d_model, d_model)
W_K = torch.randn(d_model, d_model)
W_V = torch.randn(d_model, d_model)

embedding = torch.randn(vocab_size, d_model)
print("embedding table shape:", embedding.shape)
print("this means:", vocab_size, "possible tokens, each with", d_model, "numbers")
print(embedding[3])
