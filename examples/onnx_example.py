import torch

class Dummy(torch.nn.Module):
    def __init__(self, n_in,n_out):
        super().__init__()
        self.linear = torch.nn.Linear(n_in,n_out)

    def forward(self,x):
        return self.linear(x)
    
n_in = 168
n_out = 68
n_batch = 1

model = Dummy(n_in, n_out)
dummy_input = torch.randn(n_batch, n_in) 

model.eval()
torch.onnx.export(model, 
                  dummy_input, 
                  "dummy_model.onnx", 
                  export_params=True,
                  input_names=['input'], 
                  output_names=['output'],
                  report=True
                  )