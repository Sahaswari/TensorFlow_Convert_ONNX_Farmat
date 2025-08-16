import torch
import torch.nn as nn
import torch.nn.functional as F
import onnxruntime as ort
import numpy as np

class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.fc1 = nn.Linear(28*28,128) #Input layer
        self.fc2 = nn.Linear(128,64) #Hidden layer
        self.fc3 = nn.Linear(64,10) #Output layer

    def forward(self, x):
        x = x.view(-1, 28*28)  # Flatten the input
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return F.log_softmax(x, dim=1)
    
model = SimpleModel()
model.eval()

dummy_input = torch.randn(1, 1, 28, 28)  # Example input
torch.onnx.export(model, dummy_input, "simple_model.onnx", input_names=["input"], output_names=["output"],
                  dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
                  opset_version=11, export_params=True)
print("ONNX model exported successfully.")


# Load the ONNX model
ort_session = ort.InferenceSession("simple_model.onnx")

# Prepare input data
input_data = np.random.randn(1, 1, 28, 28).astype(np.float32)

# Run inference
outputs = ort_session.run(
    None, {"input": input_data}
)

print("Predicted output:", outputs[0])