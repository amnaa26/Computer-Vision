"""
One-time helper: build ImageNet-pretrained ResNet-18 weights for torchvision from the
ONNX model zoo file (resnet18-v1-7.onnx, github.com/onnx/models).

Why: the usual torchvision weight download (download.pytorch.org) wasn't reachable from my
environment. ONNX files are plain protobuf (no pickle), so reading the weights is safe.

usage:  python convert_onnx_backbone.py path/to/resnet18-v1-7.onnx
output: weights/resnet18_imagenet_from_onnx.pth  (normal torch state_dict)
"""
import sys
import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
import torch
import torchvision

onnx_path = sys.argv[1] if len(sys.argv) > 1 else 'resnet18-v1-7.onnx'
model = onnx.load(onnx_path)
inits = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}

# conv / bn parameters in the order they appear in the graph
onnx_convs, onnx_bns, fc = [], [], None
for node in model.graph.node:
    if node.op_type == 'Conv':
        onnx_convs.append(inits[node.input[1]])
    elif node.op_type == 'BatchNormalization':
        onnx_bns.append([inits[n] for n in node.input[1:5]])      # gamma, beta, mean, var
    elif node.op_type == 'Gemm':
        fc = (inits[node.input[1]], inits[node.input[2]])

net = torchvision.models.resnet18(weights=None)
t_convs = [m for m in net.modules() if isinstance(m, torch.nn.Conv2d)]
t_bns = [m for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)]
assert len(t_convs) == len(onnx_convs) == 20 and len(t_bns) == len(onnx_bns) == 20

# the downsample conv sits at a different position in the two graphs, so match by shape
# within each block: take the first unused ONNX conv with the same shape
used = set()
order = []
for tc in t_convs:
    for j, w in enumerate(onnx_convs):
        if j not in used and w.shape == tuple(tc.weight.shape):
            used.add(j); order.append(j); break
    else:
        raise RuntimeError(f'no match for conv {tuple(tc.weight.shape)}')

with torch.no_grad():
    for tc, tb, j in zip(t_convs, t_bns, order):
        tc.weight.copy_(torch.from_numpy(onnx_convs[j]))
        g, b, mu, var = onnx_bns[j]                  # BN j follows conv j in the ONNX graph
        tb.weight.copy_(torch.from_numpy(g)); tb.bias.copy_(torch.from_numpy(b))
        tb.running_mean.copy_(torch.from_numpy(mu)); tb.running_var.copy_(torch.from_numpy(var))
        tb.eps = 1e-5
    W, B = fc
    net.fc.weight.copy_(torch.from_numpy(W)); net.fc.bias.copy_(torch.from_numpy(B))

# check: same input -> same logits as onnxruntime
net.eval()
x = np.random.default_rng(0).normal(size=(2, 3, 224, 224)).astype(np.float32)
ref = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider']).run(None, {model.graph.input[0].name: x})[0]
with torch.no_grad():
    out = net(torch.from_numpy(x)).numpy()
print('max |torch - onnx| logits difference:', np.abs(out - ref).max())
print('same top-1 class:', (out.argmax(1) == ref.argmax(1)).all())
assert np.abs(out - ref).max() < 1e-2, 'conversion mismatch'

torch.save(net.state_dict(), 'weights/resnet18_imagenet_from_onnx.pth')
print('saved weights/resnet18_imagenet_from_onnx.pth')
