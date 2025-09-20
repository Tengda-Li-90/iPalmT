import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

class _BaseWrapper(object):
    def __init__(self, model):
        super(_BaseWrapper, self).__init__()
        self.device = next(model.parameters()).device
        self.model = model
        self.handlers = []

    def _encode_one_hot(self, ids):
        one_hot = torch.zeros_like(self.logits).to(self.device)
        one_hot.scatter_(1, ids, 1.0)
        return one_hot

    def forward(self, image):
        self.image_shape = image.shape[2:]
        self.logits = self.model(image)
        self.probs = F.relu(self.logits)
        return self.probs.sort(dim=1, descending=True)

    def backward(self, ids):
        one_hot = self._encode_one_hot(ids)
        self.model.zero_grad()
        self.logits.backward(gradient=one_hot, retain_graph=True)

    def generate(self):
        raise NotImplementedError

    def remove_hook(self):
        for handle in self.handlers:
            handle.remove()

class BackPropagation(_BaseWrapper):
    def forward(self, image):
        self.image = image.requires_grad_()
        return super(BackPropagation, self).forward(self.image)

    def generate(self):
        grad = self.image.grad.clone()
        self.image.grad.zero_()
        return grad

class GuidedBackPropagation(BackPropagation):
    def __init__(self, model):
        super(GuidedBackPropagation, self).__init__(model)
        def backward_hook(module, grad_in, grad_out):
            if isinstance(module, nn.ReLU):
                return (F.relu(grad_in[0]),)
        # Modified: 针对所有 Conv2d 层和 ReLU 注册 hook
        for name, module in self.model.named_modules():
            if isinstance(module, nn.ReLU) or isinstance(module, nn.Conv2d):
                self.handlers.append(module.register_backward_hook(backward_hook))

class GradCAM(_BaseWrapper):
    def __init__(self, model, candidate_layers=None):
        super(GradCAM, self).__init__(model)
        self.fmap_pool = {}
        self.grad_pool = {}
        self.candidate_layers = candidate_layers

        def save_fmaps(key):
            def forward_hook(module, inp, out):
                self.fmap_pool[key] = out.detach()
            return forward_hook

        def save_grads(key):
            def backward_hook(module, grad_in, grad_out):
                self.grad_pool[key] = grad_out[0].detach()
            return backward_hook

        # Modified: 针对所有 Conv2d 层注册 hook
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Conv2d) and (self.candidate_layers is None or name in self.candidate_layers):
                self.handlers.append(module.register_forward_hook(save_fmaps(name)))
                self.handlers.append(module.register_backward_hook(save_grads(name)))

    def _find(self, pool, target_layer):
        if target_layer in pool:
            return pool[target_layer]
        raise ValueError(f"Invalid layer name: {target_layer}")

    def generate(self, target_layer):
        fmaps = self._find(self.fmap_pool, target_layer)
        grads = self._find(self.grad_pool, target_layer)
        weights = F.adaptive_avg_pool2d(grads, 1)
        gcam = (fmaps * weights).sum(dim=1, keepdim=True)
        gcam = F.relu(gcam)
        gcam = F.interpolate(gcam, self.image_shape, mode="bilinear", align_corners=False)
        B, C, H, W = gcam.shape
        gcam = gcam.view(B, -1)
        gcam -= gcam.min(dim=1, keepdim=True)[0]
        gcam /= gcam.max(dim=1, keepdim=True)[0]
        return gcam.view(B, C, H, W)

def save_gradient(filename, gradient, seq_len):
    grad = gradient[:,:seq_len, :].cpu().numpy().transpose(1,2,0)
    grad /= np.abs(grad).max()
    grad = grad[:,:,0]
    plt.figure(figsize=(2,20))
    plt.imshow(grad, cmap='RdBu_r', vmin=-1, vmax=1)
    plt.tight_layout()
    plt.yticks([i*10 for i in range(seq_len//10+1)])
    plt.savefig(filename)
    plt.close()

def save_gradcam(filename, gcam, seq_len):
    mask = gcam[0,0,:seq_len].cpu().numpy()
    mask -= mask.min(); mask /= mask.max()
    plt.figure(figsize=(2,20))
    plt.imshow(mask, cmap='Greys')
    plt.tight_layout()
    plt.yticks([i*10 for i in range(seq_len//10+1)])
    plt.savefig(filename)
    plt.close()
