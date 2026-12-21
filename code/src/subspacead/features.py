import torch
from torchvision import transforms
import numpy as np


class PatchStatistics:
    """Handcrafted RGB and gradient statistics on a 14-pixel patch grid."""

    def __init__(self, device="cpu", size=448, weights=None):
        if size % 14:
            raise ValueError("size must be divisible by 14")
        self.size = size

    def __call__(self, image):
        rgb = np.asarray(image.convert("RGB").resize((self.size, self.size)), dtype=np.float32) / 255
        gray = rgb.mean(axis=2)
        dy, dx = np.gradient(gray)
        channels = np.concatenate([rgb, np.abs(dx)[..., None], np.abs(dy)[..., None]], axis=2)
        n = self.size // 14
        patches = channels.reshape(n, 14, n, 14, 5).transpose(0, 2, 1, 3, 4)
        return np.concatenate([patches.mean(axis=(2, 3)), patches.std(axis=(2, 3))], axis=-1).reshape(n*n, 10)


class DinoFeatures:
    def __init__(self, device="cpu", size=448, weights=None):
        if size % 14:
            raise ValueError("size must be divisible by 14")
        self.device = device
        self.size = size
        options = {"pretrained": False} if weights else {}
        self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14",
                                    trust_repo=True, **options)
        if weights:
            self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.model = self.model.eval().to(device)
        self.transform = transforms.Compose([
            transforms.Resize((size, size)), transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        ])

    @torch.inference_mode()
    def __call__(self, image):
        x = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        tokens = self.model.forward_features(x)["x_norm_patchtokens"]
        return tokens[0].cpu().numpy()
