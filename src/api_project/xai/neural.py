from abc import ABC, abstractmethod
from typing import Union

from captum.attr import (
    IntegratedGradients as CaptumIntegratedGradients,
    Occlusion as CaptumOcclusion,
)
import numpy as np
import torch
import torch.nn as nn

from pytorch_grad_cam import (
    GradCAM as PytorchGradCAM,
    GradCAMPlusPlus,
    HiResCAM,
    XGradCAM,
)
from pytorch_grad_cam.base_cam import BaseCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


CAM_METHODS: dict[str, type[BaseCAM]] = {
    "gradcam": PytorchGradCAM,
    "gradcam++": GradCAMPlusPlus,
    "xgradcam": XGradCAM,
    "hirescam": HiResCAM,
}
CAPTUM_METHODS: dict[str, type[CaptumIntegratedGradients] | type[CaptumOcclusion]] = {
    "integrated_gradients": CaptumIntegratedGradients,
    "occlusion": CaptumOcclusion,
}


class XAIMethod(ABC):
    def __init__(self, model: nn.Module):
        self.model = model

    def _get_target_class(
        self,
        spectrogram: torch.Tensor,
        target_class: int | None,
    ) -> int:
        # If no target class is given, explain the predicted class
        if target_class is None:
            with torch.no_grad():
                output = self.model(spectrogram)
                target_class = int(output.argmax(dim=1).item())
        return target_class

    @staticmethod
    def _positive_importance(heatmap: np.ndarray) -> np.ndarray:
        heatmap = np.maximum(heatmap, 0)
        return heatmap / (heatmap.max() + 1e-8)

    @abstractmethod
    def generate(
        self,
        spectrogram: torch.Tensor,
        target_class: int | None = None,
    ) -> tuple[np.ndarray, int]:
        pass

    def close(self) -> None:
        pass


class GradCAM(XAIMethod):
    def __init__(self, model: nn.Module, method: str = "gradcam"):
        super().__init__(model)
        self.cam = CAM_METHODS[method](
            model=self.model,
            target_layers=[self._get_target_layer()],
        )

    def _get_target_layer(self) -> nn.Module:
        return [
            layer for layer in self.model.modules()
            if isinstance(layer, nn.Conv2d)
        ][-1]  # Get the last convolutional layer

    def generate(
        self,
        spectrogram: torch.Tensor,
        target_class: int | None = None,
    ) -> tuple[np.ndarray, int]:
        self.model.eval()
        target_class = self._get_target_class(
            spectrogram,
            target_class,
        )

        # Generate the Grad-CAM heatmap
        with torch.enable_grad():
            heatmap = self.cam(
                input_tensor=spectrogram,
                targets=[ClassifierOutputTarget(target_class)],
            )[0]

        return heatmap, target_class

    def close(self):
        self.cam.activations_and_grads.release()


class CaptumExplainer(XAIMethod):
    def __init__(
        self,
        model: nn.Module,
        method: str = "integrated_gradients",
    ):
        super().__init__(model)
        self.method = method
        self.explainer = CAPTUM_METHODS[method](self.model)

    def generate(
        self,
        spectrogram: torch.Tensor,
        target_class: int | None = None,
    ) -> tuple[np.ndarray, int]:
        self.model.eval()
        target_class = self._get_target_class(
            spectrogram,
            target_class,
        )

        kwargs = {}
        if self.method == "occlusion":
            kwargs = {
                "sliding_window_shapes": (1, 8, 16),
                "strides": (1, 8, 16),
            }

        with torch.enable_grad():
            attributions = self.explainer.attribute(
                spectrogram,
                baselines=0,        # Training mean in the normalized spectrograms
                target=target_class,
                **kwargs,
            )

        heatmap = attributions[0, 0].detach().cpu().numpy()
        return heatmap, target_class
