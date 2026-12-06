import torch
import torch.nn as nn

class CNN(nn.Module):
    """Compact CNN for 3xHxW cropped traffic signs suited for auto_LiRPA / α,β-CROWN.

    Uses strided convolutions instead of MaxPool2d to avoid piecewise max-pool
    relaxation/branching overhead during formal verification.
    """

    def __init__(self, 
                 img_size: tuple[int, int] = (64, 64), 
                 num_classes: int = 62, 
                 dropout: float = 0.25) -> None:
        super().__init__()
        self.height, self.width = img_size
        assert self.height % 16 == 0, "H must be a multiple of 16"
        assert self.height % 16 == 0, "W must be a multiple of 16"

        # comments start from the 3x64x64 images case.
        # 3x64x64 -> 16x32x32
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(16),
            # nn.ReLU(inplace=False),
        )
        # 16x32x32 -> 32x16x16
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(32),
            # nn.ReLU(inplace=False),
        )
        # 32x16x16 -> 64x8x8
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(64),
            # nn.ReLU(inplace=False),
        )
        # 64x8x8 -> 64x4x4
        self.block4 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=False),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * (self.height//16) * (self.width//16), 512),
            nn.ReLU(inplace=False),
            nn.Dropout(p=dropout),
            nn.Linear(512, 2*num_classes),
            nn.ReLU(inplace=False),
            # nn.Dropout(p=dropout),
            nn.Linear(2*num_classes, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        return self.classifier(x)