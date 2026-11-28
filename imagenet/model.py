"""四个特征空间，每个空间有 5 个等维残差 block。"""
from torchvision.models.resnet import Bottleneck, ResNet


class ObservedResNetK4N5(ResNet):
    stage_shapes = [(256, 56, 56), (512, 28, 28), (1024, 14, 14), (2048, 7, 7)]
    stage_blocks = [6, 6, 6, 6]
    stage_segments = [5, 5, 5, 5]

    def __init__(self, num_classes=1000):
        super().__init__(Bottleneck, self.stage_blocks, num_classes=num_classes,
                         zero_init_residual=False)

    def forward(self, x, observer=None):
        if x.ndim != 4 or tuple(x.shape[1:]) != (3, 224, 224):
            raise ValueError('Expected [B,3,224,224] ImageNet input')
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        for k, stage in enumerate([self.layer1, self.layer2, self.layer3, self.layer4]):
            # 首块改变维度；从它的输出开始记录后面 5 段。
            x = stage[0](x)
            points = [x] if observer is not None else None
            for block in list(stage.children())[1:]:
                x = block(x)
                if points is not None:
                    points.append(x)
            if observer is not None:
                observer(k, points)
        return self.fc(self.avgpool(x).flatten(1))


def optimizer_groups(model, weight_decay):
    # 与原实验一致：只衰减卷积/线性层权重，不衰减 BN 和 bias。
    return [dict(params=[p for p in model.parameters() if p.ndim >= 2],
                 weight_decay=weight_decay),
            dict(params=[p for p in model.parameters() if p.ndim < 2], weight_decay=0.)]
