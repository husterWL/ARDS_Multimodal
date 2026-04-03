import torch
import torch.nn as nn
from Config import config
import torchvision.models as models


class ImgModel(nn.Module):
    def __init__(self, config):
        super(ImgModel, self).__init__()

        self.resnet = models.resnet50(pretrained = True)#在PyTorch中，ResNet50模型默认的输出维度是1000，这是因为模型最后的全连接层被设计为输出ImageNet数据集的1000个类别的概率。如果需要输出2048维的向量，可以通过修改全连接层的输出维度来实现。
        self.resnet.conv1 = nn.Conv2d(1, 64, kernel_size = 7, stride = 2, padding = 3, bias = False)    #单通道
        # self.resnet.conv1 = nn.Conv2d(4, 64, kernel_size = 7, stride = 2, padding = 3, bias = False)

        # self.resnet.fc = nn.Identity()
        self.resnet_o = nn.Sequential(
            *(list(self.resnet.children())[: -1])   #RuntimeError: mat1 and mat2 shapes cannot be multiplied (8192x1 and 2048x1024)
        )   # 删去最后一层，但是这没有flatten

        self.resnet_h = nn.Sequential(
            *(list(self.resnet.children())[: -2])
        )
        self.resnet_p = nn.Sequential(
            list(self.resnet.children())[-2],
            nn.Flatten()
        )

        self.trans = nn.Sequential(
            nn.Dropout(config.resnet_dropout),
            nn.Linear(self.resnet.fc.in_features, config.middle_hidden_size * 2),
            nn.Dropout(config.resnet_dropout - 0.1),
            nn.Linear(config.middle_hidden_size * 2, config.middle_hidden_size),
            nn.ReLU(inplace = True),
            nn.Linear(config.middle_hidden_size, config.num_labels),
        )
        
        self.loss_func = nn.CrossEntropyLoss()
        
    def forward(self, tabulars, texts, text_masks, imgs, labels = None):
        features = self.resnet_h(imgs)
        features = self.resnet_p(features)
        
        prob_logits = self.trans(features)
        pred_labels = torch.argmax(prob_logits, dim = 1)

        if labels is not None:
            loss = self.loss_func(prob_logits, labels)
            return pred_labels, loss
        else:
            return pred_labels
