import torch
import torch.nn as nn
from Config import config
import torchvision.models as models


class TabularModel(nn.Module):
    def __init__(self, config):
        super(TabularModel, self).__init__()
    
        
        self.tabular_proj = nn.Sequential(
            nn.Linear(config.tabular_size, config.middle_hidden_size),
            nn.BatchNorm1d(config.middle_hidden_size),
            nn.Tanh()
        )

        self.classifier = nn.Sequential(
            nn.Dropout(config.fuse_dropout),
            nn.Linear(config.middle_hidden_size, config.out_hidden_size),
            nn.BatchNorm1d(config.out_hidden_size),
            nn.Tanh(),
            nn.Linear(config.out_hidden_size, config.num_labels),
            nn.Sigmoid()
        )

        self.loss_func = nn.CrossEntropyLoss()

    def forward(self, tabulars, texts, text_masks, imgs, labels = None):
        
        tabular_out = self.tabular_proj(tabulars)   #RuntimeError: mat1 and mat2 shapes cannot be multiplied (4x45540 and 92x512)

        prob_logits = self.classifier(tabular_out)
        pred_labels = torch.argmax(prob_logits, dim = 1)

        if labels is not None:
            loss = self.loss_func(prob_logits, labels)
            return pred_labels, loss
        else:
            return pred_labels