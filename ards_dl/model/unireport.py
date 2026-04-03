import torch
import torch.nn as nn
from Config import config
from transformers import BertModel
import torchvision.models as models


class TextModel(nn.Module):
    def __init__(self, config):
        super(TextModel, self).__init__()
        
        self.bert = BertModel.from_pretrained(config.bert_name)

        self.trans = nn.Sequential(
            nn.Dropout(config.bert_dropout),
            nn.Linear(self.bert.config.hidden_size, config.middle_hidden_size),
            nn.ReLU(inplace = True),
            nn.Linear(config.middle_hidden_size, config.num_labels),
        ) 

        self.loss_func = nn.CrossEntropyLoss()

    def forward(self, tabulars, texts, text_masks, imgs, token_type_ids = None, labels = None):



        bert_out = self.bert(input_ids = texts, attention_mask = text_masks, token_type_ids = token_type_ids)
        
        cls_features = bert_out.last_hidden_state[: , 0]
        

        prob_logits = self.trans(cls_features)
        pred_labels = torch.argmax(prob_logits, dim = 1)

        if labels is not None:
            loss = self.loss_func(prob_logits, labels)
            return pred_labels, loss
        else:
            return pred_labels