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
            nn.ReLU(inplace = True)
        ) 

    def forward(self, bert_inputs, bert_masks, token_type_ids = None):
        
        # if bert_inputs.size(1) > 512:   #或者在tokenizer.encode()中加入truncation = True
        #     bert_inputs = bert_inputs[:, :512]
        #     bert_masks = bert_masks[:, :512]


        bert_out = self.bert(input_ids = bert_inputs, attention_mask = bert_masks, token_type_ids = token_type_ids)
        #RuntimeError: The expanded size of the tensor (566) must match the existing size (512) at non-singleton dimension 1.  Target sizes: [4, 566].  Tensor sizes: [1, 512]
        #bert的输入维512tokens，有的序列超过了512，需要处理一下
        cls_features = bert_out.last_hidden_state[: , 0]
        features = self.trans(cls_features)

        return features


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
            nn.ReLU(inplace = True)
        )
        
    
    def forward(self, imgs):
        features = self.resnet_h(imgs)
        features = self.resnet_p(features)
        
        return self.trans(features)

class Fusionmodel(nn.Module):
    def __init__(self, config):
        super(Fusionmodel, self).__init__()
        
        self.text_model = TextModel(config)
        self.img_model = ImgModel(config)

        self.fuse_attention_img = nn.MultiheadAttention(
            embed_dim = config.middle_hidden_size, 
            num_heads = config.num_heads,
            batch_first = True,
            dropout = config.attention_dropout
            )
        
        self.tabular_proj = nn.Sequential(
            nn.Linear(config.tabular_size, config.middle_hidden_size),
            nn.BatchNorm1d(config.middle_hidden_size),
            nn.Tanh()
        )

        self.classifier = nn.Sequential(
            nn.Dropout(config.fuse_dropout),
            nn.Linear(config.middle_hidden_size * 2, config.middle_hidden_size),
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
        text_out = self.text_model(texts, text_masks)
        img_out = self.img_model(imgs)  #RuntimeError: Given groups=1, weight of size [64, 1, 7, 7], expected input[1, 4, 224, 224] to have 1 channels, but got 4 channels instead

        focused_img, _ = self.fuse_attention_img(text_out, img_out, img_out)
        fused_features = torch.cat([tabular_out, focused_img], dim = -1)
        prob_logits = self.classifier(fused_features)
        pred_labels = torch.argmax(prob_logits, dim = 1)

        if labels is not None:
            loss = self.loss_func(prob_logits, labels)
            return pred_labels, loss
        else:
            return pred_labels