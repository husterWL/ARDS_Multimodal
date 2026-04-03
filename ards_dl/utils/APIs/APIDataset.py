import numpy as np
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

class APIDataset(Dataset):

    def __init__(self, ids, tabulars, texts, imgs, labels) -> None:
        self.ids = ids
        self.tabulars = tabulars
        self.texts = texts
        self.imgs = imgs
        self.labels = labels

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        return self.ids[index], self.tabulars[index], self.texts[index], self.imgs[index], self.labels[index]
    
    def collate_fn(self, batch):
        
        # for b in batch:
        #     print(b[3].shape)

        ids = [b[0] for b in batch]
        # tabulars = [torch.FloatTensor(b[1]) for b in batch]    #为什么read阶段转化成tensor可以，但是在该阶段不行呢？
        # # tabulars = [torch.FloatTensor(b[1]) for b in batch] 显示为list？  AttributeError: 'list' object has no attribute 'to'
        # tabulars = torch.stack(tabulars)
        # tabulars = torch.FloatTensor([b[1] for b in batch])
        # print(tabulars.shape)   #torch.Size([4, 45540])

        tabulars = [torch.FloatTensor(b[1]) for b in batch]
        tabulars = torch.stack(tabulars)
        texts = [torch.LongTensor(b[2]) for b in batch]
        imgs = [b[3] for b in batch]
        imgs = torch.stack(imgs)
        labels = torch.LongTensor([b[4] for b in batch])

        ''' 处理文本 统一长度 增加mask tensor '''
        texts_mask = [torch.ones_like(text) for text in texts]
        paded_texts = pad_sequence(texts, batch_first = True, padding_value = 0)
        paded_texts_mask = pad_sequence(texts_mask, batch_first = True, padding_value = 0).gt(0)

        return ids, tabulars, paded_texts, paded_texts_mask, imgs, labels