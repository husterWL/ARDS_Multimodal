import torch
import torch.optim as optim
from tqdm import tqdm
from utils.common import roc_draw

class trainer():

    def __init__(self, config, processor, model, device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')):
        
        self.config = config
        self.processor = processor
        self.model = model.to(device)
        self.device = device
     
        parameters = [param for name, param in model.named_parameters()]
        self.optimizer = optim.AdamW(params = parameters, lr = config.learning_rate, weight_decay = config.weight_decay)

    def train(self, train_loader):

        self.model.train()
        loss_list = []
        true_labels, pred_labels = [], []

        for batch in tqdm(train_loader, desc='----- [Training] '):
            ids, tabulars, texts, texts_mask, imgs, labels = batch
            tabulars, texts, texts_mask, imgs, labels = tabulars.to(self.device), \
                                                                                 texts.to(self.device), \
                                                                                 texts_mask.to(self.device), \
                                                                                 imgs.to(self.device), \
                                                                                 labels.to(self.device)
            pred, loss = self.model(tabulars, texts, texts_mask, imgs, labels = labels)            

            loss_list.append(loss.item())
            true_labels.extend(labels.tolist())
            pred_labels.extend(pred.tolist())

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        train_loss = round(sum(loss_list) / len(loss_list), 5)
        return train_loss, loss_list  

    def valid(self, val_loader):
        
        self.model.eval()
        val_loss = 0
        true_labels, pred_labels = [], []

        for batch in tqdm(val_loader, desc='----- [Validing] '):
            
            ids, tabulars, texts, texts_mask, imgs, labels = batch
            tabulars, texts, texts_mask, imgs, labels = tabulars.to(self.device), \
                                                                                 texts.to(self.device), \
                                                                                 texts_mask.to(self.device), \
                                                                                 imgs.to(self.device), \
                                                                                 labels.to(self.device)
            pred, loss = self.model(tabulars, texts, texts_mask, imgs, labels = labels)

            val_loss += loss.item()
            true_labels.extend(labels.tolist())
            pred_labels.extend(pred.tolist())
            
        metrics, report_dict = self.processor.metric(true_labels, pred_labels)
        return val_loss / len(val_loader), metrics, report_dict
        
    def predict(self, test_loader):

        self.model.eval()
        pred_guids, pred_labels, true_labels = [], [], []

        for batch in tqdm(test_loader, desc='----- [Predicting] '):
            ids, tabulars, texts, texts_mask, imgs, labels = batch
            tabulars, texts, texts_mask, imgs = tabulars.to(self.device), \
                                                                                 texts.to(self.device), \
                                                                                 texts_mask.to(self.device), \
                                                                                 imgs.to(self.device)
            pred  = self.model(tabulars, texts, texts_mask, imgs)

            true_labels.extend(labels.tolist())
            pred_labels.extend(pred.tolist())
        roc_draw(true_labels, pred_labels, self.config.output_path + 'roc_curve.jpg')
        metrics, report_dict = self.processor.metric(true_labels, pred_labels)
        return metrics, report_dict