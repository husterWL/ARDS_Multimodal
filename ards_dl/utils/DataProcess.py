from torch.utils.data import DataLoader
from utils.APIs.APIDataset import APIDataset
from utils.APIs.APIEncode import api_encode
from utils.APIs.APIDecode import api_decode
from utils.APIs.APIMetric import api_metric

class LabelVocab:

    def __init__(self) -> None:
        self.label2id = {}
        self.id2label = {}

    def __len__(self):
        return len(self.label2id)

    def add_label(self, label):
        if label not in self.label2id:
            self.label2id.update({label: len(self.label2id)})
            self.id2label.update({len(self.id2label): label})

    def label_to_id(self, label):
        return self.label2id.get(label)
    
    def id_to_label(self, id):
        return self.id2label.get(id)


class Processor:

    def __init__(self, config) -> None: 
        
        self.config = config
        self.labelvocab = LabelVocab()
    
    def __call__(self, data, params): 
        return self.to_loader(data, params)

    def encode(self, data):
        return api_encode(data, self.labelvocab, self.config)
    
    def decode(self, outputs):
        return api_decode(outputs, self.labelvocab)

    def metric(self, inputs, outputs):
        return api_metric(inputs, outputs)
    
    def to_dataset(self, data):
        dataset_inputs = self.encode(data)
        return APIDataset(*dataset_inputs)

    def to_loader(self, data, params):
        dataset = self.to_dataset(data)
        return DataLoader(dataset = dataset, **params, collate_fn = dataset.collate_fn) 
        