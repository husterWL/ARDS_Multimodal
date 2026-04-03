import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import sys
sys.path.append('./utils')
import torch
import argparse
from Config import config
from utils.common import read_from_file, split_dataset
from utils.common import save_model, loss_draw, acc_draw, other_draw, earlystop_draw
from utils.DataProcess import Processor
from Trainer import trainer
from early_stopping_pytorch import EarlyStopping



parser = argparse.ArgumentParser()
parser.add_argument('--do_train', action = 'store_true', help = '训练模型')
parser.add_argument('--lr', default = 1e-4, help = '设置学习率', type = float)
parser.add_argument('--weight_decay', default = 1e-4, help = '设置权重衰减', type = float)
parser.add_argument('--epoch', default = 100, help = '设置训练轮数', type = int)
parser.add_argument('--do_test', action = 'store_true', help = '预测测试集数据')
parser.add_argument('--load_model_path', default = None, help = '已经训练好的模型路径', type = str)
parser.add_argument('--fusion_type', default = 'unireport', action = 'store', help = '多模态融合方式', type = str)

args = parser.parse_args()
config.learning_rate = args.lr
config.weight_decay = args.weight_decay
config.epoch = args.epoch
# config.load_model_path = args.load_model_path

config.fusion_type = args.fusion_type

processor = Processor(config)

if config.fusion_type == 'FocusedImgAndTabular':
    from model.FocusedImgAndTabular import Fusionmodel
elif config.fusion_type == 'uniimg':
    from model.uniimg import ImgModel as Fusionmodel
elif config.fusion_type == 'unitabular':
    from model.unitabular import TabularModel as Fusionmodel
elif config.fusion_type == 'unireport':
    from model.unireport import TextModel as Fusionmodel
else:
    raise ValueError('fusion_type must be one of bicrossmodel_1, bicrossmodel_2')

model = Fusionmodel(config)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
trainer = trainer(config, processor, model, device)

def train():

    data = read_from_file(config.metadata_path[0], config.data_dir[0])
    
    #五折交叉验证，后面再写

    train_data, val_data = split_dataset(data, 0.9)
    
    train_loader = processor(train_data, config.train_params)
    valid_loader = processor(val_data, config.val_params)
    
    #不需要processor
    best_acc = 0.0
    epoch = config.epoch
    tloss_list, vloss_list = [], []
    acc_list = []
    precision = []
    recall = []
    f1 = []
    Range = range(0, epoch)
    print('这是range的类型', type(Range))

    early_stop = EarlyStopping(patience = config.patience, verbose = True, path = config.output_path + '\\checkpoint.pt')
    
    for e in range(epoch):
        print('-' * 20 + ' ' + 'Epoch ' + str(e+1) + ' ' + '-' * 20)
        tloss, tlosslist = trainer.train(train_loader) 
        print('Train Loss: {}'.format(tloss))
        vloss, vacc, report_dict = trainer.valid(valid_loader)
        print('Valid Loss: {}'.format(vloss))
        print('Valid Acc: {}'.format(vacc))

        tloss_list.append(tloss)
        vloss_list.append(vloss)
        acc_list.append(report_dict['accuracy'])
        precision.append(report_dict['weighted avg']['precision'])
        recall.append(report_dict['weighted avg']['recall'])
        f1.append(report_dict['weighted avg']['f1-score'])
        print('accuracy:{}'.format(report_dict['accuracy']))

        if vacc > best_acc:
            best_acc = vacc
            save_model(config.output_path, config.fusion_type, model)
            print('Update best model!')
        print()

        early_stop(vloss, trainer.model)
  
        if early_stop.early_stop:
            print("Early stopping")
            last_epoch = int(e) + 1
            print(last_epoch)
            break
    last_epoch = len(tloss_list)
    #损失曲线
    loss_draw(tloss_list, vloss_list, range(0, last_epoch), os.path.join(config.output_path, 'loss_curve.jpg'))
    #准确率曲线
    acc_draw(acc_list, range(0, last_epoch), os.path.join(config.output_path, 'accuracy_curve.jpg'))
    #macro曲线
    other_draw(precision, recall, f1, range(0, last_epoch), os.path.join(config.output_path, 'other_curve.jpg'))
    #early_stop图
    earlystop_draw(tloss_list, vloss_list, os.path.join(config.output_path, 'early_stop.jpg'))


def test():

    test_data = read_from_file(config.metadata_path[1], config.data_dir[1])
    test_loader = processor(test_data, config.test_params)

    if config.load_model_path is not None:
        model.load_state_dict(torch.load(config.load_model_path))

    tacc, report_dict = trainer.predict(test_loader)
    print('Test Acc: {}'.format(tacc))
    print(
          'accuracy:{}\n'.format(report_dict['accuracy']), 
          'precision:{}\n'.format(report_dict['weighted avg']['precision']),
          'recall:{}\n'.format(report_dict['weighted avg']['recall']),
          'f1-score:{}'.format(report_dict['weighted avg']['f1-score'])
        )


if __name__ == '__main__':
    args = parser.parse_args()
    
    if args.do_train:
        
        train()
        
    if args.do_test:

        if config.load_model_path is None and not args.do_train:
            print('请输入已训练好模型的路径load_model_path或者选择添加do_train arg')
        else:
            test()