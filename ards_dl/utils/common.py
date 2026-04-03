import os
import json
import chardet
import torch
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydicom as dicom
from sklearn.metrics import roc_curve, auc
import random
import time


# 将文本和标签格式化成一个json
def data_format(input_path, data_dir, output_path):
    data = []
    with open(input_path) as f:
        for line in tqdm(f.readlines(), desc='----- [Formating]'):  #desc为传入进度条的文字描述
            guid, label = line.replace('\n', '').split(',')
            text_path = os.path.join(data_dir, (guid + '.txt')) #原始文本数据路径 例如："。。。\data\data\1.txt"
            if guid == 'guid': continue #去除掉第一行的属性名
            with open(text_path, 'rb') as textf:    #以二进制格式打开文件
                text_byte = textf.read() #text_byte是1.txt的二进制格式数据
                encode = chardet.detect(text_byte)  #返回一个字典，该字典包括判断到的编码格式及判断的置信度。
                try:    #可能错误的语句放在try模块中，except模块用来处理异常
                    text = text_byte.decode(encode['encoding']) #encode['encoding']代表字典中encoding键所对应的值，应该是utf-8
                except:                                         #decode以指定的编码格式解码字符串，默认为字符串编码；encode是编码
                    # print('can\'t decode file', guid)
                    try:
                        text = text_byte.decode('iso-8859-1').encode('iso-8859-1').decode('gbk')
                    except:
                        print('not is0-8859-1', guid)
                        continue
            text = text.strip('\n').strip('\r').strip(' ').strip()
            data.append({
                'guid': guid,
                'label': label,
                'text': text
            })
    with open(output_path, 'w') as wf: #将转换好的数据输出到指定的路径文件中
        json.dump(data, wf, indent=4)   #dump：将python中的对象转化成json储存在文件中；output_path为文件名；indent为缩进级别，打印的文件更规范好看



def read_from_file(metadata_path, data_dir, only = None): 
    '''
    1、read train_cxr_metadata.csv, get Patient ID, Accession Number and dicom
    2、Using the Patient ID to read tabular data by matching the subject_id, then process the columns
    3、Using the Accession Number to read report and using the dicom to read .dcm file
    '''
    data = []
    # tabular = []    #在这写会一直extend，导致都是92的整数倍
    tabular_list = ['train_peep_pao2fio2_filt_icd1_cxr_baseinfo.csv',
                               'train_peep_pao2fio2_filt_vitalsign.csv',
                               'train_peep_pao2fio2_filt_score.csv',
                               'train_peep_pao2fio2_filt_lab.csv',
                               'train_peep_pao2fio2_filt_bg_art.csv',
                               'train_first_day_peep.csv',
                               'train_first_day_pao2fio2ratio.csv'
                            ]
    meta = pd.read_csv(metadata_path, index_col = False, \
                       dtype = {'Patient ID': str, 'Accession Number': str, 'dicom': str})
    baseinfo = pd.read_csv(os.path.join(data_dir, 'tabular_data', tabular_list[0]), index_col = False, dtype = {'subject_id': str})
    baseinfo = pd.get_dummies(baseinfo, columns = ['gender', 'race'], prefix_sep = '_', drop_first = False)
    vitalsign = pd.read_csv(os.path.join(data_dir, 'tabular_data', tabular_list[1]), index_col = False, dtype = {'subject_id': str})
    score = pd.read_csv(os.path.join(data_dir, 'tabular_data', tabular_list[2]), index_col = False, dtype = {'subject_id': str})
    lab = pd.read_csv(os.path.join(data_dir, 'tabular_data', tabular_list[3]), index_col = False, dtype = {'subject_id': str})
    bg_art = pd.read_csv(os.path.join(data_dir, 'tabular_data', tabular_list[4]), index_col = False, dtype = {'subject_id': str})
    peep = pd.read_csv(os.path.join(data_dir, 'tabular_data', tabular_list[5]), index_col = False, dtype = {'subject_id': str})
    ratio = pd.read_csv(os.path.join(data_dir, 'tabular_data', tabular_list[6]), index_col = False, dtype = {'subject_id': str})
    
    for i in range(meta.shape[0]):
        tabular = []
        id = meta['Patient ID'][i]
        flag = baseinfo.loc[baseinfo['subject_id'] == id, 'icu_expire_28d_flag'].values[0]
        if flag == 1:
            label = 'death'
        else:
            label = 'life'
        base_list = baseinfo.loc[baseinfo['subject_id'] == id].values[0][-6: ]
        tabular.extend(base_list)
        vitalsign_list = vitalsign.loc[vitalsign['subject_id'] == id].values[0][3: ]
        tabular.extend(vitalsign_list)
        score_list = score.loc[score['subject_id'] == id].values[0][3: ]
        tabular.extend(score_list)
        lab_list = lab.loc[lab['subject_id'] == id].values[0][3: ]
        tabular.extend(lab_list)
        bg_art_list = bg_art.loc[bg_art['subject_id'] == id].values[0][3: ]
        tabular.extend(bg_art_list)
        peep_list = peep.loc[peep['subject_id'] == id].values[0][3: ]
        tabular.extend(peep_list)
        ratio_list = ratio.loc[ratio['subject_id'] == id].values[0][3: ]
        tabular.extend(ratio_list)
         #len 92
        
        # print(torch.FloatTensor(tabular).shape)
        # time.sleep(60)

        #文本
        accession_num = meta['Accession Number'][i]
        with open(data_dir + 'cxr_reports/s' + accession_num + '.txt', 'rb') as textf:
            text_byte = textf.read()
            encode = chardet.detect(text_byte)
            try:
                text = text_byte.decode(encode['encoding'])
            except:
                print('编码错误\n', accession_num)
            text = text.strip('\n\n').strip('\n').strip('\r').strip(' ').strip()
        textf.close()

        #图像
        dicom_str = meta['dicom'][i]
        img = dicom.dcmread(data_dir + 'cxr_imgs/' + dicom_str + '.dcm')

        data.append((id, tabular, text, img, label))
    
    print('------------[READING Finished]------------')
    return data


def split_dataset(data, train_ratio):

    random.shuffle(data)  

    total_size = len(data) - 1  
    train_size = int(train_ratio * total_size)
  
    train_set = data[: train_size]   
    test_set = data[train_size: ]  

    return train_set, test_set


# 分离训练集和验证集
def train_val_split(data, val_size=0.2):

    return train_test_split(data, train_size=(1-val_size), test_size=val_size)


# 写入数据
def write_to_file(path, outputs):   #可以用来输出测试结果
    with open(path, 'w') as f:
        for line in tqdm(outputs, desc='----- [Writing]'):
            f.write(line)
            f.write('\n')
        f.close()


# 保存模型
def save_model(output_path, model_type, model):
    output_model_dir = os.path.join(output_path, model_type)
    if not os.path.exists(output_model_dir): os.makedirs(output_model_dir)
    
    model_to_save = model.module if hasattr(model, 'module') else model
    output_model_file = os.path.join(output_model_dir, model_type + '.bin')
    torch.save(model_to_save.state_dict(), output_model_file)
    

def loss_draw(tloss_list, vloss_list, x, dirc):
    plt.figure(figsize = (32, 24))
    ax = plt.gca()
    ax.spines['bottom'].set_linewidth(4)
    ax.spines['left'].set_linewidth(4)
    ax.spines['top'].set_linewidth(4)
    ax.spines['right'].set_linewidth(4)
    plt.plot(x, tloss_list, 'k-', label = 'train_loss', linewidth = 2.0)
    plt.plot(x, vloss_list, 'r--', label ='valid_loss', linewidth = 2.0)
    plt.ylabel('loss', fontsize = 40)
    plt.xlabel('epoch', fontsize = 40)
    plt.rc('legend', fontsize = 40)
    plt.xticks(fontsize = 40)
    plt.yticks(np.arange(0, 1.1, 0.1), fontsize = 40)
    plt.legend(['train', 'valid'], loc = 'upper right')
    plt.savefig(dirc)

def acc_draw(acc_list, x, dirc):
    plt.figure(figsize = (32, 24))
    ax = plt.gca()
    ax.spines['bottom'].set_linewidth(4)
    ax.spines['left'].set_linewidth(4)
    ax.spines['top'].set_linewidth(4)
    ax.spines['right'].set_linewidth(4)
    plt.plot(x, acc_list, 'k-', label = 'accuracy', linewidth = 2.0)
    plt.ylabel('accuracy', fontsize = 40)
    plt.xlabel('epoch', fontsize = 40)
    plt.xticks(fontsize = 40)
    plt.yticks(np.arange(0, 1.1, 0.1), fontsize = 40)
    plt.rc('legend', fontsize = 40)
    plt.legend()
    plt.savefig(dirc)

def macro_draw(p, r, f1, x, dirc):
    plt.figure(figsize = (32, 24))
    ax = plt.gca()
    ax.spines['bottom'].set_linewidth(4)
    ax.spines['left'].set_linewidth(4)
    ax.spines['top'].set_linewidth(4)
    ax.spines['right'].set_linewidth(4)
    plt.plot(x, p, 'k', linestyle = 'solid', label = 'macro_precision', linewidth = 2.0)
    plt.plot(x, r, 'k', linestyle = 'dotted', label = 'macro_recall', linewidth = 2.0)
    plt.plot(x, f1, 'k', linestyle = 'dashed', label = 'macro_f1', linewidth = 2.0)
    plt.xlabel('epoch', fontsize = 40)
    plt.xticks(fontsize = 40)
    plt.yticks(np.arange(0, 1.1, 0.1), fontsize = 40)
    plt.rc('legend', fontsize = 40)
    plt.legend(['precesion', 'recall', 'F1'], loc = 'upper right')
    plt.savefig(dirc)

def other_draw(p, r, f1, x, dirc):
    plt.figure(figsize = (32, 24))
    ax = plt.gca()
    ax.spines['bottom'].set_linewidth(4)
    ax.spines['left'].set_linewidth(4)
    ax.spines['top'].set_linewidth(4)
    ax.spines['right'].set_linewidth(4)
    plt.plot(x, p, 'k', linestyle = 'solid', label = 'precision', linewidth = 2.0)
    plt.plot(x, r, 'k', linestyle = 'dotted', label = 'recall', linewidth = 2.0)
    plt.plot(x, f1, 'k', linestyle = 'dashed', label = 'f1', linewidth = 2.0)
    plt.xlabel('epoch', fontsize = 40)
    plt.xticks(fontsize = 40)
    plt.yticks(np.arange(0, 1.1, 0.1), fontsize = 40)
    plt.rc('legend', fontsize = 40)
    plt.legend(['precesion', 'recall', 'F1'], loc = 'upper right')
    plt.savefig(dirc)

def earlystop_draw(tloss_list, vloss_list, dirc):
    pass
    # visualize the loss as the network trained
    fig = plt.figure(figsize=(32,24))
    plt.plot(range(1,len(tloss_list)+1),tloss_list, label='Training Loss')
    plt.plot(range(1,len(vloss_list)+1),vloss_list,label='Validation Loss')

    # find position of lowest validation loss
    minposs = vloss_list.index(min(vloss_list))+1 
    plt.axvline(minposs, linestyle='--', color='r',label='Early Stopping Checkpoint')

    plt.xlabel('epochs')
    plt.ylabel('loss')
    plt.ylim(0, 1) # consistent scale
    plt.xlim(0, len(tloss_list)+1) # consistent scale
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
    fig.savefig(dirc, bbox_inches='tight')
    # plt.savefig(dirc, bbox_inches = 'tight')

def roc_draw(true_labels, pred_labels, dirc):

    # true_labels = np.concatenate(true_labels)
    # pred_labels = np.concatenate(pred_labels)
    # 计算ROC曲线
    fpr, tpr, thresholds = roc_curve(true_labels, pred_labels, pos_label = 1)
    roc_auc = auc(fpr, tpr)

    # 绘制ROC曲线
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw = 2, 
            label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw = 2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Multimodal Classifier ROC Curve')
    plt.legend(loc="lower right")
    # plt.savefig('multimodal_roc.png')
    plt.savefig(dirc)