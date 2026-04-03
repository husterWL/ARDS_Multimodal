import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import pydicom as dicom
import os
import scipy.ndimage
import matplotlib.pyplot as plt
import chardet
from skimage import measure, morphology
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import cv2
from torchvision import transforms
from transformers import AutoTokenizer, AutoModel

df = pd.read_csv('./data/train_cxr_metadata.csv', index_col = False)
id = df.iloc[0]['Patient ID']
accession_num = df.iloc[0]['Accession Number']
dicomid = df.iloc[0]['dicom']

with open('./data/s' + str(accession_num) + '.txt', 'rb') as textf:
    text_byte = textf.read()
    encode = chardet.detect(text_byte)
    try:
        text = text_byte.decode(encode['encoding'])
    except:
        print('编码错误\n', accession_num)

    text = text.strip('\n\n').strip('\n').strip('\r').strip(' ').strip()
    print(text)

tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
model = AutoModel.from_pretrained('bert-base-uncased')
# inputs = tokenizer(text, return_tensors = 'pt', padding = True)
inputs = tokenizer.encode(text, add_special_tokens = False)

print(inputs)

