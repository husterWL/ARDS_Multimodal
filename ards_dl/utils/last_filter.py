import pandas as pd
import numpy as np

path = r'F:\ARDS\mimic_cxr_metadata\dicom_metadata_icu_cxr_latest_v0.3.csv'

dicom_metadata_train = pd.read_csv(path, \
                                   index_col = False, dtype = {'Patient ID': str, 'Series Time': float})

print(dicom_metadata_train.head())

# dicom_metadata_train['Patient ID'] = dicom_metadata_train['Patient ID'].astype(str)
print(dicom_metadata_train['Patient ID'].value_counts())

# 获取所有重复出现的类别
duplicated_categories = dicom_metadata_train['Patient ID'].value_counts()[dicom_metadata_train['Patient ID'].value_counts() > 1].index.tolist()
print(duplicated_categories)



result = dicom_metadata_train.groupby('Patient ID', group_keys = False).apply(lambda g: g.nlargest(1, 'Series Time'))

print(result)

# result.to_csv('./data/all_cxr_metadata.csv', index = False)
train = pd.read_csv('./data/train_cxr_metadata.csv', \
                                   index_col = False, dtype = {'Patient ID': str, 'Series Time': float})

test = result.merge(train, how = 'left', indicator = True, on = list(result.columns))
test = test[test['_merge'] == 'left_only'].drop(columns = ['_merge'])
print(test.shape)

test.to_csv('./data/test_cxr_metadata.csv', index = False)