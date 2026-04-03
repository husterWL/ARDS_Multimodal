import os
import pandas as pd
import shutil

data_dir = r'F:\ARDS\mimic_cxr_data\physionet.org\files\mimic-cxr\2.1.0\files'

dicom_metadata_train = pd.read_csv('./data/test_cxr_metadata.csv', \
                                   index_col = False, dtype = {'Patient ID': str, 'Accession Number': str, 'dicom': str})

print(dicom_metadata_train.head())

for i in range(len(dicom_metadata_train)):
    patient_id = dicom_metadata_train.iloc[i]['Patient ID']
    accession_number = dicom_metadata_train.iloc[i]['Accession Number']
    img_series = dicom_metadata_train.iloc[i]['dicom']
    # print(patient_id)
    path1 = 'p' + patient_id[:2]
    path2 = 'p' + patient_id
    path3 = 's' +accession_number
    all = 'F:/ARDS/mimic_cxr_data/physionet.org/files/mimic-cxr/2.1.0/files'
    img_path = r'F:\ARDS\mimic_cxr_data\physionet.org\files\mimic-cxr\2.1.0\all\test\cxr_imgs'
    report_path = r'F:\ARDS\mimic_cxr_data\physionet.org\files\mimic-cxr\2.1.0\all\test\cxr_reports'

    file_img = all + '/' + path1 + '/' + path2 + '/' + path3 + '/' + img_series + '.dcm'
    file_report = all + '/' + path1 + '/' + path2 + '/' + path3 + '.txt'

    shutil.copy(file_img, img_path)
    shutil.copy(file_report, report_path)