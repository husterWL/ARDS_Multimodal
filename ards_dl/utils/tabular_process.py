'''
peep_pao2fio2_filt_vitalsign.csv   首日关键生命体征数据
    全部纳入，体温可能有缺失值
peep_pao2fio2_filt_score.csv   一些重症评分数据
    apsiii
    apsiii_prob
    oasis
    oasis_prob
    sapsii
    sapsii_prob
    sofa
    gcs_min
    gcs_unable：GCS无法测量，0/1
    charlson_comorbidity_index
    疾病严重程度评分〔急性生理学评分Ⅲ（APSⅢ）、牛津急性疾病严重程度评分（OASIS）、Logistic器官功能障碍评分（LODS）、简化急性生理学评分Ⅱ（SAPSⅡ）、全身炎症反应综合征（SIRS）评分、序贯器官衰竭评分（SOFA）〕

peep_pao2fio2_filt_lab.csv   实验室检查数据
    34列
    [3： ]
    缺失值使用中位数
peep_pao2fio2_filt_icd1_cxr_baseinfo.csv    基本信息，含死亡结局
    subject_id：也就是patient id
    icu_expire_28d_flag：死亡结局，1表示死亡    icu_expire_28d_flag
    admission_age：入院年龄，float
    gender：入院性别，F/M 得改成0/1
    race：WHITE和other
    height：身高
    weight：体重
    bmi：
peep_pao2fio2_filt_bg_art.csv    首日动脉血气
    lactate_min
    lactate_max
    ph_min
    ph_max
    po2_min
    po2_max
    pco2_min
    pco2_max
    baseexcess_min
    baseexcess_max
    bicarbonate_min
    bicarbonate_max

first_day_pao2fio2ratio.csv    首日PaO2/FiO2 氧合指数

first_day_peep.csv    呼气末正压
'''

import pandas as pd

src_path = 'f:/ARDS/ARDS_Extract/'
# dest_path = './data/train/'
dest_path = './data/test/'
# all = pd.read_csv('./data/train_cxr_metadata.csv', index_col = False)
all = pd.read_csv('./data/test_cxr_metadata.csv', index_col = False)

def process_tabular_data(file):

    src = src_path + file
    df = pd.read_csv(src, index_col = False)
    df_select = df[df['subject_id'].isin(all['Patient ID'])]
    df_select.to_csv(dest_path + file, index = False, na_rep = 'NaN')
    print('查找完成')


# process_tabular_data('peep_pao2fio2_filt_vitalsign.csv')
# process_tabular_data('peep_pao2fio2_filt_score.csv')
# process_tabular_data('peep_pao2fio2_filt_lab.csv')
# process_tabular_data('peep_pao2fio2_filt_icd1_cxr_baseinfo.csv')
# process_tabular_data('peep_pao2fio2_filt_bg_art.csv')
# process_tabular_data('first_day_pao2fio2ratio.csv')
# process_tabular_data('first_day_peep.csv')

def process_tabular_data_nan(file_name):

    pass
    df = pd.read_csv(dest_path + file_name, index_col = False)
    print(df.isna().sum())

    col_nan = [col for col in df.columns if df[col].isna().any()]
    print(col_nan)

    for col in col_nan:
        df[col].fillna(df[col].median(), inplace = True)    #会有warning
        if df[col].isna().sum()/df.shape[0] > 0.2:
            print('drop column ' + col + ' with more than 20% nan')
            df.drop(col, axis = 1, inplace = True)
            continue
        df.fillna({col: df[col].median()}, inplace = True)

    print(df.isna().sum())

    df.to_csv(dest_path + 'train_' + file_name, index = False)

    print('Processing done.')
    

# process_tabular_data_nan('first_day_pao2fio2ratio.csv')
# process_tabular_data_nan('first_day_peep.csv')
# process_tabular_data_nan('peep_pao2fio2_filt_bg_art.csv')
# process_tabular_data_nan('peep_pao2fio2_filt_lab.csv')
# process_tabular_data_nan('peep_pao2fio2_filt_score.csv')
# process_tabular_data_nan('peep_pao2fio2_filt_vitalsign.csv')
# process_tabular_data_nan('peep_pao2fio2_filt_icd1_cxr_baseinfo.csv')


# df = pd.read_csv(dest_path + 'train_peep_pao2fio2_filt_icd1_cxr_baseinfo.csv', index_col = False, dtype = {'subject_id': str})
# print(df.head())

# df = pd.get_dummies(df, columns = ['gender', 'race'], prefix_sep = '_', drop_first = False)
# print(df.head())
# print(df.iloc[:, -6:].head())

# flag = df.loc[df['subject_id'] == '17678188', 'icu_expire_28d_flag'].values[0]
# print(flag)

# print(df.loc[df['subject_id'] == '17678188'].values[0][-6:])

# print(all['Patient ID'][0])