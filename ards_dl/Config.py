import os

class config:         
    # 根目录
    root_path = os.getcwd()
    metadata_path = ['./data/train_cxr_metadata.csv', './data/test_cxr_metadata.csv']
    data_dir = ['/mnt/dl2025/data/train/', '/mnt/dl2025/data/test/']

    # output_path = os.path.join(root_path, 'output')
    output_path = './dl2025/output/'
    load_model_path = './dl2025/output/uniimg/uniimg.bin'

    # 一般超参
    epoch = 100
    learning_rate = 1e-6
    weight_decay = 1e-5
    num_labels = 2
    patience = 5

    # Fuse相关
    fusion_type = 'FocusedImgAndTabular'
    middle_hidden_size = 512
    num_heads = 8
    attention_dropout = 0.3  
    fuse_dropout = 0.4
    out_hidden_size = 128

    # BERT相关
    fixed_text_model_params = False
    # fixed_text_model_params = True
    # bert_name = 'bert-base-uncased'
    # bert_name = 'Model/clinicalbert'
    bert_name = 'medicalai/ClinicalBERT'
    bert_learning_rate = 5e-6
    bert_dropout = 0.2
    shared_size = 1024

    # ResNet相关
    fixed_img_model_params = False
    image_size = 224
    fixed_image_model_params = True
    resnet_learning_rate = 5e-6
    resnet_dropout = 0.2
    img_hidden_seq = 64

    img_encode = 2

    #tabular
    tabular_size = 92

    # Dataloader params
    train_params = {'batch_size': 2, 'shuffle': True, 'num_workers': 2}
    val_params = {'batch_size': 2, 'shuffle': False, 'num_workers': 2} 
    test_params =  {'batch_size': 1, 'shuffle': False, 'num_workers': 2}

    
    