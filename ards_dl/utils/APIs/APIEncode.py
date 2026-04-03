from tqdm import tqdm
from transformers import BertTokenizer
from torchvision import transforms
import numpy as np
import cv2
import pydicom as dicom

def encode_dicom(dcm):
    
    img_arr = dcm.pixel_array.astype(np.float32)
    if 'WindowWidth' in dcm:
        ww = dcm.WindowWidth
        wl = dcm.WindowCenter
    else:
        ww, wl = 4096, 2048
    
    min_val = wl - ww / 2
    max_val = wl + ww / 2
    img_arr = np.clip(img_arr, min_val, max_val)
    img_arr = (img_arr - min_val) / (max_val - min_val)
    img_arr = (img_arr * 255).astype(np.uint8)
    
    clahe = cv2.createCLAHE(clipLimit = 2.0, tileGridSize = (8, 8))
    contrast_enhanced = clahe.apply(img_arr)
    # 二值化处理 - 自动计算阈值
    _, thresh = cv2.threshold(contrast_enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # 形态学操作填充空洞
    kernel = np.ones((15, 15), np.uint8)
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    # 提取最大连通区域
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lung_contour = max(contours, key = cv2.contourArea)
    x, y, w, h = cv2.boundingRect(lung_contour)    

    margin_factor = 0.05  # 5%边界
    margin_x = int(w * margin_factor)
    margin_y = int(h * margin_factor)
    x_start = max(0, x - margin_x)
    y_start = max(0, y - margin_y)
    x_end = min(img_arr.shape[1], x + w + margin_x)
    y_end = min(img_arr.shape[0], y + h + margin_y)
    roi = img_arr[y_start: y_end, x_start: x_end]

    def medical_resize(img, target_size = 224):
        """多阶段医学图像缩放策略"""
        intermed_size = max(target_size * 2, min(img.shape[: 2]))
        if img.shape[0] > intermed_size or img.shape[1] > intermed_size:
            resized = cv2.resize(img, (intermed_size, intermed_size), interpolation = cv2.INTER_AREA)
        else:
            resized = img.copy()
        if intermed_size > target_size:
            final = cv2.resize(resized, (target_size, target_size), interpolation = cv2.INTER_CUBIC)
        else:
            final = cv2.resize(resized, (target_size, target_size), interpolation = cv2.INTER_LINEAR)
        return final
    resized = medical_resize(roi)

    kernel_sharpen = np.array([[0, -1, 0],
                                             [-1, 5, -1],
                                             [0, -1, 0]])
    sharpened = cv2.filter2D(resized, -1, kernel_sharpen)
    clahe_final = cv2.createCLAHE(clipLimit = 3.0, tileGridSize = (8,8))
    final_image = clahe_final.apply(sharpened)

    transform = transforms.Compose([
        # transforms.Grayscale(num_output_channels = 1),
        transforms.ToTensor(),  
        transforms.Normalize([0.5], [0.5])
    ])
    # tensor_img = transform(final_image).squeeze(0)#不需要squeeze(0)
    tensor_img = transform(final_image)

    return tensor_img


def encode_dicom_new(dcm):
    """
    改进的胸部X光图像预处理函数
    主要改进点：
    1. 去除可能误分割的二值化和形态学操作
    2. 改进对比度增强方法
    3. 保留原始解剖结构信息
    """
    
    # 获取像素数组
    img_arr = dcm.pixel_array.astype(np.float32)
    
    # 窗宽窗位处理（如果存在）
    if 'WindowWidth' in dcm:
        ww = float(dcm.WindowWidth) if hasattr(dcm.WindowWidth, '__len__') else dcm.WindowWidth
        wl = float(dcm.WindowCenter) if hasattr(dcm.WindowCenter, '__len__') else dcm.WindowCenter
    else:
        # 对于X光图像的默认窗宽窗位
        ww, wl = 2048, 1024
    
    # 应用窗宽窗位变换
    min_val = wl - ww / 2
    max_val = wl + ww / 2
    img_arr = np.clip(img_arr, min_val, max_val)
    img_arr = (img_arr - min_val) / (max_val - min_val)
    img_arr = (img_arr * 255).astype(np.uint8)
    
    # 直方图均衡化增强对比度
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrast_enhanced = clahe.apply(img_arr)
    
    # 不进行二值化处理，保留灰度信息用于病理识别
    processed_img = contrast_enhanced
    
    # 如果图像尺寸较大，进行适当的裁剪以聚焦胸部区域
    h, w = processed_img.shape
    if h > 200 and w > 200:
        # 裁剪边缘噪声区域，保留中心主要区域
        crop_h = int(0.1 * h)
        crop_w = int(0.1 * w)
        cropped = processed_img[crop_h: h-crop_h, crop_w: w-crop_w]
    else:
        cropped = processed_img
    
    # 调整到目标尺寸
    def medical_resize(img, target_size=224):
        """医学图像缩放策略，保持长宽比"""
        h, w = img.shape
        if h > w:
            new_h = target_size
            new_w = int(w * target_size / h)
        else:
            new_w = target_size
            new_h = int(h * target_size / w)
        
        # 先按比例缩放到合适尺寸
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        
        # 创建目标尺寸的画布并居中放置图像
        canvas = np.zeros((target_size, target_size), dtype=np.uint8)
        start_h = (target_size - new_h) // 2
        start_w = (target_size - new_w) // 2
        canvas[start_h:start_h+new_h, start_w:start_w+new_w] = resized
        
        return canvas
    
    resized = medical_resize(cropped)
    
    # 最终的对比度增强
    clahe_final = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    final_image = clahe_final.apply(resized)

    # 数据增强：轻微旋转和翻转（训练时可用，推理时关闭）
    # if augment and np.random.rand() > 0.5:
    #     angle = np.random.uniform(-5, 5)
    #     M = cv2.getRotationMatrix2D((112, 112), angle, 1)
    #     final_image = cv2.warpAffine(final_image, M, (224, 224), borderMode=cv2.BORDER_REFLECT)

    # 图像预处理变换
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),  
        transforms.Normalize([0.5], [0.5])  # 单通道标准化
    ])
    
    # 将numpy数组转换为HWC格式（如果需要）
    if len(final_image.shape) == 2:
        final_image = np.stack([final_image] * 3, axis=-1)  # 扩展到3通道
    elif final_image.shape[-1] == 1:
        final_image = np.concatenate([final_image] * 3, axis=-1)  # 扩展到3通道
    
    tensor_img = transform(final_image)

    return tensor_img


def api_encode(data, labelvocab, config):

    labelvocab.add_label('life')
    labelvocab.add_label('death')

    tokenizer = BertTokenizer.from_pretrained(config.bert_name)     #使用VPN全局模式，否则连接不到huggingface

    ''' 对读入的data进行预处理 '''
    ids, encoded_tabulars, encoded_texts, encoded_imgs, encoded_labels = [], [], [], [], []
    for line in tqdm(data, desc='--------- [Encoding]'):
        id, tabular, text, img, label = line

        ids.append(id)
        encoded_tabulars.append(tabular)
        
        text.replace('#', '')
        tokens = tokenizer.encode(text, add_special_tokens = False, truncation = True, max_length = 512)
        
        encoded_texts.append(tokens)
        if config.img_encode == 1:
            encoded_imgs.append(encode_dicom(img))
        elif config.img_encode == 2:
            encoded_imgs.append(encode_dicom_new(img))
        
        encoded_labels.append(labelvocab.label_to_id(label))

    return ids, encoded_tabulars, encoded_texts, encoded_imgs, encoded_labels

#辅助函数，用于可视化对比
def visualize_processing(original_dcm, processed_tensor = None):
    """
    可视化原始图像和处理后图像的对比
    """
    import matplotlib.pyplot as plt
    
    # 获取原始像素数据
    original_img = original_dcm.pixel_array.astype(np.float32)
    if 'WindowWidth' in original_dcm:
        ww = float(original_dcm.WindowWidth) if hasattr(original_dcm.WindowWidth, '__len__') else original_dcm.WindowWidth
        wl = float(original_dcm.WindowCenter) if hasattr(original_dcm.WindowCenter, '__len__') else original_dcm.WindowCenter
    else:
        ww, wl = 2048, 1024
    
    min_val = wl - ww / 2
    max_val = wl + ww / 2
    original_normalized = np.clip((original_img - min_val) / (max_val - min_val), 0, 1)
    
    # 处理后的图像
    processed_img = encode_dicom(original_dcm)
    
    # 反标准化以便显示
    processed_display = (processed_img[0].numpy() * 0.5 + 0.5) * 255
    processed_display = np.clip(processed_display, 0, 255).astype(np.uint8)
    
    # 显示对比
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    axes[0].imshow(original_normalized, cmap='gray')
    axes[0].set_title('Original DICOM')
    axes[0].axis('off')
    
    axes[1].imshow(processed_display, cmap='gray')
    axes[1].set_title('Processed Image')
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.show()

# 使用示例
"""
# 假设有一个dcm对象
# processed_tensor = encode_dicom(your_dcm_object)
# visualize_processing(your_dcm_object, processed_tensor)
"""
'''
使用一个示例DICOM文件来测试和可视化处理效果，确保预处理步骤正确地增强了图像的对比度并保留了重要的解剖结构信息。

'''
# img_path = r'F:\ARDS\mimic_cxr_data\physionet.org\files\mimic-cxr\2.1.0\all\train\cxr_imgs\0a4c563d-95f5cbfc-f9c1818b-74a0626e-cfe01aec.dcm'
# img = dicom.dcmread(img_path)
# visualize_processing(img)