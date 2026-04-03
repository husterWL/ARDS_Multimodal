from tqdm import tqdm


def api_decode(outputs, labelvocab):
    formated_outputs = ['guid,tag']
    for guid, label in tqdm(outputs, desc='----- [Decoding]'):
        formated_outputs.append((str(guid) + ',' + labelvocab.id_to_label(label)))
    return formated_outputs