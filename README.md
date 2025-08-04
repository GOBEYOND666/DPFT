# DPFT: A dual-phase transformer with pre-training and structurally optimized fine-tuning for encrypted traffic classification


**Note:**
- ⭐ **Please leave a <font color='orange'>STAR</font> if you like this project!** ⭐
- If you find any <font color='red'>incorrect</font> / <font color='red'>inappropriate</font> / <font color='red'>outdated</font> content, please kindly consider opening an issue or a PR. 

**The repository of DPFT, a network traffic classification model on encrypted traffic.**

This work falls within the domains of deep learning, Transformer-based architectures, and soft computing methods for network security applications. The proposed DPFT framework addresses critical challenges in encrypted traffic classification, including payload obfuscation, class imbalance, and poor generalization across heterogeneous and multi-task environments. By integrating pre-training with self-supervised tasks and structurally optimized fine-tuning modules, the method offers a lightweight and robust solution with strong adaptability and practical relevance. Experimental results on multiple benchmark datasets demonstrate that DPFT consistently outperforms existing state-of-the-art methods in classification accuracy and generalization capability.


Note: this code is based on [UER-py](https://github.com/dbiir/UER-py). Many thanks to the authors.
<br/>

Table of Contents
=================
  * [Requirements](#requirements)
  * [Datasets](#datasets)
  * [Using DPFT](#using-et-bert)
  * [Acknowledgement](#Acknowledgement)
<br/>

## Requirements
* Python >= 3.6
* CUDA: 12.4
* torch == 1.10
* six >= 1.12.0
* scikit_learn == 1.3.0
* scapy == 2.4.4
* numpy == 1.24.4
* Pandas == 2.0.3
* flowcontainer == 7.4
* shutil, random, json, pickle, binascii
* argparse
* packaging
* tshark
* [SplitCap](https://www.netresec.com/?page=SplitCap)
* For the mixed precision training you will need apex from NVIDIA
* For the pre-trained model conversion (related with TensorFlow) you will need TensorFlow
* For the tokenization with wordpiece model you will need [WordPiece](https://github.com/huggingface/tokenizers)
* For the use of CRF in sequence labeling downstream task you will need [pytorch-crf](https://github.com/kmkurn/pytorch-crf)
<br/>

## Datasets
Please refer to [this repo](https://github.com/linwhitehat/ET-BERT.git) for dataset download. Only [a small amount of dataset](https://drive.google.com/file/d/1Lrz8RnFYdhGPcSgAkCKLnjZI1jjrGLEJ/view?usp=drive_link) is provided for testing.



<br/>

## Using DPFT
You can now use DPFT directly through the pre-trained [model](https://drive.google.com/file/d/1hfJSlhEMqOzx2NcwLubS2V6Vy-usCd__/view?usp=drive_link) or download via:
```
wget -O pretrained_model.bin https://drive.google.com/file/d/1hfJSlhEMqOzx2NcwLubS2V6Vy-usCd__/view?usp=drive_link
```

After obtaining the pre-trained model, DPFT could be applied to the spetic task by fine-tuning at packet-level with labeled network traffic:
```
python3 fine-tuning/fine-tuning.py --pretrained_model_path models\pretrained_model.bin \
                                   --vocab_path models/encryptd_vocab.txt \
                                   --train_path datasets/VPN/ISCX-VPN_app/train_dataset.tsv \
                                   --dev_path datasets/VPN/ISCX-VPN_app/valid_dataset.tsv \
                                   --test_path datasets/VPN/ISCX-VPN_app/test_dataset.tsv \
                                   --epochs_num 15 --batch_size 32 --embedding word pos \
                                   --encoder transformer --mask fully_visible \
                                   --seq_length 128 --learning_rate 2e-5
                                   
```
The default path of the fine-tuned classifier model is `models/finetuned_model.bin`.
<br/>



## Acknowledgement
This code is built on [ET-BERT](https://github.com/linwhitehat/ET-BERT.git). Great thanks to them!
