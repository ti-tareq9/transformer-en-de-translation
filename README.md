\# Transformer-Based English-to-German Neural Machine Translation



A Transformer-based Neural Machine Translation (NMT) system implemented in PyTorch for translating English sentences into German.



\## Overview



This project implements the Transformer architecture proposed in the paper:



\*\*"Attention Is All You Need"\*\* by Vaswani et al.



The model is trained on the WMT News Commentary English-German dataset and performs sequence-to-sequence translation using an encoder-decoder Transformer architecture.



\## Features



\* Transformer Encoder-Decoder Architecture

\* Positional Encoding

\* Custom Vocabulary Construction

\* PyTorch Dataset and DataLoader Pipeline

\* GPU Training with CUDA

\* Model Checkpoint Saving

\* Training and Validation Monitoring

\* Interactive Translation Interface

\* Loss Curve Visualization



\## Project Structure



```text

transformer-en-de-translation/

│

├── train.py

├── translate.py

├── evaluate.py

├── save\_vocab\_only.py

├── config.py

├── README.md

├── requirements.txt

│

├── checkpoints/

│   ├── best\_transformer.pt

│   ├── src\_vocab.pkl

│   └── tgt\_vocab.pkl

│

├── results/

│   └── loss\_curve.png

│

├── data/

│   ├── news-commentary-v9.de-en.en

│   └── news-commentary-v9.de-en.de

│

└── src/

&#x20;   ├── \_\_init\_\_.py

&#x20;   ├── dataset.py

&#x20;   ├── model.py

&#x20;   ├── tokenizer.py

&#x20;   └── utils.py

```



\## Dataset



Dataset: WMT News Commentary English-German



The dataset contains parallel English-German sentence pairs used for training neural machine translation systems.



\## Model Configuration



| Parameter               | Value  |

| ----------------------- | ------ |

| d\_model                 | 256    |

| Attention Heads         | 4      |

| Encoder Layers          | 3      |

| Decoder Layers          | 3      |

| Feed Forward Dimension  | 1024   |

| Dropout                 | 0.1    |

| Batch Size              | 16     |

| Maximum Sequence Length | 50     |

| Training Sentences      | 50,000 |



\## Training



Run:



```bash

python train.py

```



Example output:



```text

Using device: cuda

Loaded sentence pairs: 50000



Epoch 1/10 | Train Loss: 6.8937 | Val Loss: 6.4986

...

Epoch 10/10 | Train Loss: 5.0097 | Val Loss: 5.8237



Training finished.

Best validation loss: 5.8237

```



\## Translation



Run:



```bash

python translate.py

```



Example:



```text

Enter English sentence:



I am a student.



German:

ich bin ein student .

```



\## Results



Training successfully converged:



\* Initial Validation Loss: 6.4986

\* Final Validation Loss: 5.8237



The best model checkpoint is automatically stored in:



```text

checkpoints/best\_transformer.pt

```



Training curves are stored in:



```text

results/loss\_curve.png

```



\## Technologies Used



\* Python

\* PyTorch

\* CUDA

\* NumPy

\* Matplotlib



\## Future Improvements



\* Train on larger datasets

\* BLEU score evaluation

\* Beam Search decoding

\* Attention visualization

\* Byte Pair Encoding (BPE)

\* SentencePiece tokenization

\* Streamlit web interface

\* Docker deployment



\## Author



Tohidul Islam Tareq



B.Sc. Artificial Intelligence



Technische Hochschule Ingolstadt (THI)



