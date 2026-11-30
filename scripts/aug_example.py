
#%%
import ykk
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from ykk.neuralnet import urban8k
import seaborn as sns
ykk.utils.configure()
from tqdm import tqdm
from ykk import dsp
from torchaudio import transforms
from torchaudio import functional as tF
import torch.nn as nn
import torch
#%%
dataset_un = urban8k(augmentation=False)
dataset_au = urban8k(augmentation=True)
fs = 44100
transform = nn.Sequential(
    transforms.MelSpectrogram(fs,n_fft=1024,hop_length=1024,n_mels=64,),
    transforms.AmplitudeToDB(stype="power", top_db=80)
)
torch.manual_seed(42)
# ^ não funciona, apenas rode até dar um resultado legal
for d in [dataset_au,dataset_un]:
    d.set_transform(transform)

idx = 7
signal = dataset_un[idx][0]
signal_au = dataset_au[idx][0]
# plt.imshow(signal_au.squeeze())
#%%
# plt.figure(figsize=(15,3))
plt.subplot(211)
plt.imshow(signal.squeeze())
plt.gca().set_axis_off()
plt.title('Original')
plt.subplot(212)
plt.imshow(signal_au.squeeze())
plt.gca().set_axis_off()
plt.title('Data augmentation')
plt.tight_layout()
plt.savefig('plots/spectrogram_example.pdf',transparent=True)
# plt.gcf().supylabel('Frequência')
# plt.gcf().supxlabel('Tempo')
