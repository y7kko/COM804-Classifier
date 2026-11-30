#%%
import numpy as np
import matplotlib.pyplot as plt
import h5py
import ykk
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay


classes = ['Não mecânico','Mecânico']
#%%
def load_hdf5_to_arrays(fname):
    out = []
    with h5py.File(fname, 'r') as f:
        for idx in range(1,11):
            group = f[f'fold_{idx}']
            fold_data = {}
            for key, d in group.items():
                arr = d[()]
                if np.isscalar(arr) or arr.shape == ():
                    arr = np.asarray(arr)
                fold_data[key] = arr
            out.append(fold_data)
    return out

#%%
bsl_data = load_hdf5_to_arrays('results/binary_training_results.h5')
#%%
def accum_predictions(data):
    all_true,all_preds=[],[]
    for fold in data:
        all_true.append(fold['test_true'])
        all_preds.append(fold['test_pred'])
    all_true = np.concat(all_true)
    all_preds = np.concat(all_preds)
    return all_true,all_preds

#%%
sc=.25
plt.figure(figsize=(2*sc,3*sc))
bsl_cm = confusion_matrix(*accum_predictions(bsl_data))
disp = ConfusionMatrixDisplay(confusion_matrix=bsl_cm,display_labels=classes)
disp.plot(cmap='winter',colorbar=False,im_kw={'vmin':0},text_kw={'color':'black'})
# plt.gca().tick_params('x',rotation=90)
# plt.title('Confusão: otimizado − baseline')
plt.xlabel('Predição')
plt.ylabel('Verdadeiro')
plt.tight_layout()
plt.savefig('plots/binary_confusion.pdf',transparent=True)

#%%

bsl_data[0].keys()
#%%
import seaborn as sns
import pandas as pd
bsl_acc = np.asarray(list(_d['test_f1'] for _d in bsl_data))
df_accs = pd.DataFrame(np.atleast_2d(bsl_acc).T,
                       columns=['Resultado'])

sc= .7
plt.figure(figsize=(7*sc,3*sc))
sns.boxplot(data=df_accs,showmeans=True,orient="h",
            meanprops=dict(marker="D", markerfacecolor="red",
                           markeredgecolor="red", markersize=6))

# plt.legend()
# xtk = plt.xticks()
# plt.xticks(xtk[0],[f'{tick:.0f} %' for tick in xtk[0]])
plt.tick_params('y',rotation=90)
for label in plt.gca().get_yticklabels():
    label.set_ha('right')
    label.set_va('center')

plt.yticks([])
plt.grid()
plt.xlabel('F1-Macro')
plt.tight_layout()
plt.savefig('plots/binary_f1_boxplot.pdf',transparent=True)

#%%
opt_acc.mean()*100
#%%

