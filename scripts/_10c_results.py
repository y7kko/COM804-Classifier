#%%
import numpy as np
import matplotlib.pyplot as plt
import h5py
import ykk
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay


classes = ['Ar-cond.', 'Buzina', 'Crianças',
           'Latido', 'Perfur.', 'Motor',
           'Tiro', 'Martelo', 'Sirene', 'Música']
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
bsl_data = load_hdf5_to_arrays('results/baseline_training_results.h5')
opt_data = load_hdf5_to_arrays('results/tuned_training_results.h5')
rnf_data = load_hdf5_to_arrays('results/rforest_training_results.h5')
#%%
def accum_predictions(data):
    all_true,all_preds=[],[]
    for fold in data:
        all_true.append(fold['test_true'])
        all_preds.append(fold['test_pred'])
    all_true = np.concat(all_true)
    all_preds = np.concat(all_preds)
    return all_true,all_preds


sc=1.5
fig,axs=plt.subplots(1,3,figsize=(6*sc,3*sc),sharey=True)
bsl_cm = confusion_matrix(*accum_predictions(bsl_data))
disp = ConfusionMatrixDisplay(confusion_matrix=bsl_cm,display_labels=classes)
disp.plot(ax=axs[0],cmap=plt.cm.Blues,colorbar=False)
axs[0].set_title("Baseline")


# plt.figure()
opt_cm = confusion_matrix(*accum_predictions(opt_data))
disp = ConfusionMatrixDisplay(confusion_matrix=opt_cm,display_labels=classes)
disp.plot(cmap=plt.cm.Blues,ax=axs[1],colorbar=False)
axs[1].set_title("Otimizado")
axs[1].set_ylabel('')
# plt.gca().tick_params('x',rotation=90)
rnf_cm = confusion_matrix(*accum_predictions(rnf_data))
disp = ConfusionMatrixDisplay(confusion_matrix=rnf_cm,display_labels=classes)
disp.plot(cmap=plt.cm.Blues,colorbar=False,ax=axs[2])
axs[2].set_title("Random Forest")
axs[2].set_ylabel('')

for ax in axs:
    ax.tick_params('x',rotation=90)
    ax.set_xlabel('Predição')
    ax.set_ylabel('Verdadeiro')
plt.tight_layout()
plt.savefig('plots/multiclass_confusion.pdf',transparent=True)
#%%
sc=.75
plt.figure(figsize=(2*sc,3*sc))
disp = ConfusionMatrixDisplay(confusion_matrix=opt_cm-bsl_cm,display_labels=classes)
disp.plot(cmap='coolwarm_r',colorbar=False,text_kw={'color':'black'})
plt.gca().tick_params('x',rotation=90)
plt.title('Confusão: otimizado − baseline')
plt.xlabel('Predição')
plt.ylabel('Verdadeiro')
plt.tight_layout()
plt.savefig('plots/multiclass_delta_confusion.pdf',transparent=True)

#%%
import seaborn as sns
import pandas as pd
bsl_acc = np.asarray(list(_d['test_acc'] for _d in bsl_data))
opt_acc = np.asarray(list(_d['test_acc'] for _d in opt_data))
rnf_acc = np.asarray(list(_d['test_acc'] for _d in rnf_data))
df_accs = pd.DataFrame(np.asarray([bsl_acc,opt_acc,rnf_acc]).T*100,
                       columns=['Baseline','Otimizado','RF'])

sc= 1
plt.figure(figsize=(7*sc,3*sc))
sns.boxplot(data=df_accs,showmeans=True,orient="h",
            meanprops=dict(marker="D", markerfacecolor="red",
                           markeredgecolor="red", markersize=6))

# plt.legend()
xtk = plt.xticks()
plt.xticks(xtk[0],[f'{tick:.0f} %' for tick in xtk[0]])
# plt.tick_params('y',rotation=90)
for label in plt.gca().get_yticklabels():
    label.set_ha('right')
    label.set_va('center')

plt.grid()
plt.xlabel('Acurácia')
plt.tight_layout()
plt.savefig('plots/multiclass_acc_boxplot.pdf',transparent=True)

#%%
opt_acc.mean()*100
#%%
#%%
rf_acc = np.load('results/gridsearch_acc.npy')
estimators = [100, 200, 300]
depth = [None, 10, 20]
spl_split = [2, 5]

for i, n_estimators in enumerate(estimators):
        for j, max_depth in enumerate(depth):
            for k, min_samples in enumerate(spl_split):
                acc = rf_acc[i,j,k]

#%%
depth_labels = ['None', '10', '20']
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for i, n_estimators in enumerate(estimators):
    for k, min_samples in enumerate(spl_split):
        axes[i].plot(depth_labels, rf_acc[i, :, k], marker='o', label=f'min_samples_split={min_samples}')
    axes[i].set_title(f'n_estimators={n_estimators}')
    axes[i].set_xlabel('max_depth')
    axes[i].set_ylabel('Accuracy')
    axes[i].legend()
    axes[i].grid(True)
plt.tight_layout()
plt.savefig('plots/RF_Opt.pdf',transparent=True)

