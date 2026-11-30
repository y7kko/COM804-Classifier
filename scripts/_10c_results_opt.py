#%%
import optuna
import pandas as pd
import optuna.visualization.matplotlib as vis
import matplotlib.pyplot as plt
#%%
path = r"results/OPTUNA_study_lr_dropout_layersize_091126.db"
storage=f"sqlite:///{path}"

#%%
summaries = optuna.get_all_study_summaries(storage)

# Carrega o Study real
study = optuna.load_study(
    study_name=summaries[0].study_name,
    storage=storage
)

# Acessa os trials
for t in study.trials:
    print(t.number, t.value, t.params, t.state)
#%%
df = pd.DataFrame([
    {"trial": t.number, "value": t.value, **t.params}
    for t in study.trials
])
#%%

ax= vis.plot_optimization_history(study,target_name='acc')
ax.set_title('')
ax.grid(color='gray')
fig=plt.gcf()
fig.set_size_inches(7,2.5)
fig.tight_layout()
plt.savefig('plots/OPTUNA_history.pdf',transparent=True)
#%%
ax = vis.plot_param_importances(study,target_name='acc')
fig=plt.gcf()
fig.set_size_inches(7,2.5)
ax.set_title('',loc='left')
fig.tight_layout()
plt.savefig('plots/OPTUNA_importances.pdf',transparent=True)
#%%
vis.plot_slice(study)
#%%
axs= vis.plot_contour(study,target_name='acc')
sc=1.3
fig =plt.gcf()
fig.set_size_inches(9*sc,5*sc)
fig.suptitle('')

axs[-1][-1].tick_params('x',which='both',rotation=45)

plt.savefig('plots/OPTUNA_contour.pdf',transparent=True)
#%%
print("Best value:", study.best_value)
print("Best params:", study.best_params)
#%%
f'{0.000414989360223493:.2E}'
