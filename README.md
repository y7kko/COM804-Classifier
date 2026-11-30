# Trabalho de Machine Learning
## Visão geral
Projeto final para a disciplina **COM804 - Aprendizado de Máquina**, ofertada pelo **Programa de Pós-Graduação em Ciência da Computação - UFSM**. O repositório implementa abordagem com CNN e Random Forest para classificação de eventos sonoros, no qual utilizou-se o conjunto de dados [urbansound8k](https://urbansounddataset.weebly.com/urbansound8k.html) [1]. O modelo utilizado reproduz arquitetura CNN10, proposta por Kong *et.al* [3], em que a melhor variante do modelo obteve acurácia média de 70.98% (10-fold-acc).

## Descrição do repositório
- `ykk/`: implementa módulo auxiliar para acesso ao dataset, feature extraction e demais códigos de processamento de sinais.
- `notebooks/`: apresenta jupyter notebooks utilizados para treino nas plataformas Kaggle e Colab. Em que: 
  - abreviação `10c` informa que o notebook é referente ao problema multiclasse(problema original)
  - abreviação `2c` informa que o notebook se refere ao problema de classificação binária
  - `-cnn` e `rf` representam, respectivamente, abordagem utilizando redes neurais convolucionais e random forest classifier.
- `results/`: apresenta resultados finais de treino (arquivos `.h5`), backups do optuna (`.db` e `sampler.pkl`).
- `scripts/`: implementa *scripts* de análise exploratória, teste e plots finais(sufixo `_results`)
- `figs/` e `plots/`: Figuras e plots.


## Referências e leitura auxiliar

[1] Salamon, J., Jacoby, C., & Bello, J. P. (2014). A Dataset and Taxonomy for Urban Sound Research [Conference paper]. 22nd ACM International Conference on Multimedia (ACM-MM’14), 1041–1044.

[2] Salamon, J., & Bello, J. P. (2017). Deep Convolutional Neural Networks and Data Augmentation for Environmental Sound Classification. IEEE Signal Processing Letters, 24(3), 279–283. https://doi.org/10.1109/LSP.2017.2657381

[3] Kong, Q., Cao, Y., Iqbal, T., Wang, Y., Wang, W., & Plumbley, M. D. (2020). PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition. IEEE/ACM Transactions on Audio, Speech, and Language Processing, 28, 2880–2894. https://doi.org/10.1109/TASLP.2020.3030497

[4] Park, D. S., Chan, W., Zhang, Y., Chiu, C.-C., Zoph, B., Cubuk, E. D., & Le, Q. V. (2019). SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition [Conference paper]. Interspeech 2019, 2613–2617. https://doi.org/10.21437/interspeech.2019-2680

[5] Jordal, I. (n.d.). Audiomentations. https://doi.org/10.5281/zenodo.10202830

[6] Piczak, K. J. (2015). Environmental sound classification with convolutional neural networks [Conference paper]. 2015 IEEE 25th International Workshop on Machine Learning for Signal Processing (MLSP), 1–6. https://doi.org/10.1109/MLSP.2015.7324337

[7] Hershey, S., Chaudhuri, S., Ellis, D. P. W., Gemmeke, J. F., Jansen, A., Moore, R. C., Plakal, M., Platt, D., Saurous, R. A., Seybold, B., Slaney, M., Weiss, R. J., & Wilson, K. (2017). CNN architectures for large-scale audio classification [Conference paper]. 2017 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), 131–135. https://doi.org/10.1109/ICASSP.2017.7952132

[8] Paissan, F., Ancilotto, A., Brutti, A., & Farella, E. (2022). Scalable Neural Architectures for End-to-End Environmental Sound Classification. 2022 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP).

[9] Guzhov, A., Raue, F., Hees, J., & Dengel, A. (2021). ESResNet: Environmental Sound Classification Based on Visual Domain Models [Conference paper]. 2020 25th International Conference on Pattern Recognition (ICPR), 4933–4940. https://doi.org/10.1109/ICPR48806.2021.9413035

[10] Simonyan, K., & Zisserman, A. (2015). Very Deep Convolutional Networks for Large-Scale Image Recognition. 3rd International Conference on Learning Representations (ICLR 2015). https://arxiv.org/abs/1409.1556
