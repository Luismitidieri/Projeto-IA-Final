# Classificação de E-Waste com Redes Neurais Convolucionais

Trabalho final da disciplina de Inteligência Artificial — UNIFESP  
**Aluno:** Luís Felipe Salgado Mitidieri 
**RA:** 158555

---

## Descrição

Classificação automática de resíduos eletrônicos (e-waste) em 18 categorias utilizando CNNs e Transfer Learning, alinhado à ODS 12 da ONU consumo e produção responsáveis.

## Dataset

**E-Waste Vision 18** — 27.560 imagens, 18 classes  
https://www.kaggle.com/datasets/harshadsgore/e-waste-image-classification-dataset-18-classes

## Modelos

| Modelo | Acurácia | Tempo |
|---|---|---|
| CNN Baseline | 75,78% | 322,9 min |
| MobileNetV2 | 91,89% | 112,7 min |
| ResNet50 | 27,00% | 535,7 min |

## Como rodar

```bash
pip install tensorflow scikit-learn matplotlib seaborn
python modelo1_cnn_baseline.py
python modelo2_mobilenet.py
python modelo3_resnet50.py
python comparacao_final.py
```

> Altere `DATA_PATH` em cada arquivo para o caminho local do dataset.

## Ambiente

- Python 3.9
- TensorFlow 2.20.0
- MacBook Air M4 Apple(sem GPU)
