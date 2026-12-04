# tela-colab

Notebook para testar o [tela](https://github.com/sfumato-ai/tela) (MiniMax-H3 em C++/CUDA) no Google Colab, na configuração mais rápida.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cassiomc1/tela-colab/blob/main/tela_colab.ipynb)

- GPU: **L4** (pesos INT4/W4A8) ou **G4 / RTX PRO 6000** (NVFP4). T4, A100 e H100 não são suportadas pelo binário.
- Velocidade: Spark sparse attention + TeaCache, download com `hf_transfer`.
