# tela-colab

Notebook para testar o [tela](https://github.com/sfumato-ai/tela) (MiniMax-H3 em C++/CUDA) no Google Colab, na configuração mais rápida.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cassiomc1/tela-colab/blob/main/tela_colab.ipynb)

- GPU: **L4** (pesos INT4/W4A8) ou **G4 / RTX PRO 6000** (NVFP4). T4, A100 e H100 não são suportadas pelo binário.
- Velocidade: Spark sparse attention + TeaCache, download com `hf_xet`.

## MCP (célula 7)

Sobe `mcp_server.py` + túnel Cloudflare com token. Ferramentas: `generate_image`, `generate_video`, `merge_videos` (assíncronas: retornam `job_id`, consulte com `get_job`), `list_jobs`, `add_audio`, `upload_file`, `list_files`, `status`, `free_vram`. A célula imprime o comando `claude mcp add ...` para conectar.
