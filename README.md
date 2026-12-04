# tela-colab

Notebook para testar o [tela](https://github.com/sfumato-ai/tela) (MiniMax-H3 em C++/CUDA) no Google Colab, na configuração mais rápida.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cassiomc1/tela-colab/blob/main/tela_colab.ipynb)

- GPU: **L4** (pesos INT4/W4A8) ou **G4 / RTX PRO 6000** (NVFP4). T4, A100 e H100 não são suportadas pelo binário.
- Velocidade: Spark sparse attention + TeaCache, download com `hf_xet`.

## MCP + REST (célula 7) — para qualquer agente

Sobe `mcp_server.py` atrás de um túnel Cloudflare com token e imprime a configuração pronta para vários clientes (Claude Code/Desktop, Codex, Gemini CLI, Cursor/Cline/VS Code, `mcp-remote` para clientes só-stdio, variáveis de ambiente e `curl`). A mesma lista fica em `GET <url>/connect?token=…`.

| Acesso | Endpoint |
|---|---|
| MCP streamable HTTP | `<url>/mcp` |
| REST (agentes sem MCP) | `GET <url>/api/tools` · `POST <url>/api/<ferramenta>` com JSON dos argumentos |
| Arquivos | `GET <url>/files/<nome>?token=…` · `PUT <url>/files/<nome>` (upload bruto) |
| Saúde | `GET <url>/health` |

Auth: `Authorization: Bearer <token>`, `X-API-Key: <token>` ou `?token=`.

Ferramentas: `generate_image`, `generate_video`, `merge_videos` (assíncronas: retornam `job_id`, consulte com `get_job`), `list_jobs`, `add_audio`, `upload_file` (base64), `upload_url`, `list_files`, `status`, `free_vram`. O servidor manda instruções de uso no `initialize` do MCP e em `GET /api/tools`.

URL fixa: defina nos Secrets do Colab `CF_TUNNEL_TOKEN` (túnel nomeado da Cloudflare) e `TELA_PUBLIC_URL`; `TELA_MCP_TOKEN` fixa o token.

```bash
curl -s -X POST "$TELA_URL/api/generate_image" -H "Authorization: Bearer $TELA_TOKEN" \
  -H 'Content-Type: application/json' -d '{"prompt":"a red apple character, 3D cartoon"}'
curl -s -X POST "$TELA_URL/api/get_job" -H "Authorization: Bearer $TELA_TOKEN" -d '{"job_id":"<id>"}'
```
