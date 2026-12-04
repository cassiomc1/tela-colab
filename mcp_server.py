"""Servidor MCP para o tela (MiniMax-H3) rodando no Colab.

Ferramentas: gerar imagem, gerar vídeo (texto→vídeo, imagem→vídeo, primeiro/último quadro),
mesclar vídeos, adicionar áudio, listar/baixar arquivos e liberar VRAM.
Mantém um `tela serve` quente por checkpoint (imagem ou vídeo) e troca quando preciso.
Acesso protegido por token: header `Authorization: Bearer <TOKEN>` (ou `X-API-Key: <TOKEN>`, ou `?token=`).

Genérico para qualquer agente:
  - MCP (streamable HTTP) em  <URL>/mcp           — Claude, Codex, Gemini CLI, Cursor, Cline, VS Code...
  - REST/JSON em               <URL>/api/<ferramenta> — agentes sem MCP (curl, scripts, LangChain...)
      GET  /api/tools                  lista ferramentas e o JSON Schema dos argumentos
      POST /api/<ferramenta>  {args}   chama a ferramenta, responde o mesmo JSON do MCP
  - Arquivos: GET <URL>/files/<nome>?token=…  (download) · PUT <URL>/files/<nome> (upload bruto)
  - GET <URL>/connect  devolve URL e exemplos de configuração para vários clientes.
"""
import base64, json, os, secrets, shutil, subprocess, threading, time, urllib.request, uuid
from pathlib import Path

import uvicorn
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse
from starlette.routing import Route

QUANT = os.environ.get("QUANT", "int4")
DIT_Q = os.environ.get("DIT_Q", "w4a8")
OUT = Path(os.environ.get("TELA_MCP_OUT", "/content/tela-mcp"))
OUT.mkdir(parents=True, exist_ok=True)
TOKEN = os.environ.get("TELA_MCP_TOKEN") or secrets.token_urlsafe(24)
PUBLIC_URL = os.environ.get("TELA_MCP_PUBLIC_URL", "")  # preenchido pelo notebook
PORT = int(os.environ.get("TELA_MCP_PORT", "8000"))
SERVE_PORT = 8765

KNOTS_25 = "1.0,0.986,0.972,0.957,0.940,0.923,0.905,0.885,0.864,0.842,0.818,0.792,0.765,0.735,0.702,0.667,0.628,0.585,0.538,0.486,0.429,0.364,0.290,0.207,0.111,0.0"
PROFILES = {
    "image": ["--checkpoint", f"minimax-h3-image-{QUANT}.safetensors", "--quant", f"dit={DIT_Q}",
              "--lora", "none", "--image-vae", "auto"],
    "video": ["--checkpoint", f"minimax-h3-fl2va-{QUANT}.safetensors", "--quant", f"dit={DIT_Q}",
              "--quant", "vae-video-dec=int8", "--spark", "on", "--spark-topk", "0.15", "--spark-warmup", "0.12",
              "--step-cache", "tea", "--step-cache-thresh", "0.30", "--lora", "none", "--sampler", "euler",
              "--cfg", "1.0", "--shift", "6/3", "--knots", KNOTS_25],
}

_serve = {"proc": None, "profile": None}


def _health():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{SERVE_PORT}/health", timeout=2) as r:
            return json.load(r)
    except Exception:
        return None


def _ensure_serve(profile: str):
    """Sobe (ou troca) o `tela serve` com o checkpoint do perfil pedido."""
    if _serve["profile"] == profile and _serve["proc"] and _serve["proc"].poll() is None and _health():
        return
    if _serve["proc"] and _serve["proc"].poll() is None:
        _serve["proc"].terminate()
        try:
            _serve["proc"].wait(30)
        except subprocess.TimeoutExpired:
            _serve["proc"].kill()
    log = open(OUT / f"serve-{profile}.log", "a")
    _serve["proc"] = subprocess.Popen(
        ["tela", "serve", *PROFILES[profile], "--listen", f"127.0.0.1:{SERVE_PORT}"],
        stdout=log, stderr=subprocess.STDOUT)
    _serve["profile"] = profile
    for _ in range(600):
        h = _health()
        if h and h.get("ready"):
            return
        if _serve["proc"].poll() is not None:
            raise RuntimeError(f"tela serve saiu; veja {OUT}/serve-{profile}.log")
        time.sleep(1)
    raise RuntimeError("tela serve não ficou pronto em 10 min")


def _render(profile: str, body: dict, cli_extra: list[str]) -> dict:
    """Renderiza pelo servidor quente; se a API recusar, cai para `tela render` (CLI)."""
    _ensure_serve(profile)
    req = urllib.request.Request(f"http://127.0.0.1:{SERVE_PORT}/render", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            res = json.load(r)
        if res.get("ok"):
            return res
        err = res
    except Exception as e:  # noqa: BLE001
        err = str(e)
    # fallback: CLI a frio (libera a GPU do serve antes)
    stop_serve()
    t = time.time()
    p = subprocess.run(["tela", "render", *PROFILES[profile], *cli_extra, "--preview", "off", "-o", body["out"]],
                       capture_output=True, text=True, env={**os.environ, "TELA_OVERWRITE": "1"})
    if p.returncode != 0:
        raise RuntimeError(f"serve: {err}\ncli: {p.stderr[-2000:]}")
    return {"ok": True, "out": body["out"], "wall_ms": (time.time() - t) * 1000, "via": "cli"}


def stop_serve():
    if _serve["proc"] and _serve["proc"].poll() is None:
        _serve["proc"].terminate()
        try:
            _serve["proc"].wait(30)
        except subprocess.TimeoutExpired:
            _serve["proc"].kill()
    _serve.update(proc=None, profile=None)


def _url(path: Path) -> str:
    return f"{PUBLIC_URL or f'http://127.0.0.1:{PORT}'}/files/{path.name}?token={TOKEN}"


def _resolve(name: str) -> Path:
    p = Path(name)
    p = p if p.is_absolute() else OUT / p
    if not p.exists():
        raise FileNotFoundError(f"arquivo não encontrado: {name}")
    return p


def _new(ext: str, prefix: str) -> Path:
    return OUT / f"{prefix}-{time.strftime('%H%M%S')}-{uuid.uuid4().hex[:6]}.{ext}"


JOBS: dict[str, dict] = {}
_gpu = threading.Lock()


def _job(kind: str, fn, *a) -> dict:
    """Roda o render numa thread (o túnel corta requisições > 100 s). Consulte com get_job."""
    jid = uuid.uuid4().hex[:8]
    JOBS[jid] = {"id": jid, "kind": kind, "state": "queued", "started": time.time()}

    def run():
        with _gpu:
            JOBS[jid]["state"] = "running"
            try:
                JOBS[jid].update(state="done", result=fn(*a))
            except Exception as e:  # noqa: BLE001
                JOBS[jid].update(state="error", error=str(e)[-3000:])
            JOBS[jid]["elapsed_s"] = round(time.time() - JOBS[jid]["started"], 1)

    threading.Thread(target=run, daemon=True).start()
    return {"job_id": jid, "state": "queued", "hint": "chame get_job(job_id) a cada ~30 s até state=done"}


INSTRUCOES = """Gera imagens e vídeos com MiniMax-H3 numa GPU do Google Colab.
Fluxo: (1) envie referências com upload_file (ou PUT /files/<nome>); (2) generate_image / generate_video / merge_videos
devolvem job_id na hora; (3) chame get_job(job_id) a cada ~30 s até state=done; (4) baixe result.url.
Uma GPU só: os jobs entram em fila e rodam um de cada vez. Use os nomes de arquivo devolvidos (campo file)
como ref_image / first_frame / last_frame. Vídeos: 24 fps, frames 8k+1 (73≈3 s, 121≈5 s, 241≈10 s, máximo).
Chame free_vram quando terminar."""

mcp = FastMCP("tela", instructions=INSTRUCOES,
              transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False))


def _generate_image(prompt: str, size: str = "1216x1664", seed: int = -1, ref_image: str = "") -> dict:
    """Gera uma imagem (PNG) com MiniMax-H3-Image. size: 'WxH' (ex. 1216x1664, 2432x3328, 3552x4736) ou '<n>mp'.
    ref_image: nome/caminho de uma imagem já enviada para usar como referência (<Picture 1> no prompt)."""
    out = _new("png", "img")
    body = {"prompt": prompt, "size": size, "seed": seed, "out": str(out)}
    cli = ["--prompt", prompt, "--size", size, "--seed", str(seed)]
    if ref_image:
        r = str(_resolve(ref_image))
        body["refs"] = [r]
        cli += ["--ref", r]
    res = _render("image", body, cli)
    return {"file": out.name, "url": _url(out), "stats": res}


def _generate_video(prompt: str, frames: int = 73, size: str = "736x1312", seed: int = -1, audio: str = "generate",
                   first_frame: str = "", last_frame: str = "") -> dict:
    """Gera vídeo MP4 com áudio (FL2VA, Spark+TeaCache). frames: 24 fps → 73≈3s, 121≈5s, 241≈10s.
    size: 736x1312 (vertical), 1312x736 (horizontal), 576x1024. audio: generate|none.
    first_frame/last_frame: nome de imagem já gerada/enviada (imagem→vídeo, transição, loop se iguais)."""
    out = _new("mp4", "vid")
    body = {"prompt": prompt, "size": size, "frames": frames, "seed": seed, "audio": audio, "out": str(out)}
    cli = ["--prompt", prompt, "--size", size, "--frames", str(frames), "--seed", str(seed), "--audio", audio]
    for key, val in (("first_frame", first_frame), ("last_frame", last_frame)):
        if val:
            body[key] = str(_resolve(val))
            cli += [f"--{key.replace('_', '-')}", body[key]]
    res = _render("video", body, cli)
    return {"file": out.name, "url": _url(out), "stats": res}


def _merge_videos(files: list[str], crossfade: float = 0.0) -> dict:
    """Junta vídeos na ordem dada num único MP4 (re-encode H.264/AAC). crossfade em segundos (0 = corte seco)."""
    paths = [_resolve(f) for f in files]
    out = _new("mp4", "merge")
    if crossfade <= 0:
        lst = OUT / f"{out.stem}.txt"
        lst.write_text("".join(f"file '{p}'\n" for p in paths))
        cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
               "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-c:a", "aac", str(out)]
    else:
        durs = [float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                               "-of", "csv=p=0", str(p)]).strip()) for p in paths]
        inputs = sum((["-i", str(p)] for p in paths), [])
        vf, af, off, v, a = [], [], 0.0, "[0:v]", "[0:a]"
        for i in range(1, len(paths)):
            off += durs[i - 1] - crossfade
            vf.append(f"{v}[{i}:v]xfade=transition=fade:duration={crossfade}:offset={off:.3f}[v{i}]")
            af.append(f"{a}[{i}:a]acrossfade=d={crossfade}[a{i}]")
            v, a = f"[v{i}]", f"[a{i}]"
        cmd = ["ffmpeg", "-y", *inputs, "-filter_complex", ";".join(vf + af), "-map", v, "-map", a,
               "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-c:a", "aac", str(out)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-2000:])
    return {"file": out.name, "url": _url(out)}


@mcp.tool()
def add_audio(video: str, audio: str, replace: bool = True) -> dict:
    """Coloca um áudio (arquivo enviado) num vídeo. replace=False mistura com o áudio original."""
    v, a = _resolve(video), _resolve(audio)
    out = _new("mp4", "audio")
    if replace:
        cmd = ["ffmpeg", "-y", "-i", str(v), "-i", str(a), "-map", "0:v", "-map", "1:a", "-c:v", "copy",
               "-c:a", "aac", "-shortest", str(out)]
    else:
        cmd = ["ffmpeg", "-y", "-i", str(v), "-i", str(a), "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=first[a]",
               "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", str(out)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr[-2000:])
    return {"file": out.name, "url": _url(out)}


@mcp.tool()
def generate_image(prompt: str, size: str = "1216x1664", seed: int = -1, ref_image: str = "") -> dict:
    """Inicia geração de imagem PNG (MiniMax-H3-Image). Retorna job_id; acompanhe com get_job.
    size: 'WxH' (1216x1664, 736x1312, 2432x3328, 3552x4736). ref_image: arquivo enviado, citado como <Picture 1>."""
    return _job("image", _generate_image, prompt, size, seed, ref_image)


@mcp.tool()
def generate_video(prompt: str, frames: int = 73, size: str = "736x1312", seed: int = -1, audio: str = "generate",
                   first_frame: str = "", last_frame: str = "") -> dict:
    """Inicia geração de vídeo MP4 com áudio (FL2VA). frames a 24 fps: 73≈3s, 121≈5s, 241≈10s.
    size: 736x1312 vertical, 1312x736 horizontal. first_frame/last_frame: imagem já gerada/enviada.
    Retorna job_id; acompanhe com get_job."""
    return _job("video", _generate_video, prompt, frames, size, seed, audio, first_frame, last_frame)


@mcp.tool()
def merge_videos(files: list[str], crossfade: float = 0.0) -> dict:
    """Inicia junção de vídeos na ordem dada (crossfade em s; 0 = corte seco). Retorna job_id."""
    return _job("merge", _merge_videos, files, crossfade)


@mcp.tool()
def get_job(job_id: str) -> dict:
    """Estado de um job: queued|running|done|error, com result (file, url) quando pronto."""
    j = dict(JOBS.get(job_id) or {"error": "job não encontrado"})
    if j.get("state") in ("queued", "running"):
        j["elapsed_s"] = round(time.time() - j["started"], 1)
    return j


@mcp.tool()
def list_jobs() -> list[dict]:
    """Lista todos os jobs desta sessão."""
    return [get_job(k) for k in JOBS]


@mcp.tool()
def upload_file(filename: str, content_base64: str) -> dict:
    """Envia um arquivo (imagem/áudio/vídeo) em base64 para usar como referência ou primeiro quadro."""
    dest = OUT / Path(filename).name
    dest.write_bytes(base64.b64decode(content_base64))
    return {"file": dest.name, "size_bytes": dest.stat().st_size}


@mcp.tool()
def upload_url(url: str, filename: str = "") -> dict:
    """Baixa um arquivo de uma URL pública para o servidor (alternativa ao base64 para arquivos grandes)."""
    dest = OUT / Path(filename or url.split("?")[0].rstrip("/").split("/")[-1] or f"arquivo-{uuid.uuid4().hex[:6]}").name
    req = urllib.request.Request(url, headers={"User-Agent": "tela-mcp"})
    with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)
    return {"file": dest.name, "size_bytes": dest.stat().st_size}


@mcp.tool()
def list_files() -> list[dict]:
    """Lista os arquivos gerados/enviados, com link de download."""
    return [{"file": p.name, "size_mb": round(p.stat().st_size / 1e6, 2), "url": _url(p)}
            for p in sorted(OUT.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".wav", ".mp3"}]


@mcp.tool()
def status() -> dict:
    """GPU, VRAM livre e qual modelo está carregado."""
    return {"loaded": _serve["profile"], "serve": _health(), "out_dir": str(OUT)}


@mcp.tool()
def free_vram() -> dict:
    """Desliga o servidor tela e libera toda a VRAM."""
    stop_serve()
    return {"ok": True}


def _autorizado(request) -> bool:
    h = request.headers
    return TOKEN in (h.get("authorization", "").removeprefix("Bearer ").strip(), h.get("x-api-key", ""),
                     request.query_params.get("token", ""))


async def download(request):
    if not _autorizado(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    p = OUT / Path(request.path_params["name"]).name
    if request.method == "PUT":
        dest = p
        with open(dest, "wb") as f:
            async for chunk in request.stream():
                f.write(chunk)
        return JSONResponse({"file": dest.name, "size_bytes": dest.stat().st_size})
    return FileResponse(p) if p.exists() else JSONResponse({"error": "not found"}, status_code=404)


TOOLS = {f.__name__: f for f in (generate_image, generate_video, merge_videos, get_job, list_jobs, add_audio,
                                  upload_file, upload_url, list_files, status, free_vram)}


async def api_tools(request):
    tools = await mcp.list_tools()
    return JSONResponse({"instructions": INSTRUCOES,
                         "tools": [{"name": t.name, "description": t.description, "input_schema": t.inputSchema}
                                   for t in tools]})


async def api_call(request):
    nome = request.path_params["tool"]
    if nome not in TOOLS:
        return JSONResponse({"error": f"ferramenta desconhecida: {nome}", "tools": list(TOOLS)}, status_code=404)
    try:
        args = await request.json() if (await request.body()) else {}
        return JSONResponse(TOOLS[nome](**args))
    except TypeError as e:
        return JSONResponse({"error": f"argumentos inválidos: {e}"}, status_code=400)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": str(e)[-2000:]}, status_code=500)


def connect_info() -> dict:
    """URL, token e trechos de configuração prontos para os clientes mais comuns."""
    base = PUBLIC_URL or f"http://127.0.0.1:{PORT}"
    mcp_url, auth = f"{base}/mcp", f"Bearer {TOKEN}"
    return {
        "url": base, "mcp_url": mcp_url, "token": TOKEN, "rest": f"{base}/api/<ferramenta>",
        "clientes": {
            "json_mcpServers (Claude Desktop, Cursor, Windsurf, Cline, Roo, VS Code)": {
                "mcpServers": {"tela": {"type": "http", "url": mcp_url, "headers": {"Authorization": auth}}}},
            "claude_code": f'claude mcp add --transport http tela {mcp_url} --header "Authorization: {auth}"',
            "codex (~/.codex/config.toml)": f'[mcp_servers.tela]\nurl = "{mcp_url}"\nhttp_headers = {{ Authorization = "{auth}" }}',
            "gemini_cli (~/.gemini/settings.json)": {
                "mcpServers": {"tela": {"httpUrl": mcp_url, "headers": {"Authorization": auth}}}},
            "stdio (clientes só-stdio)": f"npx -y mcp-remote {mcp_url} --header \"Authorization: {auth}\"",
            "env (scripts / skills)": f"export TELA_URL={base}\nexport TELA_TOKEN={TOKEN}",
            "rest (curl)": f"curl -s -X POST {base}/api/generate_image -H 'Authorization: {auth}' "
                           f"-H 'Content-Type: application/json' -d '{{\"prompt\":\"a red apple\"}}'",
        },
    }


async def connect(request):
    if not _autorizado(request):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    return JSONResponse(connect_info())


async def health(request):
    return PlainTextResponse("ok")


class Auth(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        if request.url.path.startswith("/files/") or request.url.path in ("/health", "/connect"):
            return await call_next(request)
        if not _autorizado(request):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return await call_next(request)


def build_app():
    app = mcp.streamable_http_app()
    app.router.routes += [Route("/files/{name}", download, methods=["GET", "PUT"]),
                          Route("/api/tools", api_tools, methods=["GET"]),
                          Route("/api/{tool}", api_call, methods=["POST"]),
                          Route("/connect", connect, methods=["GET"]),
                          Route("/health", health, methods=["GET"])]
    app.add_middleware(Auth)
    return app


if __name__ == "__main__":
    print("TOKEN:", TOKEN)
    (OUT / "connect.json").write_text(json.dumps(connect_info(), indent=2, ensure_ascii=False))
    uvicorn.run(build_app(), host="127.0.0.1", port=PORT, log_level="warning")
