"""A stand-in for llama-server used by the engine and lifecycle tests.

Behaves like the real program where AI Control Centre depends on it:
--help lists options (a new or an old build), --version prints a version,
and otherwise it serves /health and /v1/models on --host/--port and records
the arguments it was started with in argv.json beside the program.
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

NEW_HELP = """\
-t,    --threads N                      number of CPU threads to use during generation
-tb,   --threads-batch N                number of threads to use during batch and prompt processing
-c,    --ctx-size N                     size of the prompt context
-n,    --predict, --n-predict N         number of tokens to predict
-fa,   --flash-attn [on|off|auto]       set Flash Attention use
-ctk,  --cache-type-k TYPE              KV cache data type for K
-ctv,  --cache-type-v TYPE              KV cache data type for V
-ngl,  --gpu-layers, --n-gpu-layers N   max. number of layers to store in VRAM
-fit,  --fit [on|off]                   whether to adjust unset arguments to fit in device memory
-fitt, --fit-target MiB0,MiB1,MiB2,...
-mm,   --mmproj FILE                    path to a multimodal projector file
-m,    --model FNAME                    model path
--host HOST                             ip address to listen
--port PORT                             port to listen
"""
OLD_HELP = """\
-t,    --threads N                      number of threads to use during generation
-c,    --ctx-size N                     size of the prompt context
-n,    --predict, --n-predict N         number of tokens to predict
-fa,   --flash-attn                     enable Flash Attention (default: disabled)
-ctk,  --cache-type-k TYPE              KV cache data type for K
-ctv,  --cache-type-v TYPE              KV cache data type for V
-ngl,  --gpu-layers, --n-gpu-layers N   number of layers to store in VRAM
-m,    --model FNAME                    model path
--host HOST                             ip address to listen
--port PORT                             port to listen
"""


def _value(argv: list[str], *flags: str, default: str | None = None) -> str | None:
    for index, token in enumerate(argv):
        if token in flags and index + 1 < len(argv):
            return argv[index + 1]
    return default


def main(program: str, variant: str = "new") -> None:
    argv = sys.argv[1:]
    if "--help" in argv:
        print(NEW_HELP if variant == "new" else OLD_HELP)
        return
    if "--version" in argv:
        print(f"version: 9 ({variant} build 9, commit fake)")
        return
    Path(program).with_name("argv.json").write_text(json.dumps(argv), encoding="utf-8")
    model = _value(argv, "-m", "--model", default="")
    host = _value(argv, "--host", default="127.0.0.1")
    port = int(_value(argv, "--port", default="8080"))

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - http.server API
            if self.path == "/health":
                body = {"status": "ok"}
            elif self.path == "/v1/models":
                body = {"object": "list", "data": [{"id": model, "object": "model"}]}
            else:
                self.send_response(404)
                self.end_headers()
                return
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    ThreadingHTTPServer((host, port), Handler).serve_forever()


def install(folder: Path, variant: str = "new") -> Path:
    """Create folder/build/bin/llama-server that runs this fake."""
    program = folder / "build" / "bin" / "llama-server"
    program.parent.mkdir(parents=True, exist_ok=True)
    program.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        f"sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
        "from fake_llama_server import main\n"
        f"main(__file__, {variant!r})\n",
        encoding="utf-8",
    )
    program.chmod(0o755)
    return program
