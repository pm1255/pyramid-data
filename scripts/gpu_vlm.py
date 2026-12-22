"""Single GPU, offline Qwen3-VL worker. Implements the local client's two Ollama routes."""

import argparse
import base64
import hashlib
import io
import json
import os
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

MAX_BODY = 16 * 1024**2
MAX_PIXELS = 8_000_000


def compact_form(spec):
    kind = spec["type"]
    if "enum" in spec:
        return " | ".join(spec["enum"])
    if kind == "object":
        return {k: compact_form(v) for k, v in spec["properties"].items()}
    if kind == "array":
        lo, hi = spec["minItems"], spec["maxItems"]
        return [compact_form(spec["items"]), f"共{lo}项" if lo == hi else f"共{lo}到{hi}项"]
    if kind == "integer":
        return f"{spec['minimum']}到{spec['maximum']}的整数"
    if kind == "boolean":
        return "true 或 false（布尔值）"
    if kind == "string":
        return f"短语（最多{spec['maxLength']}字符）"
    raise ValueError("unexpected schema")


def prompt_for(form):
    example = compact_form(form)
    # Array counts describe its cardinality and must never appear as extra items.
    sizes = []

    def strip_counts(d):
        for k, v in d.items():
            if isinstance(v, list):
                sizes.append(k + " 数组" + v.pop())

    strip_counts(example)
    return (
        "\n只返回一个 JSON 对象，所有字段必填，不添加字段、说明或代码围栏。"
        "竖线分隔的是可选值，每项只选一个。数组中展示单项格式。"
        + "。".join(sizes)
        + "。输出格式 "
        + json.dumps(example, ensure_ascii=False, separators=(",", ":"))
    )


def images_of(message):
    from PIL import Image

    images = []
    pixels = 0
    encoded = message["images"]
    if not 1 <= len(encoded) <= 6:
        raise ValueError("image count")
    for data in encoded:
        with Image.open(
            io.BytesIO(base64.b64decode(data, validate=True)), formats=["JPEG"]
        ) as image:
            pixels += image.width * image.height
            if pixels > MAX_PIXELS:
                raise ValueError("pixel limit")
            images.append(image.convert("RGB"))
    return images


def extract(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[-1][:-3].strip()
    return json.loads(text)


def load_model(folder):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    torch.set_num_threads(3)
    manifest = (folder / "verified.sha256.json").read_bytes()
    digest = hashlib.sha256(manifest).hexdigest()
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        folder,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        local_files_only=True,
        use_safetensors=True,
    ).eval()
    meta = dict(
        name=folder.name,
        digest=digest,
        worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        torch=torch.__version__,
        transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(0),
    )

    @torch.inference_mode()
    def generate(body):
        if body["model"] != folder.name or body["stream"] is not False:
            raise ValueError("model or mode")
        system, user = body["messages"]
        if system["role"] != "system" or user["role"] != "user":
            raise ValueError("roles")
        imgs = images_of(user)
        content = [{"type": "image", "image": image} for image in imgs]
        content.append({"type": "text", "text": user["content"] + prompt_for(body["format"])})
        messages = [system, {"role": "user", "content": content}]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt], images=imgs, return_tensors="pt").to("cuda:0")
        count = inputs.input_ids.shape[1]
        if count > 11264:
            raise ValueError("length")
        output = model.generate(**inputs, do_sample=False, max_new_tokens=900, use_cache=True)
        seq = output[0, count:]
        text = processor.tokenizer.decode(
            seq, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        try:
            parsed = extract(text)
            text = json.dumps(parsed, ensure_ascii=False, allow_nan=False)
        except ValueError:
            # The client will reject malformed output and record the cause.
            pass
        return {
            "message": {"role": "assistant", "content": text},
            "done": True,
            "done_reason": "length" if len(seq) == 900 else "stop",
            "prompt_eval_count": count,
            "eval_count": len(seq),
        }

    return meta, generate


class Handler(BaseHTTPRequestHandler):
    def send_json(self, data, status=200):
        result = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(result)))
        self.end_headers()
        self.wfile.write(result)

    def do_GET(self):
        if self.path != "/api/tags":
            return self.send_json({}, 404)
        self.send_json({"models": [self.server.meta]})

    def do_POST(self):
        if self.path != "/api/chat":
            return self.send_json({}, 404)
        try:
            start = time.monotonic()
            size = int(self.headers.get("Content-Length", "0"))
            if not 1 <= size <= MAX_BODY:
                return self.send_json({}, 413)
            data = json.loads(self.rfile.read(size))
            result = self.server.generate(data)
            print(
                "inference",
                result["prompt_eval_count"],
                result["eval_count"],
                round(time.monotonic() - start, 2),
                flush=True,
            )
        except (ValueError, TypeError, KeyError, IndexError, OSError):
            return self.send_json({"error": "invalid payload"}, 400)
        except Exception as exc:
            print(type(exc).__name__, str(exc)[:300], flush=True)
            return self.send_json({"error": "generation failed"}, 500)
        self.send_json(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    with HTTPServer(("127.0.0.1", args.port), Handler, bind_and_activate=False) as httpd:
        httpd.server_bind()
        httpd.meta, httpd.generate = load_model(args.model)
        httpd.server_activate()
        print("ready", httpd.meta, flush=True)
        httpd.serve_forever()


if __name__ == "__main__":
    main()
