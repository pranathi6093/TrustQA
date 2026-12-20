"""API without long-running work: uploads and limits, health, page rendering, OpenAPI, host binding.
Fake models only; nothing is loaded or downloaded."""

from __future__ import annotations

import io
import json

import httpx
import pymupdf
import pytest
from PIL import Image

import pdf_factory as F
from api_builders import GB, TestClient, make_env, upload
from generation_builders import DIGEST, MODEL, OllamaMock
from trustqa.api.app import create_app
from trustqa.api.health import cached_weights, ollama_status, ram_status
from trustqa.api.service import STAGING, safe_filename
from trustqa.config import load_config
from trustqa.exceptions import ConfigError


@pytest.fixture
def env(tmp_path):
    return make_env(tmp_path)


# --------------------------------------------------------------------------- uploads
@pytest.mark.parametrize("name, expected", [
    ("report.pdf", "report.pdf"),
    ("../../etc/passwd", "passwd.pdf"),
    ("..\\..\\Windows\\win.ini", "win.ini.pdf"),
    ("C:\\Users\\x\\Annual Report.PDF", "Annual Report.pdf"),
    ("a<b>c|d?.pdf", "a_b_c_d_.pdf"),
    ("", "upload.pdf"),
    ("....", "upload.pdf"),
    ("CON.pdf", "_CON.pdf"),
    ("Bericht_über_2025.pdf", "Bericht_über_2025.pdf"),
])
def test_safe_filename(name, expected):
    assert safe_filename(name) == expected


def test_upload_accepts_pdfs_and_stages_them_under_server_ids(env, tmp_path):
    pdf = F.digital(tmp_path / "digital.pdf")
    up = upload(env.client, pdf, names=["../../../outside.pdf"])
    assert not up["rejected"] and len(up["accepted"]) == 1
    a = up["accepted"][0]
    assert a["filename"] == "outside.pdf" and a["page_count"] == 2 and len(a["sha256"]) == 64
    staged = env.cfg.paths.uploads_dir / STAGING / a["upload_id"] / "outside.pdf"
    assert staged.is_file()                                       # inside the staging dir, never outside
    assert not (env.cfg.paths.uploads_dir.parent.parent / "outside.pdf").exists()
    assert a["already_registered_as"] is None


def test_upload_rejects_non_pdfs_encrypted_and_limits(tmp_path):
    env = make_env(tmp_path, max_upload_mb=1, max_pages_per_pdf=1)
    one_page = F.rotated(tmp_path / "one.pdf")
    two_pages = F.digital(tmp_path / "two.pdf")
    big = tmp_path / "big.pdf"
    big.write_bytes(one_page.read_bytes() + b"%" + b"0" * (1024 * 1024 + 10))   # valid PDF, > 1 MB
    text = tmp_path / "notes.pdf"
    text.write_text("just text, not a PDF")
    enc = F.encrypted(tmp_path / "enc.pdf")
    up = upload(env.client, one_page, two_pages, big, text, enc)
    assert [a["filename"] for a in up["accepted"]] == ["one.pdf"]
    rejected = {r["filename"]: r["code"] for r in up["rejected"]}
    assert rejected == {"two.pdf": "RESOURCE_LIMIT_EXCEEDED", "big.pdf": "RESOURCE_LIMIT_EXCEEDED",
                        "notes.pdf": "PDF_VALIDATION_ERROR", "enc.pdf": "PDF_ENCRYPTED"}
    staged = list((env.cfg.paths.uploads_dir / STAGING).iterdir())
    assert len(staged) == 1                                      # rejected files leave nothing behind


def test_request_size_and_file_count_limits(tmp_path):
    env = make_env(tmp_path, max_upload_mb=1)
    env.cfg.api = env.cfg.api.model_copy(update={"max_files_per_request": 2})
    app = create_app(env.service)
    c = TestClient(app, base_url="http://127.0.0.1")
    pdf = F.rotated(tmp_path / "one.pdf").read_bytes()
    r = c.post("/documents/upload", files=[("files", (f"f{i}.pdf", pdf, "application/pdf")) for i in range(3)])
    assert r.status_code == 413 and r.json()["detail"]["code"] == "RESOURCE_LIMIT_EXCEEDED"
    big = pdf + b"%" + b"0" * (3 * 1024 * 1024)
    r = c.post("/documents/upload", files=[("files", ("big.pdf", big, "application/pdf"))])
    assert r.status_code == 413                                  # rejected by Content-Length before parsing


def test_process_validates_upload_ids(env):
    r = env.client.post("/documents/process", json={"upload_ids": ["../../x"]})
    assert r.status_code == 422
    r = env.client.post("/documents/process", json={"upload_ids": ["UP_" + "0" * 32]})
    assert r.status_code == 404 and r.json()["detail"]["code"] == "NOT_FOUND"
    r = env.client.post("/documents/process", json={"upload_ids": []})
    assert r.status_code == 422


def test_ingest_alias_with_no_accepted_file_is_422(env, tmp_path):
    bad = tmp_path / "x.pdf"
    bad.write_text("nope")
    r = env.client.post("/ingest", files=[("files", ("x.pdf", bad.read_bytes(), "application/pdf"))])
    assert r.status_code == 422
    body = r.json()
    assert body["job"] is None and body["upload"]["rejected"][0]["code"] == "PDF_VALIDATION_ERROR"


def test_unknown_document_and_job(env):
    assert env.client.get("/documents/DOC_0123456789abcdef").status_code == 404
    assert env.client.get("/documents/../../etc").status_code == 404
    assert env.client.get("/jobs/JOB_" + "0" * 32).status_code == 404
    assert env.client.get("/jobs/whatever").status_code == 422
    docs = env.client.get("/documents").json()
    assert docs["documents"] == [] and docs["index_build_id"] is None and docs["index_error"] is None
    assert docs["busy"] is False and docs["as_of"]


# --------------------------------------------------------------------------- health
def test_health_reports_every_component_without_loading_models(env):
    from trustqa.retrieval.models import MODEL_POOL

    before = list(MODEL_POOL.loaded)            # process-global: earlier real-model tests may have loaded some
    h = env.client.get("/health").json()
    assert set(h) >= {"status", "ollama", "models", "index", "ram", "tesseract", "jobs", "models_loaded_in_process"}
    o = h["ollama"]["detail"]
    assert h["ollama"]["ok"] and o["reachable"] and o["model_present"] and o["digest_matches"] is True
    assert o["installed_digest"] == DIGEST and o["server_version"] == "0.40.14"
    assert set(h["models"]) == {"embedder", "reranker", "nli"}
    # the test models are tokenizer-only directories: no weights -> reported, not hidden
    assert all(not m["ok"] and m["detail"]["source"] == "local_directory" for m in h["models"].values())
    assert h["index"]["detail"]["state"] == "empty" and not h["index"]["ok"]
    assert h["ram"]["ok"] and h["ram"]["detail"]["available_gb"] == 8.0
    assert h["status"] == "degraded"
    assert h["models_loaded_in_process"] == before and MODEL_POOL.loaded == before   # health loaded nothing
    assert env.llm.path_calls("/api/chat") == []                 # health never calls the LLM


def test_ollama_status_variants(env):
    cfg = env.cfg

    def status(mock):
        return ollama_status(cfg, httpx.Client(base_url="http://o.test", transport=httpx.MockTransport(mock)))

    missing = status(OllamaMock(models=[{"name": "llama3:latest", "model": "llama3:latest", "digest": "a" * 64}]))
    assert not missing.ok and missing.detail["reachable"] and not missing.detail["model_present"]
    assert "ollama pull" in missing.message
    other = status(OllamaMock(models=[{"name": MODEL, "model": MODEL, "digest": "b" * 64}]))
    assert not other.ok and other.detail["model_present"] and other.detail["digest_matches"] is False
    assert other.detail["installed_digest"] == "b" * 64
    down = status(OllamaMock(down=True))
    assert not down.ok and not down.detail["reachable"]


def test_cached_weights_and_ram(tmp_path, env):
    d = tmp_path / "model"
    d.mkdir()
    (d / "config.json").write_text("{}")
    assert not cached_weights(str(d), None, None).ok
    (d / "model.safetensors").write_bytes(b"x")
    ok = cached_weights(str(d), None, None)
    assert ok.ok and ok.detail["weights"] == ["model.safetensors"]
    hf = cached_weights("org/not-a-cached-model", None, str(tmp_path / "hf_cache"))
    assert not hf.ok and hf.detail["source"] == "huggingface_cache" and hf.detail["revision"] is None
    low = ram_status(env.cfg, lambda: int(2 * GB))
    assert not low.ok and "3.89 GB needed" in low.message
    assert not ram_status(env.cfg, lambda: None).ok


# --------------------------------------------------------------------------- page rendering (source viewer)
def _register(env, pdf):
    """Register a PDF without the job machinery (the registry is what the viewer reads)."""
    from trustqa.ingestion.registry import DocumentRegistry
    from trustqa.ingestion.validation import validate_pdf

    reg = DocumentRegistry(env.cfg.paths.extracted_dir / "registry.jsonl", env.cfg.paths.uploads_dir)
    return reg.register(validate_pdf(pdf, env.cfg.limits)).record.document.doc_id


def _ink_box(png: bytes, red=True):
    img = Image.open(io.BytesIO(png)).convert("RGB")
    px = img.load()
    pts = [(x, y) for y in range(img.height) for x in range(img.width)
           if (px[x, y][0] > 200 and 140 < px[x, y][1] < 210 and px[x, y][2] < 90)] if red else []   # amber outline
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys)) if pts else None, img.size


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_highlight_lands_on_the_text_of_rotated_pages(env, tmp_path, rotation):
    pdf = F.rotated(tmp_path / f"rot{rotation}.pdf", rotation)
    doc_id = _register(env, pdf)
    with pymupdf.open(pdf) as d:                   # ground truth: the heading's box in DISPLAYED coordinates (D-02)
        page = d[0]
        word = next(w for w in page.get_text("words") if w[4] == "Rotated")
        r = pymupdf.Rect(word[:4]) * page.rotation_matrix
        bbox = (r.x0, r.y0, r.x1, r.y1)
        disp_w, disp_h = page.rect.width, page.rect.height
    resp = env.client.get(f"/documents/{doc_id}/pages/1/image",
                          params=[("bbox", ",".join(f"{v:.2f}" for v in bbox)), ("dpi", "72")])
    assert resp.status_code == 200 and resp.headers["content-type"] == "image/png"
    assert resp.headers["x-trustqa-rotation"] == str(rotation)
    box, size = _ink_box(resp.content)
    assert size == (round(disp_w), round(disp_h))                  # displayed orientation, 1 px per pt at 72 dpi
    assert box is not None
    for got, want in zip(box, bbox):
        assert abs(got - want) <= 3, (box, bbox)                   # drawn where the word is displayed


def test_no_box_is_drawn_without_a_bbox_and_bad_boxes_are_refused(env, tmp_path):
    doc_id = _register(env, F.digital(tmp_path / "d.pdf"))
    r = env.client.get(f"/documents/{doc_id}/pages/1/image")
    assert r.status_code == 200 and r.headers["x-trustqa-boxes-drawn"] == "0"
    assert _ink_box(r.content)[0] is None                          # nothing guessed
    assert env.client.get(f"/documents/{doc_id}/pages/1/image", params={"bbox": "0,0,9000,10"}).status_code == 422
    assert env.client.get(f"/documents/{doc_id}/pages/1/image", params={"bbox": "1,2,3"}).status_code == 422
    assert env.client.get(f"/documents/{doc_id}/pages/9/image").status_code == 404
    assert env.client.get(f"/documents/{doc_id}/pages/1/image", params={"dpi": 999}).status_code == 422


# --------------------------------------------------------------------------- OpenAPI, aliases, binding
def test_openapi_documents_every_endpoint_and_the_aliases(env):
    spec = env.client.get("/openapi.json").json()
    want = {("post", "/ingest"), ("post", "/documents/upload"), ("post", "/documents/process"),
            ("get", "/documents"), ("get", "/documents/{doc_id}"), ("post", "/retrieve"),
            ("post", "/ask_trustqa"), ("post", "/query"), ("get", "/health"), ("get", "/jobs/{job_id}"),
            ("get", "/documents/{doc_id}/pages/{page_num}/image"), ("post", "/index/refresh"), ("get", "/jobs")}
    have = {(m, p) for p, ops in spec["paths"].items() for m in ops}
    assert want <= have
    for p, ops in spec["paths"].items():
        for m, op in ops.items():
            assert op.get("summary") and op.get("description"), (m, p)
    assert "Alias of `POST /ask_trustqa`" in spec["paths"]["/query"]["post"]["description"]
    assert "alias" in spec["paths"]["/ingest"]["post"]["description"].lower()
    assert spec["paths"]["/query"]["post"]["requestBody"] == spec["paths"]["/ask_trustqa"]["post"]["requestBody"]
    for p in ("/ask_trustqa", "/query", "/retrieve", "/documents/process", "/index/refresh"):
        assert "202" in spec["paths"][p]["post"]["responses"]
    text = json.dumps(spec)
    assert "uncalibrated" in text.lower() and "chain-of-thought" in text


def test_only_loopback_hosts(env):
    with pytest.raises(ConfigError, match="loopback"):
        load_config(env={}, overrides={"api": {"host": "0.0.0.0"}})
    c = TestClient(env.app, base_url="http://evil.example.com")
    assert c.get("/health").status_code == 400                     # TrustedHostMiddleware (DNS rebinding)
    for host in ("127.0.0.1:8000", "localhost", "[::1]:8000"):      # IPv6 Host headers arrive bracketed
        assert env.client.get("/jobs", headers={"host": host}).status_code == 200, host
