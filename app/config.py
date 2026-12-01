"""설정 읽기. 앱이 시작할 때 한 번 실행된다.

꼭 필요한 값이 없으면 오류 로그를 남기고 바로 종료한다.
값 없이 시작해서 요청마다 오류를 돌려주는 것보다, 배포 단계에서 바로 실패하는 편이 문제를 빨리 찾을 수 있다.
"""
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from app.logs import log

ROOT = Path(__file__).resolve().parent.parent

# LLM 제공자별 기본값. 모델 이름은 바뀔 수 있으므로 LLM_MODEL 환경변수로 덮어쓸 수 있다.
PROVIDERS = {
    "openai": {"base_url": None, "model": "gpt-4o-mini"},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/", "model": "gemini-3.8-flash"},
    "claude": {"base_url": None, "model": "claude-opus-5-5"},
    "vertex": {"base_url": None, "model": "google/gemini-3.8-flash"},  # base_url 은 VERTEX_* 값으로 만든다
    "fake": {"base_url": None, "model": "fake"},
}


@dataclass
class Settings:
    provider: str
    api_key: str
    model: str
    base_url: str | None
    env: str
    commit: str
    revision: str
    storage: str              # memory, supabase
    auth: str                 # none, supabase
    supabase_url: str
    supabase_publishable_key: str
    supabase_secret_key: str
    google_login: bool
    show_turn_panel: bool
    ocr_enabled: bool


def load_dotenv(path):
    """노트북에서 실행할 때만 .env 파일을 읽는다. 배포할 때는 .env가 올라가지 않는다."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def env_flag(name, default):
    value = os.environ.get(name, "").strip().lower()
    if not value:
        return default
    return value in ("1", "true", "yes", "on")


def stop(message):
    log("ERROR", message)
    sys.exit(1)


def vertex_project():
    """Vertex AI 프로젝트 ID. VERTEX_PROJECT, GOOGLE_CLOUD_PROJECT 순으로 보고, 없으면 실행 환경 신원(ADC)에서 알아낸다.

    Cloud Run에서는 메타데이터 서버가 프로젝트를 알려 준다. 키 파일은 쓰지 않는다.
    """
    project = os.environ.get("VERTEX_PROJECT", "").strip() or os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
    if project:
        return project
    try:
        import google.auth

        _, project = google.auth.default()
    except Exception as e:  # 인증 정보나 패키지가 없으면 이유만 남기고 종료한다
        stop(f"VERTEX_PROJECT 를 알아내지 못해 앱을 시작하지 않습니다. VERTEX_PROJECT 를 넣거나 실행 환경의 인증을 확인하세요. ({type(e).__name__})")
    if not project:
        stop("VERTEX_PROJECT 를 알아내지 못해 앱을 시작하지 않습니다. VERTEX_PROJECT 환경변수를 넣으세요.")
    return project


def vertex_base_url(project, location):
    """Vertex AI의 OpenAI 호환 Chat Completions 주소. global 은 리전 접두어가 없다."""
    host = "aiplatform.googleapis.com" if location == "global" else f"{location}-aiplatform.googleapis.com"
    return f"https://{host}/v1/projects/{project}/locations/{location}/endpoints/openapi"


def load_settings():
    load_dotenv(ROOT / ".env")

    provider = os.environ.get("LLM_PROVIDER", "openai").strip().lower()
    if provider not in PROVIDERS:
        stop(f"LLM_PROVIDER 값 '{provider}' 를 알 수 없어 앱을 시작하지 않습니다. openai, gemini, claude, vertex, fake 중 하나를 쓰세요.")

    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if provider not in ("fake", "vertex") and not api_key:  # vertex 는 키 대신 실행 환경의 신원(ADC)으로 인증한다
        stop("LLM_API_KEY 환경변수가 없어 앱을 시작하지 않습니다.")

    env = os.environ.get("ENV", "local").strip()
    storage = os.environ.get("STORAGE", "memory").strip().lower()
    auth = os.environ.get("AUTH", "none").strip().lower()
    supabase_url = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
    publishable = os.environ.get("SUPABASE_PUBLISHABLE_KEY", "").strip()
    secret = os.environ.get("SUPABASE_SECRET_KEY", "").strip()

    if storage not in ("memory", "supabase"):
        stop(f"STORAGE 값 '{storage}' 를 알 수 없습니다. memory 또는 supabase 를 쓰세요.")
    if auth not in ("none", "supabase"):
        stop(f"AUTH 값 '{auth}' 를 알 수 없습니다. none 또는 supabase 를 쓰세요.")
    if storage == "supabase" and auth != "supabase":
        stop("STORAGE=supabase 는 AUTH=supabase 와 함께 써야 합니다. 로그인 없이 DB에 저장하면 모든 사용자의 데이터가 한 사람 것으로 섞입니다.")
    if auth == "supabase" and not (supabase_url and publishable):
        stop("AUTH=supabase 인데 SUPABASE_URL 또는 SUPABASE_PUBLISHABLE_KEY 가 없어 앱을 시작하지 않습니다.")
    if storage == "supabase" and not secret:
        stop("STORAGE=supabase 인데 SUPABASE_SECRET_KEY 가 없어 앱을 시작하지 않습니다.")

    defaults = PROVIDERS[provider]
    model = os.environ.get("LLM_MODEL", "").strip() or defaults["model"]
    base_url = defaults["base_url"]
    if provider == "vertex":
        location = os.environ.get("VERTEX_LOCATION", "").strip() or "global"
        base_url = vertex_base_url(vertex_project(), location)
        if "/" not in model:
            model = "google/" + model  # Vertex 호환 주소는 google/ 접두어를 요구한다
    settings = Settings(
        provider=provider,
        api_key=api_key,
        model=model,
        base_url=base_url,
        env=env,
        commit=os.environ.get("COMMIT_SHA", "local").strip(),
        revision=os.environ.get("K_REVISION", "local"),  # Cloud Run이 리비전 이름을 넣어 준다
        storage=storage,
        auth=auth,
        supabase_url=supabase_url,
        supabase_publishable_key=publishable,
        supabase_secret_key=secret,
        google_login=env_flag("GOOGLE_LOGIN", False),
        # 개발용 "이번 턴" 패널. production 에서는 기본으로 끈다.
        show_turn_panel=env_flag("SHOW_TURN_PANEL", env != "production"),
        ocr_enabled=env_flag("OCR_ENABLED", False),  # 사진 글자 읽기. tesseract 프로그램이 필요하다
    )
    log("INFO", "앱을 시작합니다.", provider=settings.provider, model=settings.model, env=settings.env,
        storage=settings.storage, auth=settings.auth, turn_panel=settings.show_turn_panel)
    return settings
