"""Vertex 제공자의 설정 읽기와 토큰 갱신만 확인한다. 실제 Google 인증과 네트워크는 쓰지 않는다."""
import pytest

from app import config
from app.llm import OpenAICompatibleLLM, VertexLLM, make_llm


def settings_for(monkeypatch, **env):
    for name in ("LLM_API_KEY", "LLM_MODEL", "VERTEX_LOCATION", "VERTEX_PROJECT", "GOOGLE_CLOUD_PROJECT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(config, "load_dotenv", lambda path: None)  # 노트북의 .env 가 테스트에 섞이지 않게 한다
    monkeypatch.setenv("LLM_PROVIDER", "vertex")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return config.load_settings()


class FakeCredentials:
    def __init__(self):
        self.valid = False
        self.token = None
        self.refreshes = 0

    def refresh(self, request):
        self.refreshes += 1
        self.token = f"token-{self.refreshes}"
        self.valid = True


def test_vertex_needs_no_api_key(monkeypatch):
    s = settings_for(monkeypatch, VERTEX_PROJECT="my-proj")
    assert s.provider == "vertex"
    assert s.api_key == ""
    assert s.model == "google/gemini-3.8-flash"


def test_global_base_url(monkeypatch):
    s = settings_for(monkeypatch, VERTEX_PROJECT="my-proj")
    assert s.base_url == "https://aiplatform.googleapis.com/v1/projects/my-proj/locations/global/endpoints/openapi"


def test_regional_base_url(monkeypatch):
    s = settings_for(monkeypatch, VERTEX_PROJECT="my-proj", VERTEX_LOCATION="us-central1")
    assert s.base_url == ("https://us-central1-aiplatform.googleapis.com/v1/projects/my-proj"
                          "/locations/us-central1/endpoints/openapi")


def test_project_falls_back_to_google_cloud_project(monkeypatch):
    s = settings_for(monkeypatch, GOOGLE_CLOUD_PROJECT="env-proj")
    assert "/projects/env-proj/" in s.base_url


def test_project_falls_back_to_adc(monkeypatch):
    import google.auth

    monkeypatch.setattr(google.auth, "default", lambda *a, **k: (FakeCredentials(), "adc-proj"))
    s = settings_for(monkeypatch)
    assert "/projects/adc-proj/" in s.base_url


def test_missing_project_stops_app(monkeypatch):
    import google.auth

    monkeypatch.setattr(google.auth, "default", lambda *a, **k: (FakeCredentials(), None))
    with pytest.raises(SystemExit):
        settings_for(monkeypatch)


def test_model_gets_google_prefix(monkeypatch):
    assert settings_for(monkeypatch, VERTEX_PROJECT="p", LLM_MODEL="gemini-3.8-pro").model == "google/gemini-3.8-pro"
    assert settings_for(monkeypatch, VERTEX_PROJECT="p", LLM_MODEL="google/gemini-3.8-pro").model == "google/gemini-3.8-pro"


def test_other_providers_still_need_key(monkeypatch):
    monkeypatch.setattr(config, "load_dotenv", lambda path: None)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    with pytest.raises(SystemExit):
        config.load_settings()


def test_token_refreshes_only_when_needed():
    creds = FakeCredentials()
    llm = VertexLLM("google/gemini-3.8-flash", "https://example.test/v1", credentials=creds)
    assert llm._token() == "token-1"      # 토큰이 없으면 갱신한다
    assert llm._token() == "token-1"      # 유효하면 갱신하지 않는다
    assert creds.refreshes == 1
    creds.valid = False                   # 만료
    assert llm._token() == "token-2"
    assert creds.refreshes == 2


def test_client_asks_token_function_for_each_request():
    creds = FakeCredentials()
    llm = VertexLLM("google/gemini-3.8-flash", "https://example.test/v1", credentials=creds)
    assert llm.client._api_key_provider == llm._token


def test_make_llm_returns_vertex(monkeypatch):
    s = settings_for(monkeypatch, VERTEX_PROJECT="my-proj")
    import google.auth

    monkeypatch.setattr(google.auth, "default", lambda *a, **k: (FakeCredentials(), "my-proj"))
    llm = make_llm(s)
    assert isinstance(llm, VertexLLM)
    assert isinstance(llm, OpenAICompatibleLLM)
    assert llm.model == "google/gemini-3.8-flash"
    assert str(llm.client.base_url).startswith("https://aiplatform.googleapis.com/v1/projects/my-proj/")
