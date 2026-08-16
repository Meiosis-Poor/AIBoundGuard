"""读取api-key.py，并把单站点或多站点配置规范化为模型路由。"""

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType


@dataclass(frozen=True, slots=True)
class ModelEndpoint:
    alias: str
    api_site: str
    api_model: str
    base_url: str
    api_key: str
    protocol: str = "chat_completions"

    def require_credentials(self) -> "ModelEndpoint":
        if not self.base_url or not self.api_key:
            raise ValueError(f"api-key.py中的站点 {self.api_site!r} 缺少URL或API key")
        return self


class APIRegistry:
    def __init__(self, routes: dict[str, ModelEndpoint]):
        if not routes:
            raise ValueError("api-key.py中没有可用模型")
        self.routes = routes

    def model_aliases(self) -> list[str]:
        return list(self.routes)

    def resolve(self, alias: str) -> ModelEndpoint:
        try:
            return self.routes[alias]
        except KeyError as exc:
            available = ", ".join(self.routes)
            raise KeyError(f"api-key.py未配置模型 {alias!r}；当前可用：{available}") from exc


def _load_module(path: Path) -> ModuleType:
    path = path.resolve()
    spec = importlib.util.spec_from_file_location("_mvp_api_keys", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法读取API配置：{path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _add_site(routes: dict[str, ModelEndpoint], name: str, site: dict) -> None:
    base_url = str(site.get("base_url", site.get("url", ""))).strip()
    api_key = str(site.get("api_key", "")).strip()
    models = site.get("models", site.get("model_list", []))
    protocols = site.get("model_protocols", site.get("protocols", {}))
    items = models.items() if isinstance(models, dict) else ((model, model) for model in models)
    for alias, model_spec in items:
        alias = str(alias)
        if alias in routes:
            raise ValueError(f"模型别名 {alias!r} 在多个API站点重复")
        if isinstance(model_spec, dict):
            api_model = model_spec.get("model", model_spec.get("id", alias))
            protocol = model_spec.get("protocol", protocols.get(alias, "chat_completions"))
        else:
            api_model = model_spec
            protocol = protocols.get(alias, "chat_completions")
        if protocol not in {"responses", "chat_completions"}:
            raise ValueError(f"invalid protocol {protocol!r} for model {alias!r}")
        routes[alias] = ModelEndpoint(alias, name, str(api_model), base_url, api_key, protocol)


def load_api_registry(path: Path) -> APIRegistry:
    module = _load_module(path)
    routes: dict[str, ModelEndpoint] = {}
    sites = getattr(module, "api_sites", None)
    if sites is None:
        _add_site(routes, "default", {
            "url": getattr(module, "url", ""),
            "api_key": getattr(module, "api_key", ""),
            "model_list": getattr(module, "model_list", []),
            "model_protocols": getattr(module, "model_protocols", {}),
        })
    elif isinstance(sites, dict):
        for name, site in sites.items():
            _add_site(routes, str(name), site)
    elif isinstance(sites, list):
        for index, site in enumerate(sites):
            name = str(site.get("name", f"site_{index + 1}"))
            _add_site(routes, name, site)
    else:
        raise TypeError("api_sites必须是字典或列表")
    return APIRegistry(routes)
