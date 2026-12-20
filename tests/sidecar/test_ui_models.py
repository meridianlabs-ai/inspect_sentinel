import json

from inspect_sentinel.sidecar._ui_models import (
    API_PREFIX,
    OPENAPI_FILE,
    ROUTES,
    openapi,
)


def test_the_openapi_file_is_current() -> None:
    # rewrite it with: python -m inspect_sentinel.sidecar._ui_models
    assert json.loads(OPENAPI_FILE.read_text()) == openapi()


def test_every_route_answers_with_a_model_the_document_defines() -> None:
    document = openapi()
    for path, model in ROUTES.items():
        answer = document["paths"][API_PREFIX + path]["get"]["responses"]["200"]
        ref = answer["content"]["application/json"]["schema"]["$ref"]
        assert ref == f"#/components/schemas/{model.__name__}"
        assert model.__name__ in document["components"]["schemas"]
