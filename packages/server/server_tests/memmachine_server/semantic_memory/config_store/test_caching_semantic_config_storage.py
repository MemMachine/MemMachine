import pytest

from memmachine_server.semantic_memory.config_store.caching_semantic_config_storage import (
    CachingSemanticConfigStorage,
)
from memmachine_server.semantic_memory.config_store.config_store import (
    SemanticConfigStorage,
)


class DummySemanticConfigStorage:
    def __init__(self) -> None:
        self.get_setid_config_calls = 0
        self.get_category_calls = 0
        self.register_set_id_set_type_calls = 0
        self._configs: dict[str, SemanticConfigStorage.Config] = {}

    async def startup(self) -> None:
        return None

    async def delete_all(self) -> None:
        self._configs.clear()

    async def set_setid_config(
        self,
        *,
        set_id: str,
        embedder_name: str | None = None,
        llm_name: str | None = None,
    ) -> None:
        self._configs[set_id] = SemanticConfigStorage.Config(
            embedder_name=embedder_name,
            llm_name=llm_name,
            disabled_categories=None,
            categories=[],
        )

    async def get_setid_config(self, *, set_id: str) -> SemanticConfigStorage.Config:
        self.get_setid_config_calls += 1
        return self._configs[set_id]

    async def get_category(self, *, category_id: str):
        self.get_category_calls += 1
        return

    async def create_category(self, **_) -> str:
        return "new-id"

    async def clone_category(self, **_) -> str:
        return "new-id"

    async def create_set_type_category(self, **_) -> str:
        return "new-id"

    async def register_set_id_set_type(self, *, set_id: str, set_type_id: str) -> None:
        self.register_set_id_set_type_calls += 1
        return


@pytest.mark.asyncio
async def test_get_setid_config_cached_and_invalidated() -> None:
    wrapped = DummySemanticConfigStorage()
    storage = CachingSemanticConfigStorage(wrapped)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]

    await storage.set_setid_config(set_id="set-a", embedder_name="e1", llm_name="l1")

    config1 = await storage.get_setid_config(set_id="set-a")
    config2 = await storage.get_setid_config(set_id="set-a")

    assert config1.embedder_name == "e1"
    assert config2.embedder_name == "e1"
    assert wrapped.get_setid_config_calls == 1

    await storage.set_setid_config(set_id="set-a", embedder_name="e2", llm_name="l2")

    config3 = await storage.get_setid_config(set_id="set-a")
    assert config3.embedder_name == "e2"
    assert wrapped.get_setid_config_calls == 2


@pytest.mark.asyncio
async def test_get_category_negative_cached() -> None:
    wrapped = DummySemanticConfigStorage()
    storage = CachingSemanticConfigStorage(wrapped)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]

    assert await storage.get_category(category_id="missing") is None
    assert await storage.get_category(category_id="missing") is None

    assert wrapped.get_category_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("create", "kwargs"),
    [
        ("create_category", {"set_id": "s", "category_name": "c", "prompt": "p"}),
        ("clone_category", {"category_id": "x", "new_set_id": "s", "new_name": "c"}),
        (
            "create_set_type_category",
            {"set_type_id": "t", "category_name": "c", "prompt": "p"},
        ),
    ],
)
async def test_create_forgets_cached_category_miss(create: str, kwargs: dict) -> None:
    wrapped = DummySemanticConfigStorage()
    storage = CachingSemanticConfigStorage(wrapped)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    await storage.get_category(category_id="new-id")

    await getattr(storage, create)(**kwargs)
    await storage.get_category(category_id="new-id")

    assert wrapped.get_category_calls == 2


@pytest.mark.asyncio
async def test_register_set_id_set_type_short_circuits() -> None:
    wrapped = DummySemanticConfigStorage()
    storage = CachingSemanticConfigStorage(wrapped)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]

    await storage.register_set_id_set_type(set_id="set-a", set_type_id="1")
    await storage.register_set_id_set_type(set_id="set-a", set_type_id="2")

    assert wrapped.register_set_id_set_type_calls == 1
