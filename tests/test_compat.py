"""Backwards compatibility for the RBLang -> Raelog rename.

The new names are ``validate_raelog()``, ``create_map(name, raelog)`` and
``KnowledgeMapSource.raelog``. The old spellings must keep working, warn with a
``DeprecationWarning`` that points at the caller's line, and send exactly the same request
(the API still calls the source ``rblang``).
"""

from __future__ import annotations

import dataclasses
import warnings

import pytest

from rainbird_ai import (
    AsyncRainbird,
    KnowledgeMapSource,
    Rainbird,
    RainbirdConfigurationError,
)
from tests.conftest import KM_ID, MAP_SOURCE, RBLANG, VALIDATE_OK, FakeRainbird


def _single_warning(record: pytest.WarningsRecorder) -> warnings.WarningMessage:
    assert len(record) == 1, [str(w.message) for w in record]
    warning = record[0]
    assert warning.filename == __file__, "the warning must name the caller's line"
    return warning


class TestValidateRblangAlias:
    def test_old_name_warns_and_matches_new_name(
        self, client: Rainbird, fake: FakeRainbird
    ) -> None:
        with pytest.warns(DeprecationWarning, match=r"validate_rblang\(\) is deprecated") as rec:
            old = client.validate_rblang(RBLANG)
        _single_warning(rec)
        old_body = fake.last.json
        new = client.validate_raelog(RBLANG)
        assert old == new
        assert old.valid is True and old.raw == VALIDATE_OK
        assert old_body == fake.last.json == {"rblang": RBLANG}

    def test_new_name_does_not_warn(self, client: Rainbird) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert client.validate_raelog(RBLANG).valid

    def test_old_name_keeps_its_parameter_name(self, client: Rainbird) -> None:
        with pytest.warns(DeprecationWarning):
            assert client.validate_rblang(rblang=RBLANG).valid

    @pytest.mark.anyio
    async def test_async_old_name_warns(self, aclient: AsyncRainbird, fake: FakeRainbird) -> None:
        with pytest.warns(DeprecationWarning, match=r"AsyncRainbird\.validate_rblang") as rec:
            result = await aclient.validate_rblang(RBLANG)
        _single_warning(rec)
        assert result.valid and fake.last.json == {"rblang": RBLANG}


class TestCreateMapRblangKeyword:
    def test_positional_source_does_not_warn(self, client: Rainbird, fake: FakeRainbird) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            client.create_map("Positional", RBLANG)
        assert fake.last.json == {"rblang": RBLANG, "name": "Positional"}

    def test_raelog_keyword(self, client: Rainbird, fake: FakeRainbird) -> None:
        client.create_map("New", raelog=RBLANG, description="d")
        assert fake.last.json == {"rblang": RBLANG, "name": "New", "description": "d"}

    def test_rblang_keyword_warns_and_sends_the_same_body(
        self, client: Rainbird, fake: FakeRainbird
    ) -> None:
        with pytest.warns(DeprecationWarning, match=r"rblang= argument is deprecated") as rec:
            result = client.create_map("Old", rblang=RBLANG, description="d")
        _single_warning(rec)
        assert result.km_id
        assert fake.last.json == {"rblang": RBLANG, "name": "Old", "description": "d"}

    def test_both_spellings_raise_before_any_request(
        self, client: Rainbird, fake: FakeRainbird
    ) -> None:
        sent = len(fake.requests)
        with pytest.raises(RainbirdConfigurationError, match="not both"):
            client.create_map("Both", RBLANG, rblang=RBLANG)
        assert len(fake.requests) == sent

    def test_missing_source_raises_before_any_request(
        self, client: Rainbird, fake: FakeRainbird
    ) -> None:
        sent = len(fake.requests)
        with pytest.raises(RainbirdConfigurationError, match="raelog must not be empty"):
            client.create_map("Nothing")
        assert len(fake.requests) == sent

    @pytest.mark.anyio
    async def test_async_rblang_keyword_warns(
        self, aclient: AsyncRainbird, fake: FakeRainbird
    ) -> None:
        with pytest.warns(DeprecationWarning, match="rblang=") as rec:
            await aclient.create_map("Old", rblang=RBLANG)
        _single_warning(rec)
        assert fake.last.json == {"rblang": RBLANG, "name": "Old"}

    @pytest.mark.anyio
    async def test_async_both_spellings_raise(self, aclient: AsyncRainbird) -> None:
        with pytest.raises(RainbirdConfigurationError, match="not both"):
            await aclient.create_map("Both", raelog=RBLANG, rblang=RBLANG)


class TestKnowledgeMapSourceRblang:
    def test_attribute_alias_warns(self, client: Rainbird) -> None:
        source = client.get_map_source(KM_ID)
        with pytest.warns(DeprecationWarning, match=r"KnowledgeMapSource\.rblang") as rec:
            old = source.rblang
        _single_warning(rec)
        assert old == source.raelog == RBLANG
        assert source.raw["rblang"] == RBLANG  # the raw API JSON keeps the API's key

    def test_constructor_accepts_rblang_keyword(self) -> None:
        with pytest.warns(DeprecationWarning, match="rblang=") as rec:
            old = KnowledgeMapSource(km_id="km", rblang=RBLANG)
        _single_warning(rec)
        assert old == KnowledgeMapSource(km_id="km", raelog=RBLANG)
        assert old.concepts == [] and old.relationships == [] and old.raw == {}

    def test_positional_constructor_unchanged(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            source = KnowledgeMapSource("km", RBLANG, ["c"], ["r"], {"rblang": RBLANG})
        assert (source.km_id, source.raelog, source.concepts, source.relationships) == (
            "km",
            RBLANG,
            ["c"],
            ["r"],
        )
        assert "raelog=" in repr(source) and "raw=" not in repr(source)

    def test_constructor_needs_a_source(self) -> None:
        with pytest.raises(TypeError, match="raelog"):
            KnowledgeMapSource(km_id="km")
        with pytest.raises(RainbirdConfigurationError, match="not both"):
            KnowledgeMapSource(km_id="km", raelog="a", rblang="b")

    def test_stays_a_frozen_dataclass(self) -> None:
        source = KnowledgeMapSource.from_dict(MAP_SOURCE, km_id="km")
        with pytest.raises(dataclasses.FrozenInstanceError):
            source.raelog = "x"  # type: ignore[misc]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            changed = dataclasses.replace(source, raelog="<rbl:kb/>")
        assert changed.raelog == "<rbl:kb/>" and changed.km_id == "km"
        assert [f.name for f in dataclasses.fields(source)] == [
            "km_id",
            "raelog",
            "concepts",
            "relationships",
            "raw",
        ]

    def test_reads_a_future_raelog_key(self, client: Rainbird, fake: FakeRainbird) -> None:
        fake.map_source_body = {"raelog": RBLANG}
        assert client.get_map_source(KM_ID).raelog == RBLANG
        assert KnowledgeMapSource.from_dict({"raelog": "new", "rblang": "old"}).raelog == "new"
