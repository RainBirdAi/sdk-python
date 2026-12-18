"""Map drafts, versions and the live version (undocumented engine-router endpoints).

``update_draft()`` (``PUT /maps/{kmID}/draft``), ``create_version()`` (``POST
/maps/{kmID}/versions``), ``set_live()`` (``PUT /maps/{kmID}/live``) and
``get_map_source(version=...)`` (``GET /analysis/file/{kmID}?version=``), sync and async.
"""

from __future__ import annotations

import pytest

from rainbird_ai import (
    AsyncRainbird,
    BadRequestError,
    MapCompileError,
    MapVersion,
    NotFoundError,
    Rainbird,
    RainbirdConfigurationError,
    ServerError,
    UnexpectedResponseError,
    ValidationResult,
    _ops,
)
from rainbird_ai._http import UNSET
from rainbird_ai._ops import COMPILE_TIMEOUT
from tests.conftest import (
    API_KEY,
    BASE_URL,
    KM_ID,
    RBLANG,
    VALIDATE_ERROR,
    VALIDATE_OK,
    FakeRainbird,
)

NEW_RAELOG = RBLANG.replace(
    '<concept name="Language"',
    '<concept name="Country" type="string"/>\n    <concept name="Language"',
)


def _sent_nothing(fake: FakeRainbird, before: int) -> bool:
    return len(fake.requests) == before


class TestUpdateDraft:
    def test_saves_the_draft_and_returns_the_report(
        self, client: Rainbird, fake: FakeRainbird
    ) -> None:
        result = client.update_draft(KM_ID, NEW_RAELOG)
        assert isinstance(result, ValidationResult)
        assert result.valid is True and result.raw == VALIDATE_OK
        assert len(result.warnings) == 2
        last = fake.last
        assert (last.method, last.path) == ("PUT", f"/maps/{KM_ID}/draft")
        assert last.json == {"rblang": NEW_RAELOG}
        assert last.headers["version"] == "v1"
        assert last.headers["x-api-key"] == API_KEY
        assert client.get_map_source(KM_ID).raelog == NEW_RAELOG

    def test_raelog_that_does_not_compile_raises_and_keeps_the_draft(
        self, client: Rainbird, fake: FakeRainbird
    ) -> None:
        with pytest.raises(MapCompileError) as info:
            client.update_draft(KM_ID, "<kb>not raelog</kb>")
        err = info.value
        assert isinstance(err, BadRequestError) and err.status_code == 400
        assert err.message == "Raelog does not compile: root element must be rbl:kb"
        assert err.result.valid is False and err.result.raw == VALIDATE_ERROR
        assert err.result.errors[0].line == 1
        assert fake.drafts == {}
        assert client.get_map_source(KM_ID).raelog == RBLANG

    def test_a_2xx_that_says_invalid_still_raises(
        self, client: Rainbird, fake: FakeRainbird
    ) -> None:
        # The engine answers 400 for this; never report a 200 "valid": false as a saved draft.
        fake.fail_next(200, VALIDATE_ERROR)
        with pytest.raises(MapCompileError) as info:
            client.update_draft(KM_ID, NEW_RAELOG)
        err = info.value
        assert err.status_code == 200
        assert err.message == "Raelog does not compile: line 1: root element must be rbl:kb"
        assert err.result.valid is False and err.result.raw == VALIDATE_ERROR
        assert (err.method, err.url) == ("PUT", f"{BASE_URL}/maps/{KM_ID}/draft")

    def test_empty_raelog_is_refused_before_any_request(
        self, client: Rainbird, fake: FakeRainbird
    ) -> None:
        before = len(fake.requests)
        with pytest.raises(RainbirdConfigurationError, match="raelog must not be empty"):
            client.update_draft(KM_ID, "  ")
        assert _sent_nothing(fake, before)

    def test_unknown_map_is_not_found(self, client: Rainbird) -> None:
        with pytest.raises(NotFoundError, match="map not found"):
            client.update_draft("00000000-0000-0000-0000-000000000000", RBLANG)

    def test_put_is_not_retried_on_502(self, client: Rainbird, fake: FakeRainbird) -> None:
        fake.fail_next(502, {"error": "bad gateway"})
        with pytest.raises(ServerError):  # PUT follows the POST rules: 429/503 only
            client.update_draft(KM_ID, RBLANG)
        assert len(fake.calls("draft")) == 1

    def test_compiling_calls_use_the_long_timeout(self) -> None:
        assert COMPILE_TIMEOUT > 300  # the server allows 5 minutes to compile
        assert _ops.update_draft(KM_ID, RBLANG).timeout == COMPILE_TIMEOUT
        assert _ops.validate_raelog(RBLANG).timeout == COMPILE_TIMEOUT
        assert _ops.create_version(KM_ID).timeout == COMPILE_TIMEOUT  # it compiles the draft
        assert _ops.set_live(KM_ID, 1).timeout is UNSET
        assert _ops.map_source(KM_ID).timeout is UNSET


class TestCreateVersion:
    def test_saves_numbered_versions(self, client: Rainbird, fake: FakeRainbird) -> None:
        first = client.create_version(KM_ID, "First release")
        second = client.create_version(KM_ID)
        assert isinstance(first, MapVersion)
        assert (first.km_id, first.version, second.version) == (KM_ID, 1, 2)
        assert first.km_version_id == fake.map_versions[KM_ID][0]["uuid"]
        assert first.raw == {"version": 1, "uuid": first.km_version_id}
        posts = fake.calls("versions")
        assert [r.json for r in posts] == [{"message": "First release"}, {}]
        assert posts[0].method == "POST" and posts[0].headers["version"] == "v1"

    def test_message_limit_is_checked_before_any_request(
        self, client: Rainbird, fake: FakeRainbird
    ) -> None:
        assert client.create_version(KM_ID, "x" * 2000).version == 1
        before = len(fake.requests)
        with pytest.raises(RainbirdConfigurationError, match="longer than 2000"):
            client.create_version(KM_ID, "x" * 2001)
        with pytest.raises(RainbirdConfigurationError, match="must be a string"):
            client.create_version(KM_ID, 5)  # type: ignore[arg-type]
        assert _sent_nothing(fake, before)

    def test_draft_that_does_not_compile_raises(self, client: Rainbird, fake: FakeRainbird) -> None:
        fake.fail_next(400, VALIDATE_ERROR)
        with pytest.raises(MapCompileError) as info:
            client.create_version(KM_ID, "broken")
        assert info.value.result.errors[0].message == "root element must be rbl:kb"
        assert fake.map_versions == {}

    def test_body_without_a_version_is_unexpected(
        self, client: Rainbird, fake: FakeRainbird
    ) -> None:
        fake.fail_next(201, {"uuid": "x"})
        with pytest.raises(UnexpectedResponseError, match="'version'"):
            client.create_version(KM_ID)

    def test_version_uuid_in_place_of_the_map_id_is_not_found(
        self, client: Rainbird, fake: FakeRainbird
    ) -> None:
        fake.fail_next(404, {"error": "File not found"})
        with pytest.raises(NotFoundError, match="File not found"):
            client.create_version("some-version-uuid")


class TestMapVersionModel:
    def test_from_dict_without_a_version_raises_an_sdk_error(self) -> None:
        with pytest.raises(UnexpectedResponseError, match="version number"):
            MapVersion.from_dict({"uuid": "x"})
        with pytest.raises(UnexpectedResponseError):
            MapVersion.from_dict({"version": True})
        with pytest.raises(UnexpectedResponseError):  # only the API's own "version" key counts
            MapVersion.from_dict({"number": 3, "uuid": "x"})

    def test_from_dict(self) -> None:
        version = MapVersion.from_dict({"version": 3, "uuid": "u"}, km_id="km")
        assert (version.km_id, version.version, version.km_version_id) == ("km", 3, "u")


class TestSetLive:
    def test_makes_a_saved_version_live(self, client: Rainbird, fake: FakeRainbird) -> None:
        client.update_draft(KM_ID, NEW_RAELOG)
        saved = client.create_version(KM_ID, "v1")
        live = client.set_live(KM_ID, saved.version)
        assert live == MapVersion(
            km_id=KM_ID,
            version=1,
            km_version_id=saved.km_version_id,
            raw={"version": 1, "uuid": saved.km_version_id},
        )
        assert (fake.last.method, fake.last.path) == ("PUT", f"/maps/{KM_ID}/live")
        assert fake.last.json == {"version": 1}
        assert client.set_live(KM_ID, 1).version == 1  # repeating it succeeds
        assert client.get_map_source(KM_ID, version="auto").raelog == NEW_RAELOG

    @pytest.mark.parametrize("bad", [0, -1, True, "1", 1.0, None])
    def test_bad_versions_are_refused_before_any_request(
        self, client: Rainbird, fake: FakeRainbird, bad: object
    ) -> None:
        before = len(fake.requests)
        with pytest.raises(RainbirdConfigurationError, match="version"):
            client.set_live(KM_ID, bad)  # type: ignore[arg-type]
        assert _sent_nothing(fake, before)

    def test_unknown_version_is_not_found(self, client: Rainbird) -> None:
        with pytest.raises(NotFoundError, match="Can't find Version"):
            client.set_live(KM_ID, 99)


class TestGetMapSourceVersion:
    @pytest.mark.parametrize(
        ("version", "sent"),
        [
            ("auto", "auto"),
            (" Auto ", "auto"),
            ("draft", "draft"),
            ("DRAFT", "draft"),
            (0, "0"),
            ("0", "0"),
            (" 00 ", "0"),  # a numeric string, e.g. from a config file
        ],
    )
    def test_version_parameter(
        self, client: Rainbird, fake: FakeRainbird, version: int | str, sent: str
    ) -> None:
        assert client.get_map_source(KM_ID, version=version).raelog == RBLANG
        assert fake.last.params == {"version": sent}

    def test_no_version_sends_no_parameter(self, client: Rainbird, fake: FakeRainbird) -> None:
        client.get_map_source(KM_ID)
        assert fake.last.params == {}

    def test_numbered_versions(self, client: Rainbird, fake: FakeRainbird) -> None:
        client.create_version(KM_ID)
        client.update_draft(KM_ID, NEW_RAELOG)
        assert client.get_map_source(KM_ID, version=1).raelog == RBLANG
        assert fake.last.params == {"version": "1"}
        assert client.get_map_source(KM_ID, version="draft").raelog == NEW_RAELOG
        with pytest.raises(NotFoundError, match="Can't find Version"):
            client.get_map_source(KM_ID, version=2)

    @pytest.mark.parametrize("bad", ["latest", "-1", "\u00b2", "1.5", -1, True, 1.5])
    def test_bad_versions_are_refused_before_any_request(
        self, client: Rainbird, fake: FakeRainbird, bad: object
    ) -> None:
        before = len(fake.requests)
        with pytest.raises(RainbirdConfigurationError, match="version"):
            client.get_map_source(KM_ID, version=bad)  # type: ignore[arg-type]
        assert _sent_nothing(fake, before)


@pytest.mark.anyio
class TestAsync:
    async def test_full_lifecycle(self, aclient: AsyncRainbird, fake: FakeRainbird) -> None:
        report = await aclient.update_draft(KM_ID, NEW_RAELOG)
        assert report.valid
        saved = await aclient.create_version(KM_ID, "async")
        live = await aclient.set_live(KM_ID, saved.version)
        assert (saved.version, live.version, live.km_version_id) == (1, 1, saved.km_version_id)
        source = await aclient.get_map_source(KM_ID, version="auto")
        assert source.raelog == NEW_RAELOG
        assert fake.last.params == {"version": "auto"}

    async def test_compile_failure(self, aclient: AsyncRainbird) -> None:
        with pytest.raises(MapCompileError):
            await aclient.update_draft(KM_ID, "<kb/>")

    async def test_bad_live_version(self, aclient: AsyncRainbird) -> None:
        with pytest.raises(RainbirdConfigurationError):
            await aclient.set_live(KM_ID, 0)
