"""Tests of the scoring page, through real HTTP requests."""

import json
import urllib.error
import urllib.request
from threading import Thread

import pandas as pd
import pytest

from ml.benchmark.rate_images import Ratings, make_server


@pytest.fixture
def site(tmp_path):
    (tmp_path / "ratings").mkdir()
    for code in ("aaa", "bbb"):
        (tmp_path / "ratings" / f"{code}.jpg").write_bytes(code.encode())
    (tmp_path / "ratings_template.csv").write_text(
        "rating_id,picture,rating\naaa,ratings/aaa.jpg,\nbbb,ratings/bbb.jpg,\n"
    )
    (tmp_path / "ratings_key.csv").write_text("rating_id,method\naaa,secret\n")
    server = make_server(Ratings(tmp_path), port=0)
    Thread(target=server.serve_forever, daemon=True).start()

    def call(path, data=None, kind="application/json"):
        url = f"http://127.0.0.1:{server.server_port}{path}"
        body = None if data is None else json.dumps(data).encode()
        request = urllib.request.Request(url, body, {"Content-Type": kind})
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.read()

    call.folder = tmp_path
    yield call
    server.shutdown()
    server.server_close()


def test_scores_are_saved_and_found_again(site):
    assert b"Rate the pictures" in site("/")
    assert site("/picture/bbb") == b"bbb"
    site("/rate", {"id": "bbb", "rating": 4})
    saved = pd.read_csv(site.folder / "ratings.csv")
    assert saved["rating"].tolist()[1] == 4 and saved["rating"].isna()[0]
    assert Ratings(site.folder).items()[1] == {"id": "bbb", "rating": 4}
    site("/rate", {"id": "bbb", "rating": None})
    assert Ratings(site.folder).items()[1]["rating"] is None


@pytest.mark.parametrize(
    "data",
    [
        {"id": "aaa", "rating": 6},
        {"id": "aaa", "rating": "5"},
        {"id": "x", "rating": 3},
    ],
)
def test_wrong_scores_are_refused(site, data):
    with pytest.raises(urllib.error.HTTPError, match="400"):
        site("/rate", data)
    assert not (site.folder / "ratings.csv").exists()


def test_the_methods_stay_hidden(site):
    assert b"secret" not in site("/items")
    for path in ("/picture/../ratings_key.csv", "/ratings_key.csv"):
        with pytest.raises(urllib.error.HTTPError, match="404"):
            site(path)


def test_other_sites_cannot_send_scores(site):
    with pytest.raises(urllib.error.HTTPError, match="415"):
        site("/rate", {"id": "aaa", "rating": 1}, kind="text/plain")
