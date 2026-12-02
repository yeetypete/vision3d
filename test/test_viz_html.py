"""Tests for :func:`vision3d.viz.rrd_to_html`."""

import base64
import re
from typing import Literal

import pytest
import rerun as rr

from vision3d.viz import rrd_to_html

# The page holds no tensors.
pytestmark = pytest.mark.skip_device("cuda")


def _recording() -> bytes:
    rec = rr.RecordingStream("test")
    stream = rec.memory_recording()
    rr.log("points", rr.Points3D([[0.0, 0.0, 0.0]]), static=True, recording=rec)
    rec.set_time("step", sequence=1)
    rr.log("points", rr.Points3D([[1.0, 2.0, 3.0]]), recording=rec)
    return stream.drain_as_bytes()


def test_embeds_the_recording() -> None:
    rrd = _recording()
    page = rrd_to_html(rrd)
    match = re.search(
        r'<script id="rrd" type="application/octet-stream">([^<]*)</script>', page
    )
    assert match is not None
    assert base64.b64decode(match.group(1)) == rrd


def test_pins_the_viewer_to_the_sdk_version() -> None:
    page = rrd_to_html(_recording())
    assert f"https://unpkg.com/@rerun-io/web-viewer@{rr.__version__}/index.js" in page


def test_escapes_the_title() -> None:
    page = rrd_to_html(b"", title="<b>runs & steps</b>")
    assert "<title>&lt;b&gt;runs &amp; steps&lt;/b&gt;</title>" in page


@pytest.mark.parametrize("backend", ["webgl", "webgpu"])
def test_sets_the_render_backend(backend: Literal["webgl", "webgpu"]) -> None:
    page = rrd_to_html(b"", render_backend=backend)
    assert f'render_backend: "{backend}"' in page
