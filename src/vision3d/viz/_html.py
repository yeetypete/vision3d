"""Turn a Rerun recording into a self-contained HTML page."""

import base64
import html
from typing import Literal

try:
    import rerun as rr
except ImportError as e:
    msg = "rerun-sdk is required for visualization. Install with: pip install vision3d[viz]"
    raise ImportError(msg) from e

# The viewer's Wasm exceeds jsDelivr's 50 MB file limit, so it is loaded from
# unpkg. The snake_case viewer API is the one every supported SDK version has.
_TEMPLATE = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  html, body {{ margin: 0; height: 100%; overflow: hidden; background: #0d1011; }}
  #viewer {{ width: 100%; height: 100%; }}
  #status {{ position: absolute; inset: 0; display: grid; place-items: center;
            color: #cad8de; font: 14px sans-serif; }}
</style>
</head>
<body>
<div id="status">Loading the Rerun viewer…</div>
<div id="viewer"></div>
<script id="rrd" type="application/octet-stream">{rrd}</script>
<script type="module">
const status = document.getElementById("status");
try {{
  const {{ WebViewer }} = await import(
    "https://unpkg.com/@rerun-io/web-viewer@{version}/index.js"
  );
  const encoded = document.getElementById("rrd").textContent;
  const response = await fetch(`data:application/octet-stream;base64,${{encoded}}`);
  const rrd = new Uint8Array(await response.arrayBuffer());
  const viewer = new WebViewer();
  await viewer.start(null, document.getElementById("viewer"), {{
    width: "100%",
    height: "100%",
    hide_welcome_screen: true,
    render_backend: "{render_backend}",
  }});
  const channel = viewer.open_channel("rrd");
  channel.send_rrd(rrd);
  channel.close();
  status.remove();
}} catch (error) {{
  status.textContent = `Cannot start the Rerun viewer: ${{error}}`;
  throw error;
}}
</script>
</body>
</html>
"""


def rrd_to_html(
    rrd: bytes,
    *,
    title: str = "Rerun",
    render_backend: Literal["webgl", "webgpu"] = "webgl",
) -> str:
    """Build an HTML page that shows a Rerun recording in the Rerun web viewer.

    The recording is embedded in the page as base64. The page loads
    ``@rerun-io/web-viewer`` from unpkg, pinned to the installed Rerun SDK
    version, so it needs internet access but no server. It can be opened as a
    file or shown in a sandboxed iframe, e.g. as an MLflow artifact or with
    ``wandb.Html``.

    Example::

        rec = rr.RecordingStream("predictions")
        stream = rec.memory_recording()
        log_sample(inputs, targets, recording=rec)
        Path("sample.html").write_text(rrd_to_html(stream.drain_as_bytes()))

    Args:
        rrd: The recording, e.g. from
            :meth:`rerun.MemoryRecording.drain_as_bytes`. Each
            drain returns only what was logged since the previous one, so
            concatenate them in order to keep a growing recording whole.
        title: Page title.
        render_backend: Renderer of the viewer. WebGPU is often unavailable
            in iframes.

    Returns:
        The HTML page.
    """
    return _TEMPLATE.format(
        title=html.escape(title),
        rrd=base64.b64encode(rrd).decode("ascii"),
        version=rr.__version__,
        render_backend=render_backend,
    )
