"""Entry point for a Gradio-SDK Hugging Face Space.

Gradio Spaces run `python app.py` and expect a web server on port 7860.
Instead of a Gradio UI, this starts the project's FastAPI app (map UI + API).
"""
import os
import time

try:
    import spaces  # installed on ZeroGPU Spaces; must be imported before other libraries
except ImportError:
    spaces = None

if spaces is not None:
    # ZeroGPU refuses to start unless at least one GPU-decorated function exists.
    # The model runs on CPU; this placeholder is never called, so no GPU quota is used.
    @spaces.GPU(duration=1)
    def _gpu_placeholder():
        return None

# Spaces enable Gradio server-side rendering, which starts a Node.js server on
# port 7860 and blocks our own server there. Our Gradio page doesn't need it.
os.environ["GRADIO_SSR_MODE"] = "False"

# make "today" California time (Spaces run in UTC)
os.environ["TZ"] = "America/Los_Angeles"
if hasattr(time, "tzset"):
    time.tzset()

import uvicorn  # noqa: E402

from api.main import app  # noqa: E402

try:
    import gradio as gr
except ImportError:  # running locally without Gradio: serve the FastAPI app alone
    gr = None

if gr is not None:
    # Mounting a (tiny) Gradio app is what lets ZeroGPU run its startup check:
    # `spaces` adds middleware to mounted apps that reports the GPU function
    # when the server starts. Our map UI stays at "/", this page lives at /gradio.
    with gr.Blocks(title="Beach Bacteria Risk") as demo:
        gr.Markdown(
            "## California Beach Bacteria Risk\n"
            "The interactive map is the main app: **[open the map](/)**. "
            "API docs: **[/docs](/docs)**."
        )
    try:
        app = gr.mount_gradio_app(app, demo, path="/gradio", ssr_mode=False)
    except TypeError:  # older Gradio without the ssr_mode argument
        app = gr.mount_gradio_app(app, demo, path="/gradio")

if __name__ == "__main__":
    port = int(os.environ.get("GRADIO_SERVER_PORT") or os.environ.get("PORT") or 7860)
    uvicorn.run(app, host="0.0.0.0", port=port)
