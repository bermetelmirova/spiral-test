"""Host the web app on Modal (modal.com) for the team.

    .venv/bin/modal setup                                   # once: log in
    .venv/bin/modal secret create spiral-team SPIRAL_PASSWORD="$(cat .share_password)"   # once
    .venv/bin/modal deploy modal_app.py                     # publish / update

The page opens at https://<workspace>--spiral-test-web.modal.run and asks for
the team password (user name "team").

What is sent to Modal: only the files in FILES (code, trained models, the two
example drawings). Datasets (data/), real test sheets and local settings stay
here. The app sleeps after SLEEP_AFTER_S without visitors, which also wipes
any uploaded photos; Modal only bills while it is awake.
"""

from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REMOTE = "/root/spiral_test"
SLEEP_AFTER_S = 300

FILES = [
    "app.py", "i18n.py",
    "spiral/__init__.py", "spiral/analyze.py", "spiral/cnn.py", "spiral/features.py",
    "spiral/lines.py", "spiral/locate.py", "spiral/preprocess.py",
    "scripts/predict.py",
    "models/features_lr.joblib", "models/healthy_reference.json",
    *[f"models/cnn_fold{k}.pt" for k in range(5)],
    "examples/healthy_example.png", "examples/patient_example.jpg",
]

image = (
    modal.Image.debian_slim(python_version="3.12")
    # The CPU-only build of PyTorch: no GPU here, and it is far smaller.
    .pip_install_from_requirements(str(HERE / "requirements.txt"),
                                   extra_index_url="https://download.pytorch.org/whl/cpu")
    .env({"SPIRAL_HOSTED": "1", "GRADIO_ANALYTICS_ENABLED": "False"})
)
for f in FILES:
    image = image.add_local_file(HERE / f, f"{REMOTE}/{f}")

app = modal.App("spiral-test")


@app.function(
    image=image,
    cpu=1.0,
    memory=2048,                 # the app peaks at about 900 MB
    max_containers=1,            # Gradio needs every visitor on the same copy
    scaledown_window=SLEEP_AFTER_S,
    timeout=600,
    secrets=[modal.Secret.from_name("spiral-team")],   # SPIRAL_PASSWORD
)
@modal.concurrent(max_inputs=50)  # many open pages; checks still run one at a time
@modal.asgi_app()
def web():
    import os
    import sys

    import gradio as gr
    from fastapi import FastAPI

    os.chdir(REMOTE)
    sys.path.insert(0, REMOTE)
    import app as spiral  # loads the models once per wake-up

    return gr.mount_gradio_app(
        FastAPI(), spiral.demo, path="/",
        auth=spiral.team_auth(), auth_message=spiral.AUTH_MESSAGE,
        max_file_size=spiral.MAX_UPLOAD, css=spiral.CSS, theme=spiral.THEME,
    )
