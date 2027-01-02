"""Deploy the chat app to a Hugging Face Space (free CPU hosting, works on phone + laptop).

    export HF_TOKEN=hf_...                       # write token, never commit it
    export HF_SPACE_ID=your-user/QuantumWallop   # the Space to create/update
    export HF_REPO_ID=your-user/QuantumWallop    # optional: trained model repo the app loads
    python scripts/deploy_space.py

Set APP_PASSWORD as a Space secret if you want the app to require a login.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent

SPACE_README = """---
title: QuantumWallop
emoji: ⚛️
thumbnail: https://raw.githubusercontent.com/eren1907sngr-blip/QuantumWallop/main/assets/logo.png
colorFrom: indigo
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
license: other
license_name: atmaca-protected-software-license-2.0
license_link: https://github.com/eren1907sngr-blip/QuantumWallop/blob/main/LICENSE
short_description: Chat with a hybrid quantum-classical fraud detector
---

# QuantumWallop chat

Talk to a hybrid quantum-classical (PyTorch + PennyLane) fraud detection model.
Open the same room on your phone and laptop to share one live conversation.

Code: https://github.com/eren1907sngr-blip/QuantumWallop · Research demo, not financial advice.
"""

SPACE_REQUIREMENTS = """torch
pennylane>=0.38
scikit-learn>=1.4
pandas>=2.0
huggingface_hub>=0.23
pyyaml>=6.0
gradio>=6.0
"""


def main() -> None:
    token, space = os.environ.get("HF_TOKEN"), os.environ.get("HF_SPACE_ID")
    if not token or not space:
        raise SystemExit("Set HF_TOKEN and HF_SPACE_ID first.")
    api = HfApi(token=token)
    api.create_repo(space, repo_type="space", space_sdk="gradio", exist_ok=True)
    if os.environ.get("HF_REPO_ID"):
        api.add_space_variable(space, "HF_REPO_ID", os.environ["HF_REPO_ID"])
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "README.md").write_text(SPACE_README)
        (Path(tmp) / "requirements.txt").write_text(SPACE_REQUIREMENTS)
        api.upload_folder(repo_id=space, repo_type="space", folder_path=tmp,
                          commit_message="Space metadata")
    api.upload_folder(repo_id=space, repo_type="space", folder_path=str(ROOT),
                      allow_patterns=["app.py", "config.yaml", "src/*.py", "assets/*.png", "assets/app/*", "assets/api-docs/*"],
                      commit_message="Deploy QuantumWallop chat app")
    print(f"Deployed: https://huggingface.co/spaces/{space}")


if __name__ == "__main__":
    main()
