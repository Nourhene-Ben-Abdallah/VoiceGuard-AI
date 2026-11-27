from huggingface_hub import HfApi

REPO = "nounou567/vishing-detection-models"

api = HfApi()
api.create_repo(REPO, repo_type="model", private=True, exist_ok=True)

api.upload_folder(
    repo_id=REPO,
    repo_type="model",
    folder_path="models",
    commit_message="Ajout des modèles XLM-R et des têtes audio",
)