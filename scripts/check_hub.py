from huggingface_hub import HfApi, snapshot_download
import joblib

REPO = "nounou567/vishing-detection-models"

for f in HfApi().list_repo_files(REPO):
    print(f)

path = snapshot_download(REPO, local_dir="test_download")
head = joblib.load(f"{path}/head_audio_reference.joblib")
print(type(head))