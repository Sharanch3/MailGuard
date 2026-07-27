import os

import dagshub
from dotenv import load_dotenv
from mlflow import MlflowClient

from app.utility import load_model_from_mr

load_dotenv()



def test_load_model_from_mr():

    token = os.environ["DAGSHUB_PAT"]

    dagshub.auth.add_app_token(token)

    dagshub.init(repo_owner="Sharanch3", repo_name="MailGuard", mlflow=True)

    client = MlflowClient()

    model_name = "MailGuard-API"
    versions = client.search_model_versions(f"name='{model_name}'")

    version = max(int(v.version) for v in versions)

    model = load_model_from_mr(model_name=model_name, model_version=version)

    assert model is not None



