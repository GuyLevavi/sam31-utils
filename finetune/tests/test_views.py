import sys
from pathlib import Path

import mlflow

sys.path.insert(0, str(Path(__file__).parents[1]))
import views  # noqa: E402


def test_links_are_written_once_and_own_text_stays(tmp_path):
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    client = mlflow.MlflowClient()
    experiment = client.create_experiment("demo", artifact_location=str(tmp_path / "art"), tags={views.NOTE: "my own note"})
    views.write(experiment)
    views.write(experiment)
    tags = client.get_experiment(experiment).tags
    assert tags[views.NOTE].count("**Views:**") == 1 and tags[views.NOTE].endswith("\nmy own note")
    assert {f"mlflow.sharedViewState.{key}" for key in views.VIEWS} <= set(tags)
    assert max(len(value) for value in tags.values()) < 5000  # the longest tag an MLflow server accepts
