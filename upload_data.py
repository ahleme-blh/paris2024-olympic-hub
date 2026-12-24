import wandb

run = wandb.init(project="paris2024-olympics", job_type="dataset-upload")
art = wandb.Artifact("olympic-country-features", type="dataset",
                     description="206 pays : features + medailles (Paris 2024)")
art.add_file("data/country_features.csv")
art.add_file("data/medals_clean.csv")
run.log_artifact(art)
run.finish()