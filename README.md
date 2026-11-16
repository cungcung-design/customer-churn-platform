# MLflow

The tracking server uses a local SQLite database. If you have existing runs in
`mlruns`, migrate them once before starting MLflow:

```powershell
.\.venv\Scripts\mlflow.exe migrate-filestore --source .\mlruns --target sqlite:///mlflow.db
```

Start the UI and initialize the experiment in separate terminals:

```powershell
.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

```powershell
.\.venv\Scripts\python.exe .\mlflow_setup.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) to view the experiment.