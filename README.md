# rag-chatbot

RAG Chatbot for CS 1980 at the University of Pittsburgh (sponsored by CGI).

## Setup

1. Clone the repo:

   ```shell
   git clone https://github.com/pitt-cs1980-rag-chatbot/rag-chatbot.git
   cd rag-chatbot
   ```

2. (Optional) Open in VSCode [Dev Containers](https://code.visualstudio.com/docs/remote/containers).

    Dev Containers automatically sets up all dependencies and IDE settings for you. You can skip to step 4 if you use Dev Containers.

3. (Manual) Set up a Python virtual environment with [`uv`](https://docs.astral.sh/uv/):

    ```shell
    uv sync --all-groups --all-packages
    ``` 

4. Edit environment variables in `.env` as needed. See [`.env.example`](./.env.example) and [`src/config/settings.py`](./src/config/settings.py) for details.

## Backend (FastAPI)

Start the API server:

```shell
uv run python main.py
```

The API will listen on `http://localhost:5460` by default.

The FastAPI backend code is under [`src/`](./src/).

Visit `http://localhost:5460/docs` and `http://localhost:5460/redoc` for the interactive API docs.

## Frontend (Streamlit)

Start the Streamlit frontend:

```shell
uv run streamlit run main_st.py
```

The Streamlit frontend code is under [`frontend/`](./frontend/).

By default, the frontend talks to `http://localhost:5460/api/v1`. You can override via the `RAG_FRONTEND_API_BASE_URL` environment variable.

