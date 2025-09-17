"""Entry point for rag-chatbot server."""

import uvicorn
from fastapi import FastAPI

from src import __version__

app = FastAPI(
    title="RAG Chatbot",
    description=(
        "A Retrieval-Augmented Generation Chatbot for CS 1980 capstone project "
        "at the University of Pittsburgh."
    ),
    version=__version__,
)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5460)
