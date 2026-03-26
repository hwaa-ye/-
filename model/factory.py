from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional
try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None
from langchain_core.embeddings import Embeddings
from langchain_core.embeddings import FakeEmbeddings
from langchain_community.chat_models.tongyi import BaseChatModel
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.chat_models.tongyi import ChatTongyi
from utils.config_handler import rag_conf


class BaseModelFactory(ABC):
    @abstractmethod
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        pass


class ChatModelFactory(BaseModelFactory):
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        return ChatTongyi(model=rag_conf["chat_model_name"])


class EmbeddingsFactory(BaseModelFactory):
    def generator(self) -> Optional[Embeddings | BaseChatModel]:
        return DashScopeEmbeddings(model=rag_conf["embedding_model_name"])


if load_dotenv is not None:
    project_root = Path(__file__).resolve().parents[1]
    load_dotenv(dotenv_path=project_root / ".env", override=False)
    load_dotenv(dotenv_path=project_root / ".venv" / ".env", override=False)

try:
    chat_model = ChatModelFactory().generator()
except Exception:
    chat_model = None

try:
    embed_model = EmbeddingsFactory().generator()
except Exception:
    embed_model = FakeEmbeddings(size=1536)
