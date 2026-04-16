"""Abstract base for all SYNDRA agents."""

from abc import ABC, abstractmethod
from typing import Any

from config import SYNDRAConfig
from utils.llm import LLMClient
from utils.data import DataProfile


class BaseAgent(ABC):
    def __init__(self, config: SYNDRAConfig, llm: LLMClient):
        self.config = config
        self.llm = llm

    @abstractmethod
    def generate(self, *args, **kwargs) -> Any:
        ...

    # Shared system preamble injected into every agent call
    @staticmethod
    def _system() -> str:
        return (
            "You are an expert AI agent in a fairness-aware synthetic tabular data "
            "generation framework called SYNDRA. Your goal is to help produce training "
            "data that reduces algorithmic bias while maintaining statistical realism."
        )
