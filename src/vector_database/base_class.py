from abc import ABC, abstractmethod
from typing import List


class BaseVectorDB(ABC):

    @abstractmethod
    def add_docs(self, docs):
        pass

    @abstractmethod
    def retrieve(self, query: str):
        pass
