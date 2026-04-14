from abc import ABC, abstractmethod

class BaseModel(ABC):
    @abstractmethod
    def validate(self) -> bool:
        pass

class UserModel(BaseModel):
    def __init__(self, name: str, email: str):
        self.name = name
        self.email = email

    def validate(self) -> bool:
        return "@" in self.email

    def display(self) -> str:
        return f"{self.name} <{self.email}>"
