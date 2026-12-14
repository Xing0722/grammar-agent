from pydantic import BaseModel, Field


class GrammarAnswer(BaseModel):
    """对德语语法问题的回答。"""

    found: bool = Field(description="资料中是否有答案")
    answer: str = Field(description="中文回答,德语例句保持原文;资料中没有时写“资料中没有找到相关内容”")
    citations: list[str] = Field(default_factory=list, description="支持回答的小节号,例如 ['6.3']")
