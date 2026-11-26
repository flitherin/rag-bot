from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    session_id: str = Field(default="default", min_length=1, max_length=128)
    user_id: str | None = Field(default=None, max_length=128)
    roles: list[str] | None = Field(default=None, max_length=20)
    doc_types: list[str] | None = Field(default=None, max_length=10)

    @field_validator("question")
    @classmethod
    def question_must_have_content(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question cannot be blank")
        return value

    @field_validator("roles")
    @classmethod
    def validate_roles(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        roles = {role.strip() for role in value if role.strip()}
        if not roles:
            raise ValueError("At least one role is required")
        return sorted(roles)


class FeedbackRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=128)
    value: Literal[-1, 1]


class IngestRequest(BaseModel):
    path: str | None = Field(default=None, max_length=1024)
    remove_missing: bool = False
