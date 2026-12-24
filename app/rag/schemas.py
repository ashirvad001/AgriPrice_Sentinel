"""Only public document identifiers and citations cross the HTTP boundary."""
from datetime import date
import re
from typing import Literal
from urllib.parse import urlsplit

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator


class Closed(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)


def digest(data: bytes) -> str:
    import hashlib
    return hashlib.sha256(data).hexdigest()


class Source(Closed):
    document_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,79}$")
    title: str = Field(min_length=1, max_length=350)
    publisher: str = Field(min_length=1, max_length=200)
    url: str = Field(max_length=600)
    published: date | None = None
    effective_from: date | None = None
    effective_until: date | None = None
    language: str = Field(pattern=r"^[a-z]{2,3}$")
    version: str = Field(min_length=1, max_length=80)
    retrieved_at: AwareDatetime
    fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("url")
    @classmethod
    def official_origin(cls, value):
        parsed = urlsplit(value)
        if (parsed.scheme != "https" or not re.fullmatch(r"[a-z0-9.-]+\.(gov|nic)\.in", parsed.netloc)
                or parsed.fragment or "\\" in value or any(c.isspace() for c in value)):
            raise ValueError("Use a canonical public Indian government HTTPS URL")
        return value

    @model_validator(mode="after")
    def valid_period(self):
        if self.effective_from and self.effective_until and self.effective_from > self.effective_until:
            raise ValueError("Invalid effective period")
        return self


class Section(Closed):
    heading: str = Field(min_length=1, max_length=500)
    page: int | None = Field(None, gt=0)
    text: str = Field(min_length=1)


class Passage(Section):
    passage_id: str
    source: Source


class Search(Closed):
    query: str = Field(min_length=2, max_length=500)
    method: Literal["semantic", "lexical", "hybrid"] = "hybrid"
    top_k: int | None = Field(None, ge=1, le=20)
    document_id: str | None = Field(None, pattern=r"^[a-z0-9][a-z0-9_-]{0,79}$")
    publisher: str | None = Field(None, min_length=1, max_length=200)
    language: str | None = Field(None, pattern=r"^[a-z]{2,3}$")
    effective_on: date | None = None


class Citation(Closed):
    passage_id: str
    source: Source
    page: int | None
    section: str
    excerpt: str
    score: float


class Results(Closed):
    status: Literal["evidence", "insufficient_evidence"]
    index_version: str
    references: list[Citation]
    untrusted_reference_only: Literal[True] = True
