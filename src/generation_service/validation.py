from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000, description="Question about the indexed documents.")
    limit: int = Field(default=3, ge=1, le=10, description="Maximum number of matching PDF pages to retrieve.")


class PageReference(BaseModel):
    source_filename: str
    page_number: int | None = None
    score: float | None = None


class QueryResponse(BaseModel):
    question: str
    answer: str
    pages_retrieved: int
    images: list[str] = Field(default_factory=list, description="Base64-encoded retrieved PDF page images.")
    references: list[PageReference] = Field(default_factory=list, description="Source file and page for each retrieved image.")


class UploadResponse(BaseModel):
    status: str
    filename: str
    message: str
