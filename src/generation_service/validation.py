from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000, description="Question about indexed documents.")
    limit: int = Field(default=3, ge=1, le=10, description="Maximum matching PDF pages to retrieve.")


class PageReference(BaseModel):
    source_filename: str
    page_number: int | None = None
    score: float | None = None


class QueryResponse(BaseModel):
    question: str
    answer: str
    pages_retrieved: int
    images: list[str] = Field(default_factory=list)
    references: list[PageReference] = Field(default_factory=list)


class UploadResponse(BaseModel):
    status: str
    filename: str
    message: str


class DocumentInfo(BaseModel):
    filename: str
    size_bytes: int
    total_pages: int | None = None
    indexed_pages: int = 0
    status: str
    file_sha256: str | None = None
    updated_at: str | None = None
    error: str | None = None


class DocumentsResponse(BaseModel):
    total_documents: int
    total_indexed_pages: int
    documents: list[DocumentInfo] = Field(default_factory=list)


class DeleteDocumentResponse(BaseModel):
    status: str
    filename: str
    deleted_points: int
    message: str
