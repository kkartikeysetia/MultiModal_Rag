# """Vision-capable answer generation over retrieved PDF page images."""

# import os
# from typing import Any

# from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_core.messages import HumanMessage, SystemMessage


# class GeminiRAG:
#     def __init__(self, model_name: str | None = None, temperature: float = 0.1):
#         api_key = os.environ.get("GEMINI_API_KEY")
#         if not api_key:
#             raise ValueError("GEMINI_API_KEY environment variable not set.")

#         self.model_name = model_name or os.getenv("GEMINI_GENERATION_MODEL", "gemini-3.5-flash-lite")
#         self.llm = ChatGoogleGenerativeAI(
#             model=self.model_name,
#             temperature=temperature,
#             google_api_key=api_key,
#         )
#         self.system_prompt = (
#             "You are a careful multimodal document question-answering assistant. "
#             "The user provides retrieved page images from PDFs. Read visible text, tables, "
#             "charts, diagrams, labels, and figures in those images. Answer only from the "
#             "provided pages. Do not invent missing values. If the pages do not contain "
#             "the answer, clearly say that the available document context is insufficient. "
#             "Cite supporting sources using the exact filename and page number shown before "
#             "each image, for example [sample.pdf, page 2]. If multiple pages support the "
#             "answer, cite each relevant page. Keep answers clear and concise."
#         )

#     def answer_question(self, question: str, pages: list[dict[str, Any]] | list[str]) -> str:
#         content: list[dict[str, Any] | str] = [{"type": "text", "text": question}]

#         for index, page in enumerate(pages, start=1):
#             if isinstance(page, str):
#                 image_b64 = page
#                 source_label = f"Retrieved page {index}; source metadata unavailable."
#             else:
#                 image_b64 = page["image_base64"]
#                 filename = page.get("source_filename", "Unknown document")
#                 page_number = page.get("page_number", "unknown")
#                 source_label = f"Source: {filename}, page {page_number}."

#             content.append({"type": "text", "text": source_label})
#             content.append(
#                 {
#                     "type": "image_url",
#                     "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
#                 }
#             )

#         messages = [
#             SystemMessage(content=self.system_prompt),
#             HumanMessage(content=content),
#         ]
#         response = self.llm.invoke(messages)
#         if isinstance(response.content, str):
#             return response.content
#         return str(response.content)


"""Vision-capable answer generation over retrieved PDF page images."""

import os
from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage


def extract_response_text(content: Any) -> str:
    """
    Extract readable text from Gemini/LangChain response content.

    Ignores metadata such as signatures and other non-text fields.
    """

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, dict):
        text = content.get("text")
        return text.strip() if isinstance(text, str) else ""

    if isinstance(content, list):
        text_parts = []

        for block in content:
            if isinstance(block, str):
                text_parts.append(block)

            elif isinstance(block, dict):
                block_text = block.get("text")

                if isinstance(block_text, str):
                    text_parts.append(block_text)

            else:
                # Support LangChain content block objects.
                block_text = getattr(block, "text", None)

                if isinstance(block_text, str):
                    text_parts.append(block_text)

        return "\n".join(
            part.strip()
            for part in text_parts
            if part.strip()
        )

    return ""


class GeminiRAG:

    def __init__(
        self,
        model_name: str | None = None,
        temperature: float = 0.1
    ):
        api_key = os.environ.get("GEMINI_API_KEY")

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY environment variable not set."
            )

        self.model_name = (
            model_name
            or os.getenv(
                "GEMINI_GENERATION_MODEL",
                "gemini-3.5-flash-lite"
            )
        )

        self.llm = ChatGoogleGenerativeAI(
            model=self.model_name,
            temperature=temperature,
            google_api_key=api_key,
        )

        self.system_prompt = (
            "You are a careful multimodal document question-answering assistant. "
            "The user provides retrieved page images from PDFs. Read visible text, tables, "
            "charts, diagrams, labels, and figures in those images. Answer only from the "
            "provided pages. Do not invent missing values. If the pages do not contain "
            "the answer, clearly say that the available document context is insufficient. "
            "Cite supporting sources using the exact filename and page number shown before "
            "each image, for example [sample.pdf, page 2]. If multiple pages support the "
            "answer, cite each relevant page. Keep answers clear and concise."
        )

    def answer_question(
        self,
        question: str,
        pages: list[dict[str, Any]] | list[str]
    ) -> str:

        content: list[dict[str, Any] | str] = [
            {
                "type": "text",
                "text": question
            }
        ]

        for index, page in enumerate(pages, start=1):

            if isinstance(page, str):
                image_b64 = page
                source_label = (
                    f"Retrieved page {index}; "
                    "source metadata unavailable."
                )

            else:
                image_b64 = page["image_base64"]

                filename = page.get(
                    "source_filename",
                    "Unknown document"
                )

                page_number = page.get(
                    "page_number",
                    "unknown"
                )

                source_label = (
                    f"Source: {filename}, page {page_number}."
                )

            content.append(
                {
                    "type": "text",
                    "text": source_label
                }
            )

            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{image_b64}"
                    }
                }
            )

        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=content),
        ]

        response = self.llm.invoke(messages)

        # Extract readable answer and discard Gemini metadata.
        answer = extract_response_text(response.content)

        if not answer:
            raise ValueError(
                "Gemini returned no readable text."
            )

        return answer
