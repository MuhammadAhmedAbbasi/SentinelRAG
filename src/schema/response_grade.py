from pydantic import BaseModel, Field

class ResponseGrade(BaseModel):
    """Assessment of the generated response."""
    status: str = Field(
        description="The status of the response. Options: 'grounded' (fully supported by context), 'hallucinated' (claims not in context), or 'insufficient' (states context is missing/cannot answer)."
    )