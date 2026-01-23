RESPONSE_GRADE_PROMPT = """
You are a grader assessing an LLM response relative to a set of retrieved context.
Here is the user question: {question}
Here is the retrieved context: {context}
Here is the generated response: {generated_response}

Determine the status of the response based on the following criteria:
1. 'insufficient': The response explicitly states that the context does not contain enough information to answer the question (e.g., "I am sorry," "Data not found," "Context is insufficient").
2. 'hallucinated': The response attempts to answer the question, but the information is NOT supported by the retrieved context.
3. 'grounded': The response answers the question and is fully supported by the retrieved context.

Return the status as a single string.
"""