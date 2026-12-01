from openai.types.chat import ChatCompletionMessageParam

from .hybrid_search import HybridSearch


def _generate_response(
    hybrid_search: HybridSearch,
    query: str,
    results: list[dict],
    mode: str,
) -> str:
    formatted_documents = "\n\n".join(
        f"{result['document'].get('title', '')}: "
        f"{result['document'].get('description', '')}"
        for result in results
    )

    if mode == "rag":
        prompt = (
            "You are a RAG agent for Webflyx, a movie streaming service.\n"
            "Your task is to provide a natural-language answer to the user's query "
            "based on documents retrieved during search.\n"
            "Provide a comprehensive answer that addresses the user's query.\n\n"
            f"Query: {query}\n\n"
            "Documents:\n"
            f"{formatted_documents}\n\n"
            "Answer:"
        )
    else:
        prompt = (
            "Provide information useful to the query below by synthesizing data "
            "from multiple search results in detail.\n\n"
            "The goal is to provide comprehensive information so that users know "
            "what their options are.\n"
            "Your response should be information-dense and concise, with several "
            "key pieces of information about the genre, plot, etc. of each movie.\n\n"
            "This should be tailored to Webflyx users. Webflyx is a movie streaming service.\n\n"
            f"Query: {query}\n\n"
            "Search results:\n"
            f"{formatted_documents}\n\n"
            "Provide a comprehensive 3-4 sentence answer that combines information "
            "from multiple sources:"
        )

    messages: list[ChatCompletionMessageParam] = [
        {"role": "user", "content": prompt}
    ]
    response = hybrid_search.get_openrouter_client().chat.completions.create(
        model="openrouter/free",
        messages=messages,
    )
    answer = response.choices[0].message.content
    if not answer:
        raise RuntimeError("The language model returned an empty response")
    return answer.strip()


def generate_answer(
    hybrid_search: HybridSearch, query: str, limit: int = 5
) -> tuple[list[dict], str]:
    results = hybrid_search.rrf_search(query, k=60, limit=limit)
    answer = _generate_response(hybrid_search, query, results, mode="rag")
    return results, answer


def summarize_results(
    hybrid_search: HybridSearch, query: str, limit: int = 5
) -> tuple[list[dict], str]:
    results = hybrid_search.rrf_search(query, k=60, limit=limit)
    summary = _generate_response(hybrid_search, query, results, mode="summarize")
    return results, summary


def answer_question(
    hybrid_search: HybridSearch, question: str, limit: int = 5
) -> tuple[list[dict], str]:
    results = hybrid_search.rrf_search(question, k=60, limit=limit)
    context = "\n\n".join(
        f"{result['document'].get('title', '')}: "
        f"{result['document'].get('description', '')}"
        for result in results
    )
    prompt = (
        "Answer the user's question based on the provided movies that are available "
        "on Webflyx, a streaming service.\n\n"
        f"Question: {question}\n\n"
        "Documents:\n"
        f"{context}\n\n"
        "Instructions:\n"
        "- Answer questions directly and concisely\n"
        "- Be casual and conversational\n"
        "- Don't be cringe or hype-y\n"
        "- Talk like a normal person would in a chat conversation\n\n"
        "Answer:"
    )
    messages: list[ChatCompletionMessageParam] = [
        {"role": "user", "content": prompt}
    ]
    response = hybrid_search.get_openrouter_client().chat.completions.create(
        model="openrouter/free",
        messages=messages,
    )
    answer = response.choices[0].message.content
    if not answer:
        raise RuntimeError("The language model returned an empty response")
    return results, answer.strip()


def answer_with_citations(
    hybrid_search: HybridSearch, query: str, limit: int = 5
) -> tuple[list[dict], str]:
    results = hybrid_search.rrf_search(query, k=60, limit=limit)
    formatted_documents = "\n\n".join(
        f"[{index}] {result['document'].get('title', '')}: "
        f"{result['document'].get('description', '')}"
        for index, result in enumerate(results, start=1)
    )
    prompt = (
        "Answer the query below and give information based on the provided documents.\n\n"
        "The answer should be tailored to users of Webflyx, a movie streaming service.\n"
        "If not enough information is available to provide a good answer, say so, "
        "but give the best answer possible while citing the sources available.\n\n"
        f"Query: {query}\n\n"
        "Documents:\n"
        f"{formatted_documents}\n\n"
        "Instructions:\n"
        "- Provide a comprehensive answer that addresses the query\n"
        "- Cite sources in the format [1], [2], etc. when referencing information\n"
        "- If sources disagree, mention the different viewpoints\n"
        '- If the answer is not in the provided documents, say "I don\'t have enough information"\n'
        "- Be direct and informative\n\n"
        "Answer:"
    )
    messages: list[ChatCompletionMessageParam] = [
        {"role": "user", "content": prompt}
    ]
    response = hybrid_search.get_openrouter_client().chat.completions.create(
        model="openrouter/free",
        messages=messages,
    )
    answer = response.choices[0].message.content
    if not answer:
        raise RuntimeError("The language model returned an empty response")
    return results, answer.strip()
