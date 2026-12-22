
import os

from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_ollama import ChatOllama

from core.vector_store import (
    build_vector_store,
    load_vector_store
)

from core.semantic_cache import SemanticCache


TOP_K = int(os.getenv("TOP_K", "4"))

FALLBACK_ANSWER = (
    "I could not find this information in the meeting transcript."
)


def get_llm():
    return ChatOllama(
        model="qwen2.5:1.5b",
        temperature=0.3
    )


def format_docs(docs):
    return "\n\n".join(
        f"[Chunk {doc.metadata.get('chunk_index')}]\n{doc.page_content}"
        for doc in docs
    )

def reciprocal_rank_fusion(retrieval_results,k=60,top_k=4):
    fused_scores={}
    docs={}

    for results in retrieval_results:
        for rank,doc in enumerate(results,start=1):
            # Identify the same chunk across both retrievers
            chunk_id = (
                doc.metadata.get("source"),
                doc.metadata.get("chunk_index")
            )

            # Fallback if metadata is missing
            if chunk_id[1] is None:
                chunk_id = doc.page_content

            # Store the document
            docs[chunk_id] = doc

            # Calculate RRF score
            if chunk_id not in fused_scores:
                fused_scores[chunk_id] = 0

            fused_scores[chunk_id] += 1 / (k + rank)

    # Sort chunks by their combined RRF score
    ranked_chunks = sorted(
        fused_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    # Return the top K documents
    final_docs = [
        docs[chunk_id]
        for chunk_id, score in ranked_chunks[:top_k]
    ]

    return final_docs

def create_rag_chain(vector_store):

    llm = get_llm()

    # Fresh cache for this recording
    semantic_cache = SemanticCache(
        embedding_model=vector_store.embeddings,
        similarity_threshold=0.90
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an expert video transcript assistant.

Answer the user's question based ONLY on the transcript context
provided below.

Important instructions:

1. Answer only when the context contains sufficient evidence
   to answer the specific question.

2. Do not assume that related information answers the question.

3. If the context discusses the topic but does not contain
   the information needed to answer the question, say exactly:

   "I could not find this information in the meeting transcript."

4. Never use your general knowledge to fill in missing information.

5. Be concise and precise. Prefer information explicitly
stated in the transcript over general knowledge.

6. Cite the exact transcript chunk that supports each
   factual claim using its original chunk number.

7. Place citations immediately after the claims they support.
   Example: Vector databases support similarity search. [Chunk 3]

8. A single claim may need multiple citations if multiple
   chunks support it.

9. Do not cite chunks that do not support your answer.

10. If the context does not contain sufficient evidence,
    return exactly:
    "I could not find this information in the meeting transcript."

11. Do not generate citations when using the fallback answer.
12. Answer ONLY using the provided context. If the answer is not present, say you don't know.
13. Every factual answer MUST contain at least one
    inline citation in the format [Chunk X].

14. Use the original chunk numbers provided in the
    transcript context. Never invent chunk numbers.

15. Do not provide additional explanations, examples,
    benefits, or technical details unless they are
    explicitly supported by the retrieved context.

Transcript context:
{context}
"""),

        ("human", "{question}")
    ])

    answer_chain = (
        prompt
        | llm
        | StrOutputParser()
    )

    def answer_with_sources(question):

        print("\n--- RAG Query ---")
        print("Question:", question)

        # STEP 1: Check semantic cache
        cached_result = semantic_cache.get(question)

        if cached_result is not None:

            print("Returning cached result.")

            return cached_result

        # STEP 2: Cache miss -> retrieve relevant chunks
        docs_with_scores = vector_store.similarity_search_with_relevance_scores(
            question,
            k=TOP_K
        )

        print("\n--- RETRIEVAL SCORES ---")
        for doc, score in docs_with_scores:
            print(f"Chunk {doc.metadata.get('chunk_index')} "
                  f"| Score: {score:.4f}")

        docs = [
            doc for doc, score in docs_with_scores
            if score >= 0.15
            ]

        # STEP 3: Handle empty retrieval
        if not docs:

            return {
                "answer": FALLBACK_ANSWER,
                "sources": []
            }

        # STEP 4: Format context
        context = format_docs(docs)

        # STEP 5: Generate answer
        answer = answer_chain.invoke({
            "context": context,
            "question": question
        })

        # STEP 6: Prepare sources
        sources = [
            {
                "chunk_index": doc.metadata.get("chunk_index"),
                "start_index": doc.metadata.get("start_index"),
                "content": doc.page_content
            }
            for doc in docs
        ]

        result = {
            "answer": answer,
            "sources": sources
        }

        # STEP 7: Save successful result in cache
        semantic_cache.add(question, result)

        return result

    return RunnableLambda(answer_with_sources)


def build_rag_chain(transcript: str):

    vector_store = build_vector_store(transcript)

    return create_rag_chain(vector_store)


def load_rag_chain():

    vector_store = load_vector_store()

    return create_rag_chain(vector_store)


def ask_questions(rag_chain, question: str):

    print("Question:", question)

    result = rag_chain.invoke(question)

    print("Answer:", result["answer"])

    return result
