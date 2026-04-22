from app.embeddings.text_embedding import embed_text
from app.vectorstore import delete_source_points, get_all_sources_grouped, vector_search


def retrieve(query: str, top_k=5, content_type=None, source=None):
    query_vector = embed_text(query)
    return vector_search(query_vector, top_k, content_type, source)


def get_all_sources():
    return get_all_sources_grouped()


def delete_source(source: str) -> int:
    return delete_source_points(source)
