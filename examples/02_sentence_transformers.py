from sentence_transformers import SentenceTransformer

model = SentenceTransformer("rustam1221/topqir-uzbek-embedding", revision="v1.1.3")

documents = [
    "Toshkent metrosi 1977-yilda ochilgan va Markaziy Osiyodagi birinchi metro hisoblanadi.",
    "Samarqand Amir Temur davrida saltanat poytaxti bo'lgan.",
]
query = "Тошкент метроси қачон очилган?"

query_embedding = model.encode([query])
document_embeddings = model.encode(documents)
print(model.similarity(query_embedding, document_embeddings))
